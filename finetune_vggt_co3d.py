"""
VGGT 监督微调脚本（使用 CO3D 数据集）
=====================================
与蒸馏不同，这里使用 CO3D 的真实深度图和相机位姿作为监督信号，
直接优化模型输出质量，不依赖教师伪标签。

训练目标：
  L_depth : L1(pred_depth, gt_depth) * depth_mask   ← GT 深度监督
  L_pose  : MSE(pred_pose_enc, gt_pose_enc)          ← GT 位姿监督
  总损失  = lambda_depth * L_depth + lambda_pose * L_pose

模型策略：
  - 保留完整 24 层 aggregator（不裁剪）
  - 在 frame_blocks 和 global_blocks 的 attn.qkv/proj 注入 LoRA
  - 解冻 depth_head 和 camera_head
  - 冻结 point_head（没有直接 GT 监督）
  - 基础权重全部冻结，只训练 LoRA + heads

用法：
    python finetune_vggt_co3d.py \\
        --model_path model.pt \\
        --co3d_root /path/to/dataset/bicycle_000 \\
        --category bicycle \\
        --output_dir ./finetune_output \\
        --epochs 30
"""

import argparse
import copy
import gzip
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ═══════════════════════════════════════════════════════════════════
# 1. LoRA（与 distill_vggt.py 相同）
# ═══════════════════════════════════════════════════════════════════

class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.linear = linear
        self.rank   = rank
        self.scale  = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + (x @ self.lora_A.T) @ self.lora_B.T * self.scale


def inject_lora(module: nn.Module, rank: int = 16, alpha: float = 32.0):
    for name, child in module.named_children():
        if name in ("qkv", "proj") and isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha))
        else:
            inject_lora(child, rank=rank, alpha=alpha)


# ═══════════════════════════════════════════════════════════════════
# 2. CO3D 位姿转换（NDC → OpenCV）
# ═══════════════════════════════════════════════════════════════════

def ndc_to_opencv_intrinsic(focal_length, principal_point, image_size_hw):
    """
    CO3D NDC 格式内参 → OpenCV 像素单位内参矩阵 (3x3)
    CO3D focal_length 和 principal_point 是相对于 min(H,W)/2 归一化的
    """
    H, W = image_size_hw
    half_min = min(H, W) / 2.0
    fx = focal_length[0] * half_min
    fy = focal_length[1] * half_min
    cx = W / 2.0 - principal_point[0] * half_min
    cy = H / 2.0 - principal_point[1] * half_min
    K = np.array([
        [fx,  0, cx],
        [ 0, fy, cy],
        [ 0,  0,  1],
    ], dtype=np.float32)
    return K


def co3d_viewpoint_to_extrinsic(R_list, T_list):
    """
    CO3D viewpoint (R, T) → OpenCV 外参矩阵 (4x4)
    CO3D 使用 PyTorch3D 坐标系（x 向左，y 向上），需要翻转 x/y
    """
    R = np.array(R_list, dtype=np.float32)   # (3, 3)
    T = np.array(T_list, dtype=np.float32)   # (3,)

    # PyTorch3D → OpenCV：翻转 x 和 y 轴
    flip = np.diag([-1, -1, 1]).astype(np.float32)
    R_cv = flip @ R.T   # 注意 CO3D 的 R 是行向量，需要转置
    T_cv = flip @ T

    E = np.eye(4, dtype=np.float32)
    E[:3, :3] = R_cv
    E[:3,  3] = T_cv
    return E


# ═══════════════════════════════════════════════════════════════════
# 3. CO3D 数据集
# ═══════════════════════════════════════════════════════════════════

class CO3DSceneDataset(Dataset):
    """
    每个样本是 CO3D 中一个 sequence 的若干帧，包含：
      - images    : (S, 3, H, W) float32 [0,1]
      - depths    : (S, H, W) float32，单位米，0 表示无效
      - depth_masks: (S, H, W) bool
      - extrinsics: (S, 4, 4) float32 OpenCV 格式
      - intrinsics: (S, 3, 3) float32 像素单位

    CO3D 目录结构：
      bicycle_000/bicycle/frame_annotations.jgz  ← ann_path
      bicycle_001/bicycle/353_37512_70601/...    ← data_dirs 之一
      bicycle_002/bicycle/...
    jgz 里的路径格式：bicycle/353_37512_70601/images/frame000006.jpg
    data_dirs 里每个目录对应 bicycle/xxx/ 的父目录
    """
    def __init__(
        self,
        dataset_root: str,
        resolution:   int   = 518,
        max_frames:   int   = 8,
        min_frames:   int   = 4,
        scene_split:  str   = "train",   # "train" / "val" / "all"
        train_ratio:  float = 0.8,       # 按场景划分 train/val 比例
        seed:         int   = 42,
    ):
        self.resolution = resolution
        self.max_frames = max_frames

        # ── 扫描所有类别目录 ──────────────────────────────────────
        # 结构：
        #   dataset/apple_000/apple/set_lists/set_lists_*.json  ← 标注
        #   dataset/apple_001/apple/189_20393_38136/images/...  ← 图片
        #
        # 每个 json 对应一个场景，json 里有 train/val/test 帧划分
        # seq_name → 实际图片父目录
        self.seq_root_map: Dict[str, str] = {}

        # 收集所有场景的帧列表
        # all_scene_frames: List[List[dict]]，每个元素是一个场景的帧列表
        # 每帧格式：{"seq": seq_name, "frame_number": int, "image_path": str,
        #            "depth_path": str, "dmask_path": str, "viewpoint": dict,
        #            "image_size": [W, H]}
        all_scene_frames: List[List[dict]] = []

        # 扫描所有 _000 目录找 set_lists
        subdirs = sorted([
            d for d in os.listdir(dataset_root)
            if os.path.isdir(os.path.join(dataset_root, d))
        ])

        # 建立 seq_name → 图片目录 的映射（扫描所有 _001 目录）
        for sub in subdirs:
            if not sub.endswith("_001"):
                continue
            cat_name = sub[:-4]   # apple_001 → apple
            img_dir  = os.path.join(dataset_root, sub, cat_name)
            if not os.path.isdir(img_dir):
                continue
            for seq_name in os.listdir(img_dir):
                if os.path.isdir(os.path.join(img_dir, seq_name)):
                    self.seq_root_map[seq_name] = img_dir
        print(f"[INFO] 找到 {len(self.seq_root_map)} 个场景图片目录")

        # 加载 frame_annotations.jgz 获取每帧的深度/位姿信息
        # key: seq_name+frame_number → frame_annotation
        frame_ann_map: Dict[str, dict] = {}
        for sub in subdirs:
            if not sub.endswith("_000"):
                continue
            cat_name = sub[:-4]
            jgz = os.path.join(dataset_root, sub, cat_name, "frame_annotations.jgz")
            if not os.path.exists(jgz):
                continue
            with gzip.open(jgz, "rt") as f:
                anns = json.load(f)
            for ann in anns:
                key = f"{ann['sequence_name']}_{ann['frame_number']}"
                frame_ann_map[key] = ann

        # 加载 set_lists json，按场景组织帧
        n_scenes_loaded = 0
        for sub in subdirs:
            if not sub.endswith("_000"):
                continue
            cat_name = sub[:-4]
            sl_dir   = os.path.join(dataset_root, sub, cat_name, "set_lists")
            if not os.path.isdir(sl_dir):
                continue

            for jf in sorted(os.listdir(sl_dir)):
                if not jf.endswith(".json"):
                    continue
                with open(os.path.join(sl_dir, jf)) as f:
                    sl = json.load(f)

                # 合并 train + val + test 帧（全部用于训练，自己划分场景）
                all_entries = sl.get("train", []) + sl.get("val", [])

                # 按 seq_name 分组（一个 json 通常只有一个场景）
                scene_dict: Dict[str, List[dict]] = {}
                for entry in all_entries:
                    seq_name, frame_num, img_rel_path = entry
                    if seq_name not in self.seq_root_map:
                        continue
                    # 从 frame_ann_map 获取深度/位姿
                    key = f"{seq_name}_{frame_num}"
                    if key not in frame_ann_map:
                        continue
                    ann = frame_ann_map[key]
                    scene_dict.setdefault(seq_name, []).append({
                        "seq":         seq_name,
                        "frame_number": frame_num,
                        "image_path":  img_rel_path,          # cat/seq/images/xxx.jpg
                        "depth_path":  ann["depth"]["path"],
                        "dmask_path":  ann["depth"]["mask_path"],
                        "scale_adj":   ann["depth"]["scale_adjustment"],
                        "viewpoint":   ann["viewpoint"],
                        "image_size":  ann["image"]["size"],  # [W, H]
                    })

                for seq_name, frames in scene_dict.items():
                    if len(frames) >= min_frames:
                        all_scene_frames.append(frames)
                        n_scenes_loaded += 1

        print(f"[INFO] 加载完成：{n_scenes_loaded} 个场景，正在过滤无效深度图...")

        # 过滤深度图全黑的场景（抽查每个场景的1帧深度图）
        import numpy as _np
        from PIL import Image as _PIL
        valid_scene_frames = []
        for frames in all_scene_frames:
            frame   = frames[0]
            seq     = frame["seq"]
            base    = self.seq_root_map.get(seq, "")
            rel_d   = "/".join(frame["depth_path"].split("/")[1:])
            dpath   = os.path.join(base, rel_d)
            try:
                arr = _np.array(_PIL.open(dpath))
                if arr.max() > 0:
                    valid_scene_frames.append(frames)
            except Exception:
                pass
        n_filtered = n_scenes_loaded - len(valid_scene_frames)
        print(f"[INFO] 过滤掉 {n_filtered} 个无效场景，剩余 {len(valid_scene_frames)} 个有效场景")
        all_scene_frames = valid_scene_frames

        # ── 按场景划分 train / val ────────────────────────────────
        rng = random.Random(seed)
        rng.shuffle(all_scene_frames)
        n_train = int(len(all_scene_frames) * train_ratio)

        if scene_split == "train":
            self.sequences = all_scene_frames[:n_train]
        elif scene_split == "val":
            self.sequences = all_scene_frames[n_train:]
        else:  # all
            self.sequences = all_scene_frames

        print(f"[INFO] {scene_split} split：{len(self.sequences)} 个场景 "
              f"（总 {len(all_scene_frames)}，train {n_train}，val {len(all_scene_frames)-n_train}）")

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Optional[Dict[str, torch.Tensor]]:
        frames = self.sequences[idx]

        # 随机采样 max_frames 帧
        if len(frames) > self.max_frames:
            frames = random.sample(frames, self.max_frames)
            frames = sorted(frames, key=lambda x: x["frame_number"])

        images_list      = []
        depths_list      = []
        depth_masks_list = []
        extrinsics_list  = []
        intrinsics_list  = []

        seq_name = frames[0]["seq"]
        seq_base = self.seq_root_map[seq_name]  # e.g. .../apple_001/apple

        for frame in frames:
            try:
                # ── 图片 ──────────────────────────────────────────
                # image_path: apple/seq_name/images/xxx.jpg
                # seq_base 已经是 .../apple_001/apple，去掉 apple/ 前缀
                rel = frame["image_path"]
                rel_no_cat = "/".join(rel.split("/")[1:])   # seq_name/images/xxx.jpg
                img_path = os.path.join(seq_base, rel_no_cat)
                img = Image.open(img_path).convert("RGB")
                img = img.resize((self.resolution, self.resolution), Image.BILINEAR)
                img_tensor = torch.from_numpy(
                    np.array(img, dtype=np.float32) / 255.0
                ).permute(2, 0, 1)   # (3, H, W)

                # ── 深度图 ────────────────────────────────────────
                rel_d = frame["depth_path"]
                rel_d_no_cat = "/".join(rel_d.split("/")[1:])
                depth_path = os.path.join(seq_base, rel_d_no_cat)
                depth_raw  = np.array(Image.open(depth_path), dtype=np.float32)
                # uint16 毫米 → float32 米
                depth_m = depth_raw / 1000.0 * frame["scale_adj"]

                # ── 深度 mask ─────────────────────────────────────
                rel_dm = frame["dmask_path"]
                rel_dm_no_cat = "/".join(rel_dm.split("/")[1:])
                dmask_path = os.path.join(seq_base, rel_dm_no_cat)
                dmask = np.array(Image.open(dmask_path), dtype=np.float32) > 0.5

                # resize 深度图和 mask 到训练分辨率
                depth_pil = Image.fromarray(depth_m).resize(
                    (self.resolution, self.resolution), Image.NEAREST)
                depth_tensor = torch.from_numpy(np.array(depth_pil, dtype=np.float32))
                depth_tensor = depth_tensor.clamp(0, 10)  # 截断到 [0,10] 米，消除尺度差异

                dmask_pil = Image.fromarray(dmask.astype(np.uint8) * 255).resize(
                    (self.resolution, self.resolution), Image.NEAREST)
                dmask_tensor = torch.from_numpy(
                    np.array(dmask_pil, dtype=np.float32) > 127
                )

                # ── 相机位姿 ──────────────────────────────────────
                vp = frame["viewpoint"]
                orig_W, orig_H = frame["image_size"]
                E  = co3d_viewpoint_to_extrinsic(vp["R"], vp["T"])
                K  = ndc_to_opencv_intrinsic(
                    vp["focal_length"],
                    vp["principal_point"],
                    (orig_H, orig_W),
                )
                # 把内参缩放到 resolution
                scale_x = self.resolution / orig_W
                scale_y = self.resolution / orig_H
                K[0] *= scale_x
                K[1] *= scale_y

                images_list.append(img_tensor)
                depths_list.append(depth_tensor)
                depth_masks_list.append(dmask_tensor)
                extrinsics_list.append(torch.from_numpy(E))
                intrinsics_list.append(torch.from_numpy(K))

            except Exception as e:
                continue   # 跳过损坏的帧

        if len(images_list) < 2:
            return None

        return {
            "images":       torch.stack(images_list),        # (S, 3, H, W)
            "depths":       torch.stack(depths_list),        # (S, H, W)
            "depth_masks":  torch.stack(depth_masks_list),   # (S, H, W)
            "extrinsics":   torch.stack(extrinsics_list),    # (S, 4, 4)
            "intrinsics":   torch.stack(intrinsics_list),    # (S, 3, 3)
        }


def collate_skip_none(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    # 每次 batch_size=1，直接取第一个，unsqueeze batch 维
    b = batch[0]
    return {k: v.unsqueeze(0) for k, v in b.items()}


# ═══════════════════════════════════════════════════════════════════
# 4. 构建微调模型
# ═══════════════════════════════════════════════════════════════════

def build_finetune_model(model_path: str, device: torch.device,
                          lora_rank: int = 16, lora_alpha: float = 32.0) -> nn.Module:
    """
    加载原始 VGGT，注入 LoRA，解冻 depth_head 和 camera_head。
    aggregator 基础权重全部冻结。
    """
    print("[INFO] 加载基础模型...")
    try:
        from vggt.models.vggt import VGGT
    except ImportError:
        print("[ERROR] 请先安装 vggt")
        sys.exit(1)

    model = VGGT()
    obj   = torch.load(model_path, map_location="cpu", weights_only=False)

    if isinstance(obj, nn.Module):
        sd = (obj.module if hasattr(obj, "module") else obj).state_dict()
    elif isinstance(obj, dict):
        sd = next(
            (v.state_dict() if isinstance(v, nn.Module) else v
             for k, v in obj.items() if k in ("model", "model_state_dict", "state_dict")),
            obj
        )
    else:
        sd = obj

    if all(k.startswith("module.") for k in list(sd.keys())[:5]):
        sd = {k[len("module."):]: v for k, v in sd.items()}

    missing, _ = model.load_state_dict(sd, strict=False)
    if missing:
        print(f"[WARN] 缺失键：{len(missing)}")

    # 全部冻结
    for p in model.parameters():
        p.requires_grad = False

    # LoRA 注入到 aggregator 的 frame/global blocks
    agg = model.aggregator
    inject_lora(agg.frame_blocks,  rank=lora_rank, alpha=lora_alpha)
    inject_lora(agg.global_blocks, rank=lora_rank, alpha=lora_alpha)
    print(f"[INFO] LoRA 注入完成（rank={lora_rank}, alpha={lora_alpha}）")

    # 解冻 depth_head（包括 conf 分支），camera_head 完全冻结
    for head_name in ("depth_head",):
        head = getattr(model, head_name, None)
        if head is not None:
            for p in head.parameters():
                p.requires_grad = True
            n = sum(p.numel() for p in head.parameters())
            print(f"[INFO] 解冻 {head_name}：{n:,} 参数")
    print(f"[INFO] camera_head / point_head 完全冻结")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"[INFO] 可训练参数：{trainable:,} / {total:,} ({trainable/total:.2%})")

    return model.to(device)


# ═══════════════════════════════════════════════════════════════════
# 5. 位姿损失（GT extrinsic/intrinsic → pose_enc 空间对齐）
# ═══════════════════════════════════════════════════════════════════

def extrinsic_intrinsic_to_pose_enc_gt(extrinsics, intrinsics, image_size):
    """
    将 GT extrinsic (B, S, 4, 4) 和 intrinsic (B, S, 3, 3)
    转换为和 VGGT camera_head 输出一致的 pose_enc 格式。
    使用 VGGT 自带的 pose_encoding 工具反向转换。

    如果转换复杂，退而用旋转矩阵 + 平移向量直接监督。
    """
    # 直接用旋转矩阵的前两行（6D rotation）+ 归一化平移 + 归一化焦距
    B, S = extrinsics.shape[:2]
    R  = extrinsics[:, :, :3, :3]   # (B, S, 3, 3)
    T  = extrinsics[:, :, :3,  3]   # (B, S, 3)
    fx = intrinsics[:, :, 0, 0]     # (B, S)
    fy = intrinsics[:, :, 1, 1]     # (B, S)

    # 6D rotation（前两行）
    r6d = R[:, :, :2, :].reshape(B, S, 6)   # (B, S, 6)

    # 归一化平移（除以场景尺度，用 T 的 L2 norm 归一化）
    T_norm = T / (T.norm(dim=-1, keepdim=True).clamp(min=1e-6))

    # 焦距归一化（除以 image_size）
    H, W = image_size
    f_norm = torch.stack([fx / W, fy / H], dim=-1)   # (B, S, 2)

    # 拼接成 pseudo pose_enc
    pose_gt = torch.cat([r6d, T_norm, f_norm], dim=-1)   # (B, S, 11)
    return pose_gt


# ═══════════════════════════════════════════════════════════════════
# 6. 训练主循环
# ═══════════════════════════════════════════════════════════════════

def train(args):
    # ── DDP 初始化 ───────────────────────────────────────────────
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    is_main = (local_rank == 0)

    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    if is_main:
        print(f"[INFO] DDP 启动，共 {dist.get_world_size()} 张 GPU")
        print(f"[INFO] local_rank={local_rank}  dtype={dtype}")

    # ── 学生模型 ─────────────────────────────────────────────────
    model = build_finetune_model(
        args.model_path, device,
        lora_rank=args.lora_rank, lora_alpha=args.lora_alpha
    ).train()
    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    # ── 教师模型（只用于生成 camera_head 伪标签，完全冻结）────────
    from vggt.models.vggt import VGGT
    teacher = VGGT()
    sd = torch.load(args.model_path, map_location="cpu", weights_only=False)
    if not isinstance(sd, dict) or any(isinstance(v, torch.Tensor) for v in sd.values()):
        pass  # already state dict
    else:
        sd = list(sd.values())[0]
        if hasattr(sd, 'state_dict'):
            sd = sd.state_dict()
    if all(k.startswith("module.") for k in list(sd.keys())[:3]):
        sd = {k[7:]: v for k, v in sd.items()}
    teacher.load_state_dict(sd, strict=False)
    for p in teacher.parameters():
        p.requires_grad = False
    teacher = teacher.to(device).eval()
    if is_main:
        print("[INFO] 教师模型加载完成（用于 camera_head 伪标签）")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if is_main:
        n = sum(p.numel() for p in trainable_params)
        print(f"[INFO] 可训练参数：{n:,}")

    # ── 优化器 + scheduler ────────────────────────────────────────
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
    )

    # optimizer 和 scheduler 在 teacher 加载后初始化（见下方）

    # ── 数据集 ────────────────────────────────────────────────────
    dataset_train = CO3DSceneDataset(
        dataset_root=args.dataset_root,
        resolution=518,
        max_frames=args.max_frames,
        min_frames=4,
        scene_split="train",
        train_ratio=0.8,
    )
    dataset_val = CO3DSceneDataset(
        dataset_root=args.dataset_root,
        resolution=518,
        max_frames=args.max_frames,
        min_frames=4,
        scene_split="val",
        train_ratio=0.8,
    )
    train_sampler = DistributedSampler(dataset_train, shuffle=True)
    val_sampler   = DistributedSampler(dataset_val,   shuffle=False)
    loader = DataLoader(
        dataset_train,
        batch_size=1,
        sampler=train_sampler,
        num_workers=0,
        collate_fn=collate_skip_none,
    )
    val_loader = DataLoader(
        dataset_val,
        batch_size=1,
        sampler=val_sampler,
        num_workers=0,
        collate_fn=collate_skip_none,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    best_loss   = float("inf")

    print(f"\n[INFO] 开始训练，共 {args.epochs} epochs")
    print(f"[INFO] 损失权重：depth={args.lambda_depth}  token={args.lambda_token}")

    for epoch in range(1, args.epochs + 1):
        epoch_losses = {"depth": 0., "token": 0., "conf": 0., "total": 0.}
        n_steps = 0

        train_sampler.set_epoch(epoch)
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False, disable=not is_main)
        for batch in pbar:
            if batch is None:
                continue
            if n_steps >= args.steps_per_epoch:
                break

            images      = batch["images"].to(device, dtype=dtype)       # (1,S,3,H,W)
            gt_depths   = batch["depths"].to(device, dtype=torch.float32)     # (1,S,H,W)
            depth_masks = batch["depth_masks"].to(device)                     # (1,S,H,W)
            gt_extri    = batch["extrinsics"].to(device, dtype=torch.float32) # (1,S,4,4)
            gt_intri    = batch["intrinsics"].to(device, dtype=torch.float32) # (1,S,3,3)

            # ── 前向推理 ──────────────────────────────────────────
            with torch.cuda.amp.autocast(dtype=dtype):
                aggregated_tokens_list, ps_idx = model.module.aggregator(images)

            # depth head 输出
            pred_depth, pred_conf = model.module.depth_head(
                aggregated_tokens_list, images=images, patch_start_idx=ps_idx
            )   # (1, S, H, W)

            # camera head 输出
            pred_pose_enc = model.module.camera_head(aggregated_tokens_list)[-1]
            # (1, S, pose_dim)

            # 教师 camera_head 伪标签（no_grad）
            with torch.no_grad():
                with torch.cuda.amp.autocast(dtype=dtype):
                    teacher_tokens, _ = teacher.aggregator(images)
                teacher_pose_enc = teacher.camera_head(teacher_tokens)[-1].detach()

            # ── 深度损失 ──────────────────────────────────────────
            # 只在有效深度区域（mask=True 且 gt_depth > 0）计算损失
            # pred_depth: (1,S,H,W,1) → (1,S,H,W)
            pred_d = pred_depth.float()
            if pred_d.dim() == 5:
                pred_d = pred_d.squeeze(-1)

            valid_mask = depth_masks & (gt_depths > 0.1)
            if valid_mask.sum() > 0:
                gt_v    = gt_depths[valid_mask].clamp(min=0.1)
                l_depth = (F.l1_loss(pred_d[valid_mask], gt_v, reduction='none') / gt_v).mean()
            else:
                l_depth = torch.tensor(0.0, device=device)

            # ── token 对齐损失 ────────────────────────────────────
            with torch.no_grad():
                t_tokens_last = teacher_tokens[-1].detach()
            s_tokens_last = aggregated_tokens_list[-1]
            l_token = F.mse_loss(s_tokens_last.float(), t_tokens_last.float())

            # ── conf 范围损失（mean_conf 保持在 [low, high] 范围内）─
            pred_c = pred_conf.float()
            if pred_c.dim() == 5:
                pred_c = pred_c.squeeze(-1)
            mean_conf = pred_c.mean()
            l_conf = (F.relu(args.conf_threshold_low  - mean_conf) +
                      F.relu(mean_conf - args.conf_threshold_high))

            # ── 总损失 ────────────────────────────────────────────
            loss = args.lambda_depth * l_depth + args.lambda_token * l_token + args.lambda_conf * l_conf

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

            breakdown = {
                "depth": l_depth.item(),
                "token": l_token.item(),
                "conf":  l_conf.item(),
                "total": loss.item(),
            }
            for k, v in breakdown.items():
                epoch_losses[k] += v
            n_steps += 1

            pbar.set_postfix({
                "loss":  f"{breakdown['total']:.4f}",
                "depth": f"{breakdown['depth']:.4f}",
                "lr":    f"{optimizer.param_groups[0]['lr']:.2e}",
            })

        for k in epoch_losses:
            epoch_losses[k] /= max(n_steps, 1)

        scheduler.step()

        if is_main:
            print(f"[Epoch {epoch:3d}]  "
                  f"total={epoch_losses['total']:.4f}  "
                  f"depth={epoch_losses['depth']:.4f}  "
                  f"token={epoch_losses['token']:.4f}  "
                  f"conf={epoch_losses['conf']:.4f}  "
                  f"lr={optimizer.param_groups[0]['lr']:.2e}")

        # ── 验证集评估 ────────────────────────────────────────────
        # 只让 rank 0 跑验证，避免4张卡重复输出
        val_losses = {"depth": 0., "token": 0., "conf": 0., "total": 0.}
        if is_main:
            model.eval()
            n_val = 0
            with torch.no_grad():
                for val_batch in val_loader:
                    if val_batch is None:
                        continue
                    if n_val >= 20:
                        break
                    images      = val_batch["images"].to(device, dtype=dtype)
                    gt_depths   = val_batch["depths"].to(device, dtype=torch.float32)
                    depth_masks = val_batch["depth_masks"].to(device)
                    gt_extri    = val_batch["extrinsics"].to(device, dtype=torch.float32)
                    gt_intri    = val_batch["intrinsics"].to(device, dtype=torch.float32)

                    with torch.cuda.amp.autocast(dtype=dtype):
                        aggregated_tokens_list, ps_idx = model.module.aggregator(images)
                    pred_depth, pred_conf = model.module.depth_head(
                        aggregated_tokens_list, images=images, patch_start_idx=ps_idx)
                    pred_pose_enc = model.module.camera_head(aggregated_tokens_list)[-1]

                    pred_d_val = pred_depth.float()
                    if pred_d_val.dim() == 5:
                        pred_d_val = pred_d_val.squeeze(-1)

                    valid_mask = depth_masks & (gt_depths > 0)
                    if valid_mask.sum() > 0:
                        gt_v_val = gt_depths[valid_mask].clamp(min=0.1)
                        vl_depth = (F.l1_loss(pred_d_val[valid_mask], gt_v_val, reduction='none') / gt_v_val).mean()
                    else:
                        vl_depth = torch.tensor(0.0, device=device)

                    with torch.no_grad():
                        with torch.cuda.amp.autocast(dtype=dtype):
                            teacher_tokens_val, _ = teacher.aggregator(images)
                        teacher_pose_val = teacher.camera_head(teacher_tokens_val)[-1].detach()
                        _, t_conf_val = teacher.depth_head(
                            teacher_tokens_val, images=images, patch_start_idx=ps_idx)
                        t_conf_val = t_conf_val.detach()
                    # token 对齐损失
                    t_tokens_last_val = teacher_tokens_val[-1].detach()
                    s_tokens_last_val = aggregated_tokens_list[-1]
                    vl_token = F.mse_loss(s_tokens_last_val.float(), t_tokens_last_val.float())

                    # conf 范围损失
                    pred_c_val = pred_conf.float()
                    if pred_c_val.dim() == 5:
                        pred_c_val = pred_c_val.squeeze(-1)
                    mean_conf_val = pred_c_val.mean()
                    vl_conf = (F.relu(args.conf_threshold_low  - mean_conf_val) +
                               F.relu(mean_conf_val - args.conf_threshold_high))

                    vl_total = args.lambda_depth * vl_depth + args.lambda_token * vl_token + args.lambda_conf * vl_conf
                    val_losses["depth"] += vl_depth.item()
                    val_losses["token"] += vl_token.item()
                    val_losses["conf"]  += vl_conf.item()
                    val_losses["total"] += vl_total.item()
                    n_val += 1

            for k in val_losses:
                val_losses[k] /= max(n_val, 1)
            print(f"         [Val]  total={val_losses['total']:.4f}  "
                  f"depth={val_losses['depth']:.4f}  "
                  f"token={val_losses['token']:.4f}  "
                  f"conf={val_losses['conf']:.4f}")
            model.train()
        dist.barrier()
        dist.barrier()

        if is_main:
            # 只有 depth loss > 0 时才认为是有效的模型（排除 mask 全空的情况）
            if val_losses["depth"] > 0 and val_losses["total"] < best_loss:
                best_loss = val_losses["total"]
                save_path = os.path.join(args.output_dir, "finetune_best_8.pt")
                torch.save(model.module, save_path)
                print(f"  → 保存最优模型（val loss={best_loss:.4f}，depth={val_losses['depth']:.4f}）")
            if epoch % args.save_every == 0:
                torch.save(model.module, os.path.join(args.output_dir, f"finetune_epoch{epoch:03d}.pt"))

    if is_main:
        torch.save(model.module, os.path.join(args.output_dir, "finetune_final.pt"))
        print(f"\n[INFO] 训练完成，最优 loss：{best_loss:.4f}")
    dist.destroy_process_group()


# ═══════════════════════════════════════════════════════════════════
# 7. 参数
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="VGGT CO3D 监督微调")
    parser.add_argument("--model_path",  default="model.pt",        help="原始 VGGT 模型路径")
    parser.add_argument("--dataset_root", required=True,            help="数据集根目录（包含 apple/banana/bicycle 等类别文件夹）")
    parser.add_argument("--output_dir",  default="finetune_output", help="输出目录")
    parser.add_argument("--epochs",      type=int,   default=30,    help="训练 epoch 数")
    parser.add_argument("--steps_per_epoch", type=int, default=200, help="每 epoch 最多 step 数")
    parser.add_argument("--lr",          type=float, default=5e-5,  help="学习率")
    parser.add_argument("--lora_rank",   type=int,   default=16,    help="LoRA rank")
    parser.add_argument("--lora_alpha",  type=float, default=32.0,  help="LoRA alpha")
    parser.add_argument("--max_frames",  type=int,   default=8,     help="每场景最多帧数")
    parser.add_argument("--save_every",  type=int,   default=40,     help="每 N epoch 保存")
    parser.add_argument("--lambda_depth",  type=float, default=10.0, help="深度损失权重")
    parser.add_argument("--lambda_token",  type=float, default=1.0,  help="token 对齐损失权重")
    parser.add_argument("--lambda_conf",        type=float, default=1.0,  help="conf 范围损失权重")
    parser.add_argument("--conf_threshold_low", type=float, default=3.0,  help="mean_conf 下限（低于此值有惩罚）")
    parser.add_argument("--conf_threshold_high",type=float, default=20.0, help="mean_conf 上限（高于此值有惩罚）")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
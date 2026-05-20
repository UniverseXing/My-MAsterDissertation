"""
VGGT 知识蒸馏脚本
=================
教师：完整 VGGT（24层，全部冻结）
学生：VGGT 裁剪版（12层 frame/global blocks）+ LoRA（只训练 LoRA 参数）

学生模型初始化：
  - patch_embed   : 从教师复制全部 24 层，冻结
  - frame_blocks  : 从教师复制前 12 层，冻结基础权重，注入 LoRA
  - global_blocks : 从教师复制前 12 层，冻结基础权重，注入 LoRA
  - 所有 heads    : 从教师复制，冻结

蒸馏损失（均使用教师推理输出作为伪标签）：
  L_token  : student aggregated_tokens[-1] vs teacher aggregated_tokens[-1]（MSE）
  L_depth  : student depth_map vs teacher depth_map（L1）
  L_pose   : student pose_enc vs teacher pose_enc（MSE）
  L_points : student world_points vs teacher world_points（L1）
  总损失 = L_token + λ_depth*L_depth + λ_pose*L_pose + λ_points*L_points

LoRA 注入位置：frame_blocks 和 global_blocks 的所有 attn.qkv 和 attn.proj

用法：
    # 准备一个包含多帧图像的场景目录（每个子目录为一个场景，含 images/ 文件夹）
    python distill_vggt.py \\
        --teacher_model model.pt \\
        --data_dir /path/to/scenes \\
        --output_dir ./distill_output \\
        --epochs 50 \\
        --lr 1e-4

    # 只用单个场景目录测试
    python distill_vggt.py \\
        --teacher_model model.pt \\
        --data_dir /path/to/scene/images \\
        --single_scene \\
        --epochs 10

安装依赖：
    pip install torch vggt tqdm
"""

import argparse
import copy
import glob
import math
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


# ═══════════════════════════════════════════════════════════════════
# 1. LoRA 实现
# ═══════════════════════════════════════════════════════════════════

class LoRALinear(nn.Module):
    """
    给 nn.Linear 注入 LoRA 旁路。
    forward = original_linear(x) + (x @ A.T) @ B.T * scale
    只有 A 和 B 参与训练，原始 weight 冻结。
    """
    def __init__(
        self,
        linear: nn.Linear,
        rank:   int   = 16,
        alpha:  float = 32.0,
    ):
        super().__init__()
        self.linear = linear                    # 原始 Linear，权重已冻结
        self.rank   = rank
        self.scale  = alpha / rank

        in_f  = linear.in_features
        out_f = linear.out_features

        # LoRA 旁路：A [in_f, rank]，B [rank, out_f]
        self.lora_A = nn.Parameter(torch.empty(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))

        # 标准初始化：A 用 kaiming，B 初始化为 0（保证训练初始时 LoRA 输出为 0）
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base   = self.linear(x)
        lora   = (x @ self.lora_A.T) @ self.lora_B.T
        return base + lora * self.scale


def inject_lora(module: nn.Module, rank: int = 16, alpha: float = 32.0):
    """
    将 module 中所有 attn.qkv 和 attn.proj 替换为 LoRALinear。
    原始 Linear 的权重已冻结（由外部 freeze 完成）。
    """
    for name, child in module.named_children():
        if name in ("qkv", "proj") and isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha))
        else:
            inject_lora(child, rank=rank, alpha=alpha)


# ═══════════════════════════════════════════════════════════════════
# 2. 构建教师 / 学生模型
# ═══════════════════════════════════════════════════════════════════

def load_teacher(model_path: str, device: torch.device) -> nn.Module:
    """加载并完全冻结教师模型。"""
    print("[INFO] 加载教师模型...")
    try:
        from vggt.models.vggt import VGGT
    except ImportError:
        print("[ERROR] 请先安装 vggt：pip install vggt")
        sys.exit(1)

    teacher = VGGT()
    obj = torch.load(model_path, map_location="cpu", weights_only=False)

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

    missing, unexpected = teacher.load_state_dict(sd, strict=False)
    if missing:
        print(f"[WARN] 教师缺失键：{len(missing)}")

    # 完全冻结
    for p in teacher.parameters():
        p.requires_grad = False

    teacher = teacher.to(device).eval()
    total = sum(p.numel() for p in teacher.parameters())
    print(f"[INFO] 教师模型参数量：{total:,}")
    return teacher


def build_student(teacher: nn.Module, student_layers: int, lora_rank: int, lora_alpha: float) -> nn.Module:
    """
    从教师模型构建学生模型：
      1. 深复制教师
      2. 裁剪 frame_blocks 和 global_blocks 到 student_layers 层
      3. 冻结所有参数
      4. 在 frame_blocks 和 global_blocks 的 attn.qkv / attn.proj 注入 LoRA
    """
    print(f"[INFO] 构建学生模型（{student_layers} 层 frame/global blocks）...")
    student = copy.deepcopy(teacher)

    # ── 裁剪 blocks ──────────────────────────────────────────────
    agg = student.aggregator
    orig_frame  = len(agg.frame_blocks)
    orig_global = len(agg.global_blocks)

    agg.frame_blocks  = agg.frame_blocks[:student_layers]
    agg.global_blocks = agg.global_blocks[:student_layers]
    agg.aa_block_num  = student_layers   # 必须同步修改，否则循环索引越界

    print(f"[INFO] frame_blocks:  {orig_frame} → {student_layers} 层")
    print(f"[INFO] global_blocks: {orig_global} → {student_layers} 层")
    print(f"[INFO] aa_block_num:  24 → {student_layers}")

    # ── 冻结所有基础参数 ──────────────────────────────────────────
    for p in student.parameters():
        p.requires_grad = False

    # ── 注入 LoRA ─────────────────────────────────────────────────
    inject_lora(agg.frame_blocks,  rank=lora_rank, alpha=lora_alpha)
    inject_lora(agg.global_blocks, rank=lora_rank, alpha=lora_alpha)

    # 确认可训练参数
    trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in student.parameters())
    print(f"[INFO] 学生可训练参数（LoRA）：{trainable:,}  /  总参数：{total:,}  "
          f"({trainable/total:.2%})")

    return student


# ═══════════════════════════════════════════════════════════════════
# 3. 数据集
# ═══════════════════════════════════════════════════════════════════

class SceneDataset(Dataset):
    """
    每个样本是一个场景的所有图片（作为一个多帧输入）。
    支持两种目录结构：
      A. 多场景：data_dir/scene_*/images/*.jpg
      B. 单场景：data_dir/*.jpg（--single_scene 模式）
    """
    def __init__(
        self,
        data_dir:      str,
        single_scene:  bool  = False,
        resolution:    int   = 518,
        max_frames:    int   = 8,       # 每个场景最多取多少帧（显存限制）
        min_frames:    int   = 2,
    ):
        self.resolution  = resolution
        self.max_frames  = max_frames
        self.min_frames  = min_frames

        if single_scene:
            # 直接把 data_dir 当作 images 目录
            scene_dirs = [data_dir]
        else:
            # 寻找所有包含 images/ 子目录的场景
            scene_dirs = sorted([
                d for d in glob.glob(os.path.join(data_dir, "*"))
                if os.path.isdir(os.path.join(d, "images"))
            ])
            if not scene_dirs:
                # 退化：直接把 data_dir 下的每个子目录当作 images 目录
                scene_dirs = [data_dir]

        # 收集每个场景的图片路径
        self.scenes: List[List[str]] = []
        exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
        for d in scene_dirs:
            img_dir = os.path.join(d, "images") if os.path.isdir(os.path.join(d, "images")) else d
            paths = []
            for ext in exts:
                paths.extend(glob.glob(os.path.join(img_dir, ext)))
            paths = sorted(paths)
            if len(paths) >= min_frames:
                self.scenes.append(paths)

        if not self.scenes:
            raise ValueError(f"在 {data_dir} 下没有找到任何有效场景（至少需要 {min_frames} 张图）")
        print(f"[INFO] 数据集：{len(self.scenes)} 个场景")

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, idx: int) -> torch.Tensor:
        """返回形状 (S, 3, H, W) 的图像 tensor，值域 [0, 1]。"""
        from vggt.utils.load_fn import load_and_preprocess_images_square

        paths = self.scenes[idx]

        # 随机采样 max_frames 帧（训练时增加多样性）
        if len(paths) > self.max_frames:
            paths = random.sample(paths, self.max_frames)
            paths = sorted(paths)

        images, _ = load_and_preprocess_images_square(paths, self.resolution)
        return images   # (S, 3, H, W)


def collate_fn(batch: List[torch.Tensor]) -> torch.Tensor:
    """
    将不同帧数的场景 stack 成 (B, S, 3, H, W)。
    当前实现：batch_size=1（每次一个场景），直接 unsqueeze。
    """
    return batch[0].unsqueeze(0)   # (1, S, 3, H, W)


# ═══════════════════════════════════════════════════════════════════
# 4. 教师推理（生成伪标签）
# ═══════════════════════════════════════════════════════════════════

@torch.no_grad()
def teacher_forward(
    teacher: nn.Module,
    images:  torch.Tensor,   # (B, S, 3, H, W)
    dtype:   torch.dtype,
    device:  torch.device,
) -> Dict[str, torch.Tensor]:
    """
    教师模型完整前向推理，返回所有中间/最终输出作为蒸馏目标。
    """
    images = images.to(device, dtype=dtype)

    with torch.cuda.amp.autocast(dtype=dtype):
        aggregated_tokens_list, patch_start_idx = teacher.aggregator(images)

    with torch.cuda.amp.autocast(enabled=False):
        pose_enc_list = teacher.camera_head(aggregated_tokens_list)
        depth, depth_conf = teacher.depth_head(
            aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx)
        pts3d, pts3d_conf = teacher.point_head(
            aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx)

    return {
        "tokens":       aggregated_tokens_list[-1].detach(),   # 最后一层 tokens
        "pose_enc":     pose_enc_list[-1].detach(),
        "depth":        depth.detach(),
        "depth_conf":   depth_conf.detach(),
        "world_points": pts3d.detach(),
        "pts3d_conf":   pts3d_conf.detach(),
    }


# ═══════════════════════════════════════════════════════════════════
# 5. 学生推理
# ═══════════════════════════════════════════════════════════════════

def student_forward(
    student: nn.Module,
    images:  torch.Tensor,   # (B, S, 3, H, W)
    dtype:   torch.dtype,
    device:  torch.device,
) -> Dict[str, torch.Tensor]:
    images = images.to(device, dtype=dtype)

    with torch.cuda.amp.autocast(dtype=dtype):
        aggregated_tokens_list, patch_start_idx = student.aggregator(images)

    with torch.cuda.amp.autocast(enabled=False):
        pose_enc_list = student.camera_head(aggregated_tokens_list)
        depth, depth_conf = student.depth_head(
            aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx)
        pts3d, pts3d_conf = student.point_head(
            aggregated_tokens_list, images=images, patch_start_idx=patch_start_idx)

    return {
        "tokens":       aggregated_tokens_list[-1],
        "pose_enc":     pose_enc_list[-1],
        "depth":        depth,
        "depth_conf":   depth_conf,
        "world_points": pts3d,
        "pts3d_conf":   pts3d_conf,
    }


# ═══════════════════════════════════════════════════════════════════
# 6. 蒸馏损失
# ═══════════════════════════════════════════════════════════════════

def distill_loss(
    student_out: Dict[str, torch.Tensor],
    teacher_out: Dict[str, torch.Tensor],
    lambda_depth:  float = 1.0,
    lambda_pose:   float = 1.0,
    lambda_points: float = 1.0,
    lambda_token:  float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    计算学生和教师输出之间的蒸馏损失。

    - token loss  : MSE，对齐中间特征表示
    - depth loss  : L1，对齐深度图
    - pose loss   : MSE，对齐相机姿态编码
    - points loss : L1，对齐 3D 世界坐标
    """
    # token 对齐：学生 tokens 可能比教师少（12层 vs 24层输出），
    # 取最后一层对齐（形状相同，都是 aggregated_tokens[-1]）
    t_s = student_out["tokens"].float()
    t_t = teacher_out["tokens"].float()

    # 如果层数不同导致 token 维度不同，用线性插值对齐
    if t_s.shape != t_t.shape:
        t_s = F.interpolate(
            t_s.flatten(0, 1).unsqueeze(1),
            size=t_t.shape[-1], mode="linear", align_corners=False
        ).squeeze(1).reshape(t_t.shape)

    l_token  = F.mse_loss(t_s, t_t)
    l_depth  = F.l1_loss(student_out["depth"].float(),        teacher_out["depth"].float())
    l_pose   = F.mse_loss(student_out["pose_enc"].float(),    teacher_out["pose_enc"].float())
    l_points = F.l1_loss(student_out["world_points"].float(), teacher_out["world_points"].float())

    total = (lambda_token  * l_token
           + lambda_depth  * l_depth
           + lambda_pose   * l_pose
           + lambda_points * l_points)

    breakdown = {
        "token":  l_token.item(),
        "depth":  l_depth.item(),
        "pose":   l_pose.item(),
        "points": l_points.item(),
        "total":  total.item(),
    }
    return total, breakdown


# ═══════════════════════════════════════════════════════════════════
# 7. 训练主循环
# ═══════════════════════════════════════════════════════════════════

def train(args):
    # ── 设备 & dtype ────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype  = torch.bfloat16 if (
        device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    ) else torch.float16
    print(f"[INFO] device={device}  dtype={dtype}")

    # ── 教师模型 ─────────────────────────────────────────────────
    teacher = load_teacher(args.teacher_model, device)

    # ── 学生模型 ─────────────────────────────────────────────────
    student = build_student(
        teacher,
        student_layers=args.student_layers,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    ).to(device).train()

    # ── 优化器（只优化 LoRA 参数）───────────────────────────────
    lora_params = [p for p in student.parameters() if p.requires_grad]
    optimizer   = torch.optim.AdamW(lora_params, lr=args.lr, weight_decay=1e-4)

    # 余弦退火学习率（CosineAnnealingLR 对任意 epoch 数都稳定）
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.lr * 0.01,
    )

    # ── 数据集 ───────────────────────────────────────────────────
    dataset = SceneDataset(
        args.data_dir,
        single_scene=args.single_scene,
        resolution=518,
        max_frames=args.max_frames,
    )
    loader = DataLoader(
        dataset,
        batch_size=1,            # 每次一个场景（多帧），batch_size 固定为 1
        shuffle=True,
        num_workers=0,           # vggt 预处理不适合多进程
        collate_fn=collate_fn,
    )

    # ── 输出目录 ─────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    best_loss   = float("inf")
    global_step = 0

    print(f"\n[INFO] 开始训练，共 {args.epochs} epochs，"
          f"每 epoch 最多 {args.steps_per_epoch} steps")
    print(f"[INFO] 损失权重：token={args.lambda_token}  depth={args.lambda_depth}  "
          f"pose={args.lambda_pose}  points={args.lambda_points}")

    for epoch in range(1, args.epochs + 1):
        epoch_losses = {"token": 0., "depth": 0., "pose": 0., "points": 0., "total": 0.}
        n_steps = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for images in pbar:
            if n_steps >= args.steps_per_epoch:
                break

            images = images.to(device)   # (1, S, 3, H, W)

            # 教师推理（no_grad，生成伪标签）
            teacher_out = teacher_forward(teacher, images, dtype, device)

            # 学生推理（需要梯度）
            student_out = student_forward(student, images, dtype, device)

            # 损失
            loss, breakdown = distill_loss(
                student_out, teacher_out,
                lambda_depth=args.lambda_depth,
                lambda_pose=args.lambda_pose,
                lambda_points=args.lambda_points,
                lambda_token=args.lambda_token,
            )

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
            optimizer.step()

            # 统计
            for k, v in breakdown.items():
                epoch_losses[k] += v
            n_steps     += 1
            global_step += 1

            pbar.set_postfix({
                "loss": f"{breakdown['total']:.4f}",
                "lr":   f"{optimizer.param_groups[0]['lr']:.2e}",
            })

        # epoch 结束统计
        for k in epoch_losses:
            epoch_losses[k] /= max(n_steps, 1)

        print(f"[Epoch {epoch:3d}]  "
              f"total={epoch_losses['total']:.4f}  "
              f"token={epoch_losses['token']:.4f}  "
              f"depth={epoch_losses['depth']:.4f}  "
              f"pose={epoch_losses['pose']:.4f}  "
              f"points={epoch_losses['points']:.4f}  "
              f"lr={optimizer.param_groups[0]['lr']:.2e}")

        # epoch 结束后更新学习率
        scheduler.step()

        # 保存最优模型
        if epoch_losses["total"] < best_loss:
            best_loss = epoch_losses["total"]
            save_path = os.path.join(args.output_dir, "student_best.pt")
            torch.save(student, save_path)
            print(f"  → 保存最优模型：{save_path}  (loss={best_loss:.4f})")

        # 定期保存 checkpoint
        if epoch % args.save_every == 0:
            ckpt_path = os.path.join(args.output_dir, f"student_epoch{epoch:03d}.pt")
            torch.save(student, ckpt_path)

    # 保存最终模型
    final_path = os.path.join(args.output_dir, "student_final.pt")
    torch.save(student, final_path)
    print(f"\n[INFO] 训练完成，最终模型：{final_path}")
    print(f"[INFO] 最优 loss：{best_loss:.4f}")

    # ── 加载验证 ─────────────────────────────────────────────────
    print("\n[INFO] 验证学生模型加载...")
    student_loaded = torch.load(
        os.path.join(args.output_dir, "student_best.pt"),
        map_location=device, weights_only=False
    )
    student_loaded.eval()
    print("[INFO] 加载成功 ✓")
    print(f"\n   使用方式（与原始 VGGT 完全相同）：")
    print(f"     model = torch.load('student_best.pt', map_location='cuda', weights_only=False)")
    print(f"     model.eval()")
    print(f"     with torch.cuda.amp.autocast(dtype=dtype):")
    print(f"         aggregated_tokens_list, ps_idx = model.aggregator(images)")


# ═══════════════════════════════════════════════════════════════════
# 8. 参数
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="VGGT 知识蒸馏（LoRA + 12层学生）")

    # 路径
    parser.add_argument("--teacher_model", default="model.pt",       help="教师模型路径")
    parser.add_argument("--data_dir",      required=True,            help="训练数据目录")
    parser.add_argument("--output_dir",    default="distill_output", help="输出目录")
    parser.add_argument("--single_scene",  action="store_true",      help="data_dir 直接是图片目录")

    # 学生架构
    parser.add_argument("--student_layers", type=int,   default=12,   help="frame/global blocks 层数（默认 12）")
    parser.add_argument("--lora_rank",      type=int,   default=16,   help="LoRA rank（默认 16）")
    parser.add_argument("--lora_alpha",     type=float, default=32.0, help="LoRA alpha（默认 32）")

    # 训练
    parser.add_argument("--epochs",          type=int,   default=50,   help="训练 epoch 数")
    parser.add_argument("--steps_per_epoch", type=int,   default=100,  help="每 epoch 最多 step 数")
    parser.add_argument("--lr",              type=float, default=1e-4, help="学习率")
    parser.add_argument("--max_frames",      type=int,   default=8,    help="每场景最多帧数（显存限制）")
    parser.add_argument("--save_every",      type=int,   default=10,   help="每 N epoch 保存一次 checkpoint")

    # 损失权重
    parser.add_argument("--lambda_token",  type=float, default=1.0, help="token 对齐损失权重")
    parser.add_argument("--lambda_depth",  type=float, default=1.0, help="depth 损失权重")
    parser.add_argument("--lambda_pose",   type=float, default=1.0, help="pose 损失权重")
    parser.add_argument("--lambda_points", type=float, default=1.0, help="world_points 损失权重")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
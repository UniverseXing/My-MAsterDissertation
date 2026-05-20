"""
VGGT Model Pruning Script — NNI L1NormPruner 分层剪枝 + FP16 导出
==================================================================
针对 VGGT model.pt（裸 state_dict）进行分层剪枝。但是没有speedup效果

已确认的模型结构：
  aggregator.patch_embed.blocks.[0-23].{attn.qkv, attn.proj, mlp.fc1, mlp.fc2}
  aggregator.frame_blocks.[0-23].{attn.qkv, attn.proj, mlp.fc1, mlp.fc2}
  aggregator.global_blocks.[0-23].{attn.qkv, attn.proj, mlp.fc1, mlp.fc2}
  camera_head / point_head / depth_head / track_head（--prune-heads 开启）

分层稀疏度（默认）：
  patch_embed.blocks  →  10%  底层图像特征，最保守，直接影响 BA inliers
  frame_blocks        →  20%  帧级 Transformer
  global_blocks       →  25%  全局 Transformer
  *_head              →  30%  任务头（需 --prune-heads）

NNI 剪枝流程：
  1. 将各组 Linear 封装为 FlatModel（nn.ModuleDict）
  2. 按组分别构建 config_list，每组独立稀疏度
  3. NNI L1NormPruner.compress() 生成掩码
  4. 手动将 mask 乘到 weight（修复 ModelSpeedup 失败时权重未置零的问题）
  5. 将剪枝后权重写回 state_dict
  6. 导出 FP32 + FP16 两个版本

安装依赖：
    pip install torch nni

用法：
    python prune_vggt.py                         # 默认分层稀疏度
    python prune_vggt.py --inspect-only          # 仅打印目标层
    python prune_vggt.py --prune-heads           # 同时剪枝任务 head
    python prune_vggt.py --fp16-only             # 只做 FP16 转换，不剪枝
    python prune_vggt.py \\
        --sparsity-patch  0.05 \\
        --sparsity-frame  0.10 \\
        --sparsity-global 0.15 \\
        --sparsity-head   0.20
"""

import argparse
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════════
# 已确认的 VGGT 结构常量
# ═══════════════════════════════════════════════════════════════════

NUM_BLOCKS = 24

BLOCK_LINEAR_SUFFIXES = ["attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"]

# 各分组：名称 → (路径前缀, 默认稀疏度, 描述)
GROUPS: Dict[str, dict] = {
    "patch_embed": {
        "prefix":   "aggregator.patch_embed.blocks",
        "default_sparsity": 0.10,
        "desc":     "底层图像特征（最保守，直接影响 BA inliers）",
    },
    "frame": {
        "prefix":   "aggregator.frame_blocks",
        "default_sparsity": 0.20,
        "desc":     "帧级 Transformer",
    },
    "global": {
        "prefix":   "aggregator.global_blocks",
        "default_sparsity": 0.25,
        "desc":     "全局 Transformer（影响最小）",
    },
}

HEAD_PREFIXES       = ["camera_head", "point_head", "depth_head", "track_head"]
HEAD_DEFAULT_SPARSITY = 0.30


# ═══════════════════════════════════════════════════════════════════
# 数据结构
# ═══════════════════════════════════════════════════════════════════

@dataclass
class LayerTarget:
    name:     str    # state_dict 模块路径（不含 .weight）
    sparsity: float
    group:    str


# ═══════════════════════════════════════════════════════════════════
# 1. 加载 state_dict
# ═══════════════════════════════════════════════════════════════════

def load_state_dict(model_path: str) -> dict:
    print(f"[INFO] 加载：{model_path}")
    obj = torch.load(model_path, map_location="cpu", weights_only=False)

    if isinstance(obj, nn.Module):
        m = obj.module if hasattr(obj, "module") else obj
        print(f"[INFO] 格式：nn.Module ({type(m).__name__})")
        sd = m.state_dict()
    elif isinstance(obj, torch.jit.ScriptModule):
        print("[INFO] 格式：TorchScript")
        sd = obj.state_dict()
    elif isinstance(obj, dict):
        sd = None
        for key in ("model", "model_state_dict", "state_dict"):
            if key in obj:
                v = obj[key]
                sd = v.state_dict() if isinstance(v, nn.Module) else v
                print(f"[INFO] 格式：checkpoint['{key}']")
                break
        if sd is None:
            print("[INFO] 格式：裸 state_dict")
            sd = obj
    else:
        print(f"[ERROR] 未知格式：{type(obj)}")
        sys.exit(1)

    # 剥离 DataParallel/DDP 的 module. 前缀
    if all(k.startswith("module.") for k in sd.keys()):
        print("[INFO] 检测到 module. 前缀（DDP），自动剥离")
        sd = {k[len("module."):]: v for k, v in sd.items()}

    n_linear = sum(
        1 for k, v in sd.items()
        if k.endswith(".weight") and isinstance(v, torch.Tensor) and v.dim() == 2
    )
    print(f"[INFO] state_dict 共 {len(sd)} 个键，其中 Linear 层：{n_linear}")
    return sd


# ═══════════════════════════════════════════════════════════════════
# 2. 构建分层目标列表
# ═══════════════════════════════════════════════════════════════════

def build_targets(sd: dict, sparsities: dict, prune_heads: bool) -> List[LayerTarget]:
    targets: List[LayerTarget] = []

    print("\n[INFO] 目标层识别：")
    for gname, cfg in GROUPS.items():
        sp     = sparsities.get(gname, cfg["default_sparsity"])
        prefix = cfg["prefix"]
        found = missed = 0
        for i in range(NUM_BLOCKS):
            for suffix in BLOCK_LINEAR_SUFFIXES:
                name = f"{prefix}.{i}.{suffix}"
                if f"{name}.weight" in sd:
                    targets.append(LayerTarget(name=name, sparsity=sp, group=gname))
                    found += 1
                else:
                    missed += 1
        status = "✓" if found > 0 else "✗"
        print(f"  {status} {gname:12s}  命中={found:3d}  未命中={missed}  "
              f"稀疏度={sp:.0%}  （{cfg['desc']}）")

    if prune_heads:
        sp_head = sparsities.get("head", HEAD_DEFAULT_SPARSITY)
        count = 0
        for k, v in sd.items():
            if not (k.endswith(".weight") and isinstance(v, torch.Tensor) and v.dim() == 2):
                continue
            layer = k[:-len(".weight")]
            if any(layer.startswith(p) for p in HEAD_PREFIXES):
                targets.append(LayerTarget(name=layer, sparsity=sp_head, group="head"))
                count += 1
        print(f"  ✓ {'head':12s}  命中={count:3d}  稀疏度={sp_head:.0%}  （任务头）")
    else:
        n = sum(
            1 for k, v in sd.items()
            if k.endswith(".weight") and isinstance(v, torch.Tensor) and v.dim() == 2
            and any(k[:-len(".weight")].startswith(p) for p in HEAD_PREFIXES)
        )
        print(f"  - {'head':12s}  {n} 层未选入（加 --prune-heads 开启）")

    return targets


def print_summary(sd: dict, targets: List[LayerTarget]):
    print("\n" + "═" * 72)
    print("  分层剪枝目标摘要")
    print("═" * 72)
    group_stats: Dict[str, dict] = {}
    for t in targets:
        g = group_stats.setdefault(t.group, {"count": 0, "params": 0, "sparsity": t.sparsity})
        g["count"] += 1
        w = sd.get(f"{t.name}.weight")
        if w is not None:
            g["params"] += w.numel()

    total_target_params = sum(s["params"] for s in group_stats.values())
    total_params = sum(v.numel() for v in sd.values() if isinstance(v, torch.Tensor))

    for g, s in group_stats.items():
        print(f"  {g:12s}  {s['count']:3d} 层  "
              f"参数量={s['params']:>13,}  稀疏度={s['sparsity']:.0%}")
    print(f"\n  目标层参数量  : {total_target_params:,}  "
          f"（占总量 {total_target_params / total_params:.1%}）")
    print(f"  总参数量      : {total_params:,}")
    print("═" * 72)


# ═══════════════════════════════════════════════════════════════════
# 3. FlatModel：将 state_dict 中的 Linear 层封装为 nn.ModuleDict
#    键名用 "__" 替换 "."，保证路径唯一且符合 Python 属性命名
# ═══════════════════════════════════════════════════════════════════

class _FlatLinear(nn.Module):
    """单个 Linear 层封装，供 NNI 识别。"""
    def __init__(self, weight: torch.Tensor, bias: Optional[torch.Tensor]):
        super().__init__()
        out_f, in_f = weight.shape
        self.linear = nn.Linear(in_f, out_f, bias=(bias is not None))
        with torch.no_grad():
            self.linear.weight.copy_(weight.float())
            if bias is not None:
                self.linear.bias.copy_(bias.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def build_flat_model(
    sd: dict,
    targets: List[LayerTarget],
    device: torch.device,
) -> Tuple[nn.ModuleDict, Dict[str, str]]:
    """
    返回：
      flat_model : nn.ModuleDict，key = safe_name（点号替换为双下划线）
      name_map   : {safe_name → original_name}
    NNI 中的 op_name 为 "<safe_name>.linear"。
    """
    modules = {}
    name_map: Dict[str, str] = {}

    for t in targets:
        wk = f"{t.name}.weight"
        bk = f"{t.name}.bias"
        if wk not in sd:
            continue
        safe = t.name.replace(".", "__")
        modules[safe] = _FlatLinear(sd[wk], sd.get(bk))
        name_map[safe] = t.name

    flat_model = nn.ModuleDict(modules).to(device)
    return flat_model, name_map


# ═══════════════════════════════════════════════════════════════════
# 4. NNI 分层剪枝
# ═══════════════════════════════════════════════════════════════════

def prune_nni_layerwise(
    sd: dict,
    targets: List[LayerTarget],
    device: torch.device,
    pruner_name: str = "l1",
) -> dict:
    """
    核心流程：
      1. 按组分别构建 config_list（每组独立 sparse_ratio）
      2. 整体送入指定 Pruner（l1 / l2 / fpgm，一次 compress 生成所有掩码）
      3. 【关键修复】compress() 后立即手动 weight *= mask，
         不依赖 ModelSpeedup（ModelSpeedup 对 FlatModel 的 forward 有限制）
      4. 将置零后的权重写回 state_dict
    """
    from nni.compression.pruning import L1NormPruner, L2NormPruner, FPGMPruner

    PRUNER_MAP = {
        "l1":   L1NormPruner,
        "l2":   L2NormPruner,
        "fpgm": FPGMPruner,
    }
    if pruner_name not in PRUNER_MAP:
        print(f"[ERROR] 不支持的 pruner：{pruner_name}，可选：{list(PRUNER_MAP.keys())}")
        sys.exit(1)
    PrunerClass = PRUNER_MAP[pruner_name]
    print(f"[INFO] 剪枝算法：{pruner_name.upper()} ({PrunerClass.__name__})")

    print(f"\n[INFO] 构建 FlatModel...")
    flat_model, name_map = build_flat_model(sd, targets, device)
    flat_model.eval()
    print(f"[INFO] FlatModel 包含 {len(name_map)} 个 Linear 层")

    # 按组构建 config_list，每组独立 sparse_ratio
    # targets 中同一 safe_name 的 group/sparsity 保持一致
    safe_to_target: Dict[str, LayerTarget] = {
        t.name.replace(".", "__"): t for t in targets if f"{t.name}.weight" in sd
    }

    # 将同组的 op_name 归并到同一条 config
    group_ops: Dict[str, List[str]] = {}
    group_sparsity: Dict[str, float] = {}
    for safe, t in safe_to_target.items():
        op = f"{safe}.linear"
        group_ops.setdefault(t.group, []).append(op)
        group_sparsity[t.group] = t.sparsity

    config_list = [
        {
            "op_names": ops,
            "sparse_ratio": group_sparsity[g],
            "op_types": ["Linear"],

        }
        for g, ops in group_ops.items()
    ]

    print(f"[INFO] NNI config_list（共 {len(config_list)} 组）：")
    for cfg in config_list:
        g = [g for g, ops in group_ops.items() if ops == cfg["op_names"]][0]
        print(f"  {g:12s}  {len(cfg['op_names']):3d} 层  sparse_ratio={cfg['sparse_ratio']:.0%}")

    # ── NNI compress（生成结构化掩码，用于获取行重要性分数）────────
    print(f"\n[INFO] {PrunerClass.__name__}.compress()...")
    pruner = PrunerClass(flat_model, config_list)
    _, masks = pruner.compress()
    pruner.unwrap_model()
    print(f"[INFO] 掩码生成完毕，共 {len(masks)} 个条目")

    # ── 将 NNI 行级掩码转换为 elementwise 非结构化掩码 ──────────
    # NNI 结构化剪枝整行置零 → 输出特征完全消失 → BA inliers 暴跌
    # 解法：用各 pruner 对应的分数函数对单个权重元素排序，
    #       取最小的 sparsity 比例的元素置零（非结构化），
    #       每行仍有值，输出特征保留，精度损失最小
    print("[INFO] 转换为 elementwise 非结构化掩码并应用...")
    applied = skipped = 0
    for safe in name_map:
        nni_key = f"{safe}.linear"
        t = safe_to_target[safe]

        if nni_key not in masks:
            skipped += 1
            continue

        w = flat_model[safe].linear.weight.detach()  # [out, in]
        n_prune = int(w.numel() * t.sparsity)
        if n_prune == 0:
            applied += 1
            continue

        if pruner_name == "l1":
            scores = w.abs()
        elif pruner_name == "l2":
            scores = w.pow(2)
        else:  # fpgm
            # 每行与所有行几何中位数的距离：距离越小越不重要
            row_norms = w.norm(dim=1, keepdim=True)
            median_norm = row_norms.median()
            row_importance = (row_norms - median_norm).abs()
            scores = w.abs() * row_importance.expand_as(w)

        flat_scores = scores.flatten()
        _, indices = torch.topk(flat_scores, k=n_prune, largest=False, sorted=False)
        elem_mask = torch.ones(w.numel(), dtype=torch.float32, device=device)
        elem_mask[indices] = 0.0
        elem_mask = elem_mask.reshape(w.shape)

        with torch.no_grad():
            flat_model[safe].linear.weight.mul_(elem_mask)
        applied += 1

    print(f"[INFO] elementwise 掩码应用：{applied} 层成功，{skipped} 层跳过")

    # ── 验证稀疏度（抽查每组首层）──────────────────────────────────
    print("\n[INFO] 各组实际稀疏度验证（每组抽查首层）：")
    checked_groups: set = set()
    for safe, orig in name_map.items():
        t = safe_to_target[safe]
        if t.group in checked_groups:
            continue
        w = flat_model[safe].linear.weight
        actual = (w == 0).float().mean().item()
        target = t.sparsity
        ok = "✓" if abs(actual - target) < 0.03 else "⚠"
        print(f"  {ok} {t.group:12s}  {orig:60s}  "
              f"目标={target:.0%}  实际={actual:.2%}")
        checked_groups.add(t.group)

    # ── 写回 state_dict ──────────────────────────────────────────
    print("\n[INFO] 写回 state_dict...")
    updated = 0
    for safe, orig in name_map.items():
        try:
            pruned_w = flat_model[safe].linear.weight.detach().cpu()
            # 还原为原始 dtype（可能是 fp16/bf16）
            orig_dtype = sd[f"{orig}.weight"].dtype
            sd[f"{orig}.weight"] = pruned_w.to(orig_dtype)

            if flat_model[safe].linear.bias is not None:
                bk = f"{orig}.bias"
                if bk in sd:
                    orig_bias_dtype = sd[bk].dtype
                    sd[bk] = flat_model[safe].linear.bias.detach().cpu().to(orig_bias_dtype)
            updated += 1
        except Exception as e:
            print(f"  [WARN] 写回失败 {orig}：{e}")

    print(f"[INFO] 已写回 {updated} 个层")
    return sd


# ═══════════════════════════════════════════════════════════════════
# 5. 统计
# ═══════════════════════════════════════════════════════════════════

def calc_group_sparsity(sd: dict, targets: List[LayerTarget]):
    print("\n[统计] 各组实际稀疏度（全量）：")
    group_data: Dict[str, dict] = {}
    for t in targets:
        g = group_data.setdefault(t.group, {"total": 0, "zeros": 0, "target": t.sparsity})
        wk = f"{t.name}.weight"
        if wk in sd:
            w = sd[wk]
            g["total"] += w.numel()
            g["zeros"] += (w == 0).sum().item()

    all_ok = True
    for g, d in group_data.items():
        actual = d["zeros"] / d["total"] if d["total"] else 0
        ok = "✓" if abs(actual - d["target"]) < 0.03 else "⚠"
        if ok == "⚠":
            all_ok = False
        print(f"  {ok} {g:12s}  目标={d['target']:.0%}  实际={actual:.2%}")

    if not all_ok:
        print("  ⚠ 部分组实际稀疏度偏差 >3%，请检查 NNI 掩码是否正确应用")


def global_stats(sd: dict):
    total = zeros = 0
    for v in sd.values():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            total += v.numel()
            zeros += (v == 0).sum().item()
    if total:
        print(f"\n[统计] 浮点参数总量   : {total:,}")
        print(f"[统计] 零值参数量     : {zeros:,}")
        print(f"[统计] 整体稀疏度     : {zeros / total:.2%}")


# ═══════════════════════════════════════════════════════════════════
# 6. 保存（FP32 + FP16）
# ═══════════════════════════════════════════════════════════════════

def save_fp32(sd: dict, path: str):
    sd_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in sd.items()}
    torch.save(sd_cpu, path)
    mb = os.path.getsize(path) / 1024 / 1024
    print(f"[OK] FP32：{path}  ({mb:.1f} MB)")


def save_fp16(sd: dict, path: str):
    sd_fp16 = {}
    for k, v in sd.items():
        if isinstance(v, torch.Tensor) and v.dtype == torch.float32:
            sd_fp16[k] = v.cpu().half()
        else:
            sd_fp16[k] = v.cpu() if isinstance(v, torch.Tensor) else v
    torch.save(sd_fp16, path)
    mb = os.path.getsize(path) / 1024 / 1024
    print(f"[OK] FP16：{path}  ({mb:.1f} MB)  （显存减半）")


# ═══════════════════════════════════════════════════════════════════
# 7. 主流程
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="VGGT 分层剪枝（NNI L1/L2/FPGM）+ FP16 导出"
    )
    parser.add_argument("--model",       default="models/model.pt",        help="输入模型路径")
    parser.add_argument("--output",      default="models/pruned_model_8.pt", help="FP32 输出路径")
    parser.add_argument("--output-fp16", default=None,
                        help="FP16 输出路径（默认：output 同名加 _fp16）")

    parser.add_argument("--sparsity-patch",  type=float, default=0.10,
                        help="patch_embed.blocks 稀疏度（默认 0.10）")
    parser.add_argument("--sparsity-frame",  type=float, default=0.20,
                        help="frame_blocks 稀疏度（默认 0.20）")
    parser.add_argument("--sparsity-global", type=float, default=0.25,
                        help="global_blocks 稀疏度（默认 0.25）")
    parser.add_argument("--sparsity-head",   type=float, default=0.30,
                        help="任务 head 稀疏度（默认 0.30）")

    parser.add_argument("--pruner", default="l1",
                        choices=["l1", "l2", "fpgm"],
                        help="剪枝算法：l1（默认）/ l2 / fpgm")
    parser.add_argument("--prune-heads",  action="store_true",
                        help="同时剪枝 camera/point/depth/track_head")
    parser.add_argument("--fp16-only",    action="store_true",
                        help="只做 FP16 转换，不剪枝")
    parser.add_argument("--no-fp16",      action="store_true",
                        help="不输出 FP16 版本")
    parser.add_argument("--inspect-only", action="store_true",
                        help="仅打印目标层，不执行剪枝")
    args = parser.parse_args()

    # FP16 输出路径
    if args.output_fp16 is None:
        base, ext = os.path.splitext(args.output)
        args.output_fp16 = f"{base}_fp16{ext}"

    # ── 设备（单卡）────────────────────────────────────────────
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(0)
        print(f"[INFO] GPU  : {prop.name}")
        print(f"[INFO] VRAM : {prop.total_memory / 1024**3:.1f} GB")
    else:
        print("[WARN] 未检测到 CUDA，使用 CPU")

    # ── 检查文件 ────────────────────────────────────────────────
    if not os.path.exists(args.model):
        print(f"[ERROR] 找不到：{args.model}")
        sys.exit(1)

    # ── 加载 state_dict ─────────────────────────────────────────
    sd = load_state_dict(args.model)

    # ── FP16-only ───────────────────────────────────────────────
    if args.fp16_only:
        print("\n[INFO] FP16-only 模式（不剪枝，仅转换精度）")
        save_fp16(sd, args.output_fp16)
        orig_mb = os.path.getsize(args.model) / 1024 / 1024
        fp16_mb = os.path.getsize(args.output_fp16) / 1024 / 1024
        print(f"\n✅ 完成！{orig_mb:.1f} MB → {fp16_mb:.1f} MB（{fp16_mb/orig_mb:.0%}）")
        return

    # ── 构建分层目标 ─────────────────────────────────────────────
    sparsities = {
        "patch_embed": args.sparsity_patch,
        "frame":       args.sparsity_frame,
        "global":      args.sparsity_global,
        "head":        args.sparsity_head,
    }
    targets = build_targets(sd, sparsities, args.prune_heads)
    print_summary(sd, targets)

    if not targets:
        print("[ERROR] 未找到任何目标层，退出")
        sys.exit(1)

    if args.inspect_only:
        print("\n[INFO] --inspect-only，不执行剪枝")
        return

    # ── NNI 分层剪枝 ─────────────────────────────────────────────
    try:
        import nni  # noqa: F401
    except ImportError:
        print("[ERROR] NNI 未安装，请先执行：pip install nni")
        sys.exit(1)

    sd = prune_nni_layerwise(sd, targets, device, pruner_name=args.pruner)

    # ── 验证统计 ─────────────────────────────────────────────────
    calc_group_sparsity(sd, targets)
    global_stats(sd)

    # ── 保存 ─────────────────────────────────────────────────────
    print()
    save_fp32(sd, args.output)
    if not args.no_fp16:
        save_fp16(sd, args.output_fp16)

    # ── 体积对比 ─────────────────────────────────────────────────
    orig_mb = os.path.getsize(args.model) / 1024 / 1024
    fp32_mb = os.path.getsize(args.output) / 1024 / 1024
    print(f"\n  原始模型  : {orig_mb:.1f} MB")
    print(f"  剪枝 FP32 : {fp32_mb:.1f} MB  （非结构化剪枝不压缩文件体积）")
    if not args.no_fp16:
        fp16_mb = os.path.getsize(args.output_fp16) / 1024 / 1024
        print(f"  剪枝 FP16 : {fp16_mb:.1f} MB  ← 推荐使用，显存约减半 ✓")

    print(f"\n✅ 完成！")
    print(f"\n   加载方式（FP16）：")
    print(f"     sd = torch.load('{args.output_fp16}', map_location='cuda')")
    print(f"     model.load_state_dict(sd)")
    print(f"     model = model.half().cuda()")
    print(f"\n   若 BA 仍报错，尝试降低稀疏度：")
    print(f"     python prune_vggt.py --sparsity-patch 0.05 --sparsity-frame 0.10 --sparsity-global 0.15")


if __name__ == "__main__":
    main()
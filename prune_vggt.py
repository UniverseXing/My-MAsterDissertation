"""
VGGT Model Pruning Script 
==========================
直接对 state_dict 进行 L1 结构化/非结构化剪枝，完全绕开 nn.Module 重建问题。

已确认的模型结构（state_dict 键名）：
  aggregator.patch_embed.blocks.[0-23].{attn.qkv, attn.proj, mlp.fc1, mlp.fc2}
  aggregator.frame_blocks.[0-23].{attn.qkv, attn.proj, mlp.fc1, mlp.fc2}
  aggregator.global_blocks.[0-23].{attn.qkv, attn.proj, mlp.fc1, mlp.fc2}
  + 各任务 head 中的 Linear 层（--prune-heads 开启）

剪枝方法：
  - 主方案：NNI L1NormPruner（需要 nn.Module，使用精确 FlatModel 封装）
  - 备用：直接对 state_dict 张量做 L1 非结构化置零（无需任何框架依赖）

用法：
    python prune_vggt.py                    # 默认 50% 剪枝 aggregator
    python prune_vggt.py --inspect-only     # 仅打印目标层列表
    python prune_vggt.py --prune-heads      # 同时剪枝任务 head
    python prune_vggt.py --sparsity 0.3     # 自定义稀疏度
    python prune_vggt.py --method direct    # 强制使用直接剪枝（不用NNI）

安装依赖：
    pip install torch nni      # nni 可选，无则自动降级
"""


"""
这是整体调整剪枝率的版本
"""
import argparse
import os
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


# ═══════════════════════════════════════════════════════════════════
# 已确认的 VGGT 结构常量
# ═══════════════════════════════════════════════════════════════════

NUM_BLOCKS = 24

BLOCK_GROUPS = [
    "aggregator.patch_embed.blocks",
    "aggregator.frame_blocks",
    "aggregator.global_blocks",
]

BLOCK_LINEAR_SUFFIXES = [
    "attn.qkv",
    "attn.proj",
    "mlp.fc1",
    "mlp.fc2",
]

VGGT_HEAD_PREFIXES = [
    "camera_head",
    "point_head",
    "depth_head",
    "track_head",
]


# ═══════════════════════════════════════════════════════════════════
# 1. 加载 state_dict（兼容各种保存格式）
# ═══════════════════════════════════════════════════════════════════

def load_state_dict(model_path: str, device: torch.device) -> dict:
    """
    加载 model.pt，统一返回裸 state_dict（OrderedDict）。
    自动处理：完整模型 / checkpoint / 裸 state_dict / DataParallel 前缀。
    """
    print(f"[INFO] 加载：{model_path}")
    obj = torch.load(model_path, map_location=device, weights_only=False)

    # 完整 nn.Module
    if isinstance(obj, nn.Module):
        m = obj.module if hasattr(obj, "module") else obj
        print(f"[INFO] 格式：nn.Module ({type(m).__name__})，提取 state_dict")
        sd = m.state_dict()
    # TorchScript
    elif isinstance(obj, torch.jit.ScriptModule):
        print("[INFO] 格式：TorchScript，提取 state_dict")
        sd = obj.state_dict()
    # dict
    elif isinstance(obj, dict):
        sd = None
        for key in ("model", "model_state_dict", "state_dict"):
            if key in obj:
                v = obj[key]
                sd = v.state_dict() if isinstance(v, nn.Module) else v
                print(f"[INFO] 格式：checkpoint['{key}']")
                break
        if sd is None:
            print("[INFO] 格式：裸 state_dict (OrderedDict)")
            sd = obj
    else:
        print(f"[ERROR] 未知格式：{type(obj)}")
        sys.exit(1)

    # 剥离 DataParallel/DDP 的 "module." 前缀
    if all(k.startswith("module.") for k in sd.keys()):
        print("[INFO] 检测到 module. 前缀（DDP/DataParallel），自动剥离")
        sd = {k[len("module."):]: v for k, v in sd.items()}

    # 移到目标设备
    sd = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in sd.items()}
    print(f"[INFO] state_dict 键总数：{len(sd)}")
    return sd


# ═══════════════════════════════════════════════════════════════════
# 2. 枚举目标 Linear 层（直接基于 state_dict 键名）
# ═══════════════════════════════════════════════════════════════════

def build_target_layer_names(sd: dict, prune_heads: bool = False) -> List[str]:
    """
    先按已知结构精确枚举，再与 state_dict 实际键做交叉验证。
    对 head 部分则直接从 state_dict 扫描（shape 为 2D 的 weight）。
    """
    # 精确枚举 aggregator 的 288 个目标
    candidates = []
    for group in BLOCK_GROUPS:
        for i in range(NUM_BLOCKS):
            for suffix in BLOCK_LINEAR_SUFFIXES:
                candidates.append(f"{group}.{i}.{suffix}")

    # 验证：检查 <name>.weight 是否存在于 sd
    confirmed = [n for n in candidates if f"{n}.weight" in sd]
    missed    = [n for n in candidates if f"{n}.weight" not in sd]

    print(f"\n[INFO] aggregator 目标层：枚举 {len(candidates)}，命中 {len(confirmed)}，未命中 {len(missed)}")
    if missed:
        print(f"  ⚠ 未命中示例（前5）：")
        for n in missed[:5]:
            print(f"    - {n}")

    # 如果命中率低，启动自动扫描补充
    if len(confirmed) < len(candidates) * 0.5:
        print("[INFO] 命中率 <50%，启动全局扫描补充 aggregator 线性层...")
        scanned = _scan_linear_from_sd(sd, prefix_filter="aggregator")
        # 合并，去重
        confirmed = list(dict.fromkeys(confirmed + scanned))
        print(f"[INFO] 扫描后 aggregator 线性层总数：{len(confirmed)}")

    # Head 部分：全局扫描
    head_layers = []
    if prune_heads:
        head_layers = _scan_linear_from_sd(sd, prefix_filter=tuple(VGGT_HEAD_PREFIXES))
        print(f"[INFO] 任务 head 线性层：{len(head_layers)} 个（已加入目标）")
    else:
        n = len(_scan_linear_from_sd(sd, prefix_filter=tuple(VGGT_HEAD_PREFIXES)))
        print(f"[INFO] 任务 head 线性层：{n} 个（未选入，加 --prune-heads 开启）")

    return confirmed + head_layers


def _scan_linear_from_sd(sd: dict, prefix_filter=None) -> List[str]:
    """
    从 state_dict 扫描所有 2D weight（即 Linear 层）。
    prefix_filter: str 或 tuple of str，只返回以此开头的层。
    """
    result = []
    for k, v in sd.items():
        if not k.endswith(".weight"):
            continue
        if not isinstance(v, torch.Tensor) or v.dim() != 2:
            continue
        layer_name = k[:-len(".weight")]
        if prefix_filter is not None:
            if isinstance(prefix_filter, str):
                if not layer_name.startswith(prefix_filter):
                    continue
            else:
                if not any(layer_name.startswith(p) for p in prefix_filter):
                    continue
        result.append(layer_name)
    return result


# ═══════════════════════════════════════════════════════════════════
# 3. 打印摘要
# ═══════════════════════════════════════════════════════════════════

def print_summary(sd: dict, target_names: List[str]):
    all_linear = _scan_linear_from_sd(sd)
    total_params = sum(sd[f"{n}.weight"].numel() for n in target_names if f"{n}.weight" in sd)

    print("\n" + "═" * 70)
    print("  VGGT 剪枝目标摘要")
    print("═" * 70)
    print(f"  state_dict Linear 层总数 : {len(all_linear)}")
    print(f"  本次剪枝目标层数         : {len(target_names)}")
    print(f"  目标层参数量             : {total_params:,}")
    print()
    print("  目标层示例（每组取首条）：")
    shown_groups = set()
    for name in target_names:
        wk = f"{name}.weight"
        if wk not in sd:
            continue
        parts = name.split(".")
        group = ".".join(parts[:3])
        if group not in shown_groups:
            w = sd[wk]
            print(f"    {name:65s}  ({w.shape[1]}→{w.shape[0]})")
            shown_groups.add(group)
    print("═" * 70)


# ═══════════════════════════════════════════════════════════════════
# 4-A. 直接剪枝（无需 nn.Module，操作 state_dict 张量）
# ═══════════════════════════════════════════════════════════════════

def prune_direct(
    sd: dict,
    target_names: List[str],
    sparsity: float,
) -> dict:
    """
    直接对 state_dict 中的 weight 张量做 L1 非结构化置零。
    - 按 L1 范数排序，将最小的 sparsity 比例的权重置零
    - 同时对 bias 做对应行的置零（若存在）
    - 无需任何框架，速度快，兼容性最好
    """
    print(f"\n[INFO] 直接剪枝模式（L1 非结构化）  稀疏度={sparsity:.0%}")
    pruned_count = 0

    for name in target_names:
        wk = f"{name}.weight"
        bk = f"{name}.bias"
        if wk not in sd:
            print(f"  [SKIP] {name}（weight 不存在）")
            continue

        w: torch.Tensor = sd[wk]          # shape: [out, in]
        # 计算每个权重的 L1 值，找到阈值
        flat = w.abs().flatten()
        k = int(flat.numel() * sparsity)
        if k == 0:
            continue
        threshold = flat.kthvalue(k).values.item()
        mask = w.abs() > threshold        # True = 保留

        sd[wk] = w * mask.float()

        # bias 不做置零（bias 维度与 out 对应，非结构化剪枝不改变 out 维度）
        pruned_count += 1

    actual_sparsity = _calc_sparsity(sd, target_names)
    print(f"[INFO] 已处理 {pruned_count} 个线性层")
    print(f"[INFO] 目标层实际稀疏度：{actual_sparsity:.2%}")
    return sd


# ═══════════════════════════════════════════════════════════════════
# 4-B. NNI 剪枝（需要将 state_dict 包装成 FlatModel）
# ═══════════════════════════════════════════════════════════════════

class FlatLinear(nn.Module):
    """将 state_dict 中的单个 Linear 层封装为标准 nn.Linear，路径与键名严格对齐。"""
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor = None):
        super().__init__()
        out_f, in_f = weight.shape
        self.linear = nn.Linear(in_f, out_f, bias=(bias is not None))
        self.linear.weight = nn.Parameter(weight.clone())
        if bias is not None:
            self.linear.bias = nn.Parameter(bias.clone())

    def forward(self, x):
        return self.linear(x)


def build_flat_model(sd: dict, target_names: List[str]) -> Tuple[nn.Module, Dict[str, str]]:
    """
    构建一个扁平的 nn.ModuleDict，键名用下划线替换点号以符合 Python 属性命名。
    返回 (model, {safe_name: original_name}) 映射。
    """
    modules = {}
    name_map = {}  # safe_name → original dotted name

    for orig_name in target_names:
        wk = f"{orig_name}.weight"
        bk = f"{orig_name}.bias"
        if wk not in sd:
            continue
        # 用双下划线替换点，避免 nn.ModuleDict 路径歧义
        safe = orig_name.replace(".", "__")
        modules[safe] = FlatLinear(sd[wk], sd.get(bk))
        name_map[safe] = orig_name

    flat_model = nn.ModuleDict(modules)
    return flat_model, name_map


def prune_nni(
    sd: dict,
    target_names: List[str],
    sparsity: float,
    device: torch.device,
    use_speedup: bool,
) -> dict:
    """
    用 NNI L1NormPruner 剪枝，结果写回 state_dict。
    FlatModel 中每个模块路径为 "<safe_name>.linear"。
    """
    from nni.compression.pruning import L1NormPruner

    print(f"\n[INFO] NNI L1NormPruner  稀疏度={sparsity:.0%}  目标层={len(target_names)}")

    flat_model, name_map = build_flat_model(sd, target_names)
    flat_model = flat_model.to(device)
    flat_model.eval()

    # NNI op_names 对应 FlatModel 中的路径：<safe_name>.linear
    nni_op_names = [f"{safe}.linear" for safe in name_map]

    config_list = [{
        "op_names": nni_op_names,
        "sparse_ratio": sparsity,
        "op_types": ["Linear"],
    }]

    pruner = L1NormPruner(flat_model, config_list)
    _, masks = pruner.compress()
    pruner.unwrap_model()

    # ── 手动应用掩码（无论 ModelSpeedup 是否成功都执行）──────────
    # NNI compress() 只生成 masks，不修改权重本身，必须手动相乘
    print("[INFO] 手动应用掩码到权重（weight × mask）...")
    applied = 0
    for safe, orig in name_map.items():
        nni_op = f"{safe}.linear"
        if nni_op in masks and "weight" in masks[nni_op]:
            w_mask = masks[nni_op]["weight"].to(device)
            with torch.no_grad():
                flat_model[safe].linear.weight.mul_(w_mask)
            applied += 1
    print(f"[INFO] 已对 {applied} 个层应用掩码")

    # ModelSpeedup（可选，做真实结构压缩；失败不影响正确性）
    if use_speedup:
        from nni.compression.speedup import ModelSpeedup
        dummy = torch.randn(1, list(flat_model.values())[0].linear.in_features, device=device)
        print("[INFO] 尝试 ModelSpeedup（真实结构压缩）...")
        try:
            ms = ModelSpeedup(flat_model, dummy, masks, device)
            ms.speedup_model()
            print("[INFO] ModelSpeedup ✓")
        except Exception as e:
            print(f"[WARN] ModelSpeedup 失败：{e}")
            print("[INFO] 已跳过结构压缩，掩码已正确应用（权重置零，形状不变）")

    # 将剪枝后的权重写回 state_dict
    updated = 0
    for safe, orig in name_map.items():
        try:
            pruned_w = flat_model[safe].linear.weight.detach().cpu()
            sd[f"{orig}.weight"] = pruned_w
            if flat_model[safe].linear.bias is not None:
                sd[f"{orig}.bias"] = flat_model[safe].linear.bias.detach().cpu()
            updated += 1
        except Exception as e:
            print(f"  [WARN] 写回失败 {orig}：{e}")

    print(f"[INFO] 已将 {updated} 个层的权重写回 state_dict")
    actual_sparsity = _calc_sparsity(sd, target_names)
    print(f"[INFO] 目标层实际稀疏度：{actual_sparsity:.2%}")
    return sd


# ═══════════════════════════════════════════════════════════════════
# 5. 工具函数
# ═══════════════════════════════════════════════════════════════════

def _calc_sparsity(sd: dict, target_names: List[str]) -> float:
    total = zeros = 0
    for name in target_names:
        wk = f"{name}.weight"
        if wk not in sd:
            continue
        w = sd[wk]
        total += w.numel()
        zeros += (w == 0).sum().item()
    return zeros / total if total > 0 else 0.0


def _global_stats(sd: dict):
    total = zeros = 0
    for v in sd.values():
        if isinstance(v, torch.Tensor) and v.is_floating_point():
            total += v.numel()
            zeros += (v == 0).sum().item()
    sparsity = zeros / total if total else 0
    print(f"[统计] 浮点参数总量   : {total:,}")
    print(f"[统计] 零值参数量     : {zeros:,}")
    print(f"[统计] 整体稀疏度     : {sparsity:.2%}")


def _save(sd: dict, path: str):
    # 将所有 tensor 移回 cpu 再保存
    sd_cpu = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in sd.items()}
    torch.save(sd_cpu, path)
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"\n[OK] 已保存 state_dict：{path}  ({size_mb:.1f} MB)")


# ═══════════════════════════════════════════════════════════════════
# 6. 主流程
# ═══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="VGGT Transformer 线性层剪枝"
    )
    parser.add_argument("--model",     default="models/model.pt",        help="输入模型路径")
    parser.add_argument("--output",    default="models/pruned_model_2.pt", help="输出 state_dict 路径")
    parser.add_argument("--sparsity",  type=float, default=0.4,   help="剪枝稀疏度（默认 0.5）")
    parser.add_argument("--method",    default="auto",
                        choices=["auto", "nni", "direct"],
                        help="auto=优先NNI，direct=直接张量剪枝")
    parser.add_argument("--prune-heads",  action="store_true",
                        help="同时剪枝 camera/point/depth/track_head")
    parser.add_argument("--inspect-only", action="store_true",
                        help="仅打印目标层，不执行剪枝")
    parser.add_argument("--no-speedup",   action="store_true",
                        help="跳过 NNI ModelSpeedup")
    args = parser.parse_args()

    # ── 设备（单卡）────────────────────────────────────────────
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        prop = torch.cuda.get_device_properties(0)
        print(f"[INFO] GPU  : {prop.name}")
        print(f"[INFO] VRAM : {prop.total_memory / 1024**3:.1f} GB")
    else:
        print("[WARN] 未检测到 CUDA，使用 CPU")

    # ── 加载 state_dict ─────────────────────────────────────────
    if not os.path.exists(args.model):
        print(f"[ERROR] 找不到：{args.model}")
        sys.exit(1)

    sd = load_state_dict(args.model, device)

    # ── 枚举目标层（直接基于 state_dict 键名）──────────────────
    target_names = build_target_layer_names(sd, args.prune_heads)

    # ── 打印摘要 ────────────────────────────────────────────────
    print_summary(sd, target_names)

    if not target_names:
        print("[ERROR] 未找到任何目标层，退出")
        sys.exit(1)

    if args.inspect_only:
        print("\n[INFO] --inspect-only 模式，退出（不执行剪枝）")
        return

    # ── 执行剪枝 ────────────────────────────────────────────────
    use_nni = False
    if args.method == "nni":
        use_nni = True
    elif args.method == "auto":
        try:
            import nni  # noqa: F401
            use_nni = True
            print("[INFO] 检测到 NNI，使用 NNI L1NormPruner")
        except ImportError:
            print("[INFO] NNI 未安装，使用直接剪枝模式")

    if use_nni:
        sd = prune_nni(sd, target_names, args.sparsity, device, not args.no_speedup)
    else:
        sd = prune_direct(sd, target_names, args.sparsity)

    # ── 保存 & 统计 ─────────────────────────────────────────────
    _save(sd, args.output)
    _global_stats(sd)

    print(f"\n✅ 完成！输出：{args.output}")
    print("\n   加载剪枝后模型的方式：")
    print("     sd = torch.load('pruned_model.pt', map_location='cpu')")
    print("     model.load_state_dict(sd)   # 需要原始 VGGT 模型定义")


if __name__ == "__main__":
    main()
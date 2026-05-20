"""
Downstream Evaluation — single file, no external imports.
Evaluates all models on ImageNet-100 with three probes:
  1. Classification linear probe  → Top-1 Accuracy
  2. Segmentation linear probe    → patch-level mIoU (dense feature quality)
  3. Latency + parameter count    → efficiency

Models compared:
  - DINOv2 ViT-L/14  (teacher,  304M)
  - DINOv2 ViT-S/14  (baseline, 22M, pretrained)
  - DINOv2 ViT-S/14  (distilled, 22M, your checkpoint)
  - RADIO v2.5-l     (319M)
  - C-RADIO v4-h     (651M)

Usage:
    python evaluate_downstream.py \
        --data_root /home/xingyu/datasets/imagenet100 \
        --student_ckpt /home/xingyu/vggt-main/distill_output/student_final.pth \
        --output_dir /home/xingyu/vggt-main/eval_results

Quick test (1 shard, fewer probe epochs):
    python evaluate_downstream.py \
        --data_root /home/xingyu/datasets/imagenet100 \
        --student_ckpt /home/xingyu/vggt-main/distill_output/student_final.pth \
        --max_shards 2 --probe_epochs 5 --smoke_test
"""

import os, sys, io, glob, math, time, argparse, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from PIL import Image
from torchvision import transforms


# ─────────────────────────────────────────────────────────────────────────────
# Dataset (same as distill_dino.py)
# ─────────────────────────────────────────────────────────────────────────────

def build_val_transform(size=224):
    return transforms.Compose([
        transforms.Resize(int(size * 256 / 224), interpolation=Image.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class ImageNetParquetDataset(Dataset):
    def __init__(self, root, split="train", transform=None, max_shards=None):
        try:
            import pyarrow.parquet as pq
            import pyarrow as pa
        except ImportError:
            raise ImportError("Run: pip install pyarrow --break-system-packages")

        patterns = [
            os.path.join(root, "data", f"{split}-*.parquet"),
            os.path.join(root, split, "*.parquet"),
            os.path.join(root, f"{split}*.parquet"),
            os.path.join(root, "**", f"*{split}*.parquet"),
            os.path.join(root, "data", "*.parquet"),
            os.path.join(root, "*.parquet"),
        ]
        if split == "validation":
            patterns += [
                os.path.join(root, "data", "val-*.parquet"),
                os.path.join(root, "val", "*.parquet"),
            ]

        files = []
        for pat in patterns:
            files = sorted(glob.glob(pat, recursive=True))
            if files:
                break

        if not files:
            raise FileNotFoundError(
                f"No parquet files found for split='{split}' under {root}"
            )
        if max_shards:
            files = files[:max_shards]

        print(f"[Dataset] {split}: {len(files)} shards | {os.path.basename(files[0])}")

        tables = [pq.read_table(f) for f in files]
        self.table = pa.concat_tables(tables)

        cols = set(self.table.schema.names)
        self.img_col = next((c for c in ["image", "img", "pixel_values"] if c in cols), None)
        self.lbl_col = next((c for c in ["label", "labels", "class", "class_index"] if c in cols), None)
        if not self.img_col or not self.lbl_col:
            raise ValueError(f"Cannot find image/label columns. Got: {list(cols)}")

        print(f"[Dataset] {len(self.table):,} rows | "
              f"img='{self.img_col}' lbl='{self.lbl_col}'")

        self.transform = transform or build_val_transform()

    def __len__(self):
        return len(self.table)

    def _decode(self, raw) -> Image.Image:
        if isinstance(raw, dict):
            b = raw.get("bytes") or raw.get("data")
            if b:
                return Image.open(io.BytesIO(b)).convert("RGB")
            p = raw.get("path")
            if p and os.path.exists(p):
                return Image.open(p).convert("RGB")
            raise ValueError(f"Empty image dict: {list(raw.keys())}")
        if isinstance(raw, (bytes, bytearray)):
            return Image.open(io.BytesIO(raw)).convert("RGB")
        raise TypeError(f"Unknown image type: {type(raw)}")

    def __getitem__(self, idx):
        raw   = self.table[self.img_col][idx].as_py()
        label = int(self.table[self.lbl_col][idx].as_py())
        return self.transform(self._decode(raw)), label


# ─────────────────────────────────────────────────────────────────────────────
# Model loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_dinov2(variant, ckpt_path=None, device="cuda"):
    pretrained = (ckpt_path is None)
    model = torch.hub.load("facebookresearch/dinov2", variant,
                           pretrained=pretrained, verbose=False)
    if ckpt_path and os.path.isfile(ckpt_path):
        sd = torch.load(ckpt_path, map_location="cpu")
        if "student" in sd:
            sd = sd["student"]
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"  Loaded ckpt: missing={len(missing)} unexpected={len(unexpected)}")
    return model.to(device).eval()


def load_radio(version, device="cuda"):
    try:
        model = torch.hub.load("NVlabs/RADIO", "radio_model",
                               version=version, progress=True,
                               skip_validation=True)
        return model.to(device).eval()
    except Exception as e:
        print(f"  Warning: failed to load RADIO {version}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_dinov2(model, x):
    """Returns (cls [B,D], patches [B,N,D])"""
    raw = model.module if hasattr(model, "module") else model
    try:
        f = raw.forward_features(x)
        return f["x_norm_clstoken"], f["x_norm_patchtokens"]
    except (AttributeError, KeyError, TypeError):
        pass
    try:
        out = raw.get_intermediate_layers(x, n=1, return_class_token=True)
        patches, cls = out[-1]
        return cls, patches
    except Exception as e:
        raise RuntimeError(f"Cannot extract DINOv2 features: {e}")


def extract_radio(model, x):
    """Returns (cls [B,D], spatial [B,N,D])"""
    try:
        summary, spatial = model(x)
        return summary, spatial
    except Exception:
        out = model(x)
        if isinstance(out, (tuple, list)):
            return out[0], out[1] if len(out) > 1 else out[0].unsqueeze(1)
        return out, out.unsqueeze(1)


def extract_features(model, x, model_type):
    with torch.no_grad():
        if model_type == "dinov2":
            return extract_dinov2(model, x)
        elif model_type == "radio":
            return extract_radio(model, x)
        else:
            raise ValueError(f"Unknown model_type: {model_type}")


# ─────────────────────────────────────────────────────────────────────────────
# Latency benchmark
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def benchmark_latency(model, model_type, device, size=224,
                      batch_size=1, n_warmup=20, n_runs=100):
    model.eval()
    x = torch.randn(batch_size, 3, size, size, device=device)
    for _ in range(n_warmup):
        extract_features(model, x, model_type)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        extract_features(model, x, model_type)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_runs * 1000  # ms


# ─────────────────────────────────────────────────────────────────────────────
# Cache all features (run once per model, reuse for both probes)
# ─────────────────────────────────────────────────────────────────────────────

def cache_features(model, model_type, loader, device, max_batches=None):
    """Returns cls_feats [N,D], patch_feats [N,P,D], labels [N]"""
    all_cls, all_patch, all_labels = [], [], []
    for i, (imgs, labels) in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        imgs = imgs.to(device, non_blocking=True)
        cls, patches = extract_features(model, imgs, model_type)
        all_cls.append(cls.cpu().float())
        all_patch.append(patches.cpu().float())
        all_labels.append(labels)
        if (i + 1) % 20 == 0:
            print(f"    cached {i+1} batches...")
    return (torch.cat(all_cls),
            torch.cat(all_patch),
            torch.cat(all_labels))


# ─────────────────────────────────────────────────────────────────────────────
# Probe 1: Classification (CLS token → linear head)
# ─────────────────────────────────────────────────────────────────────────────

def cls_linear_probe(train_cls, train_labels, val_cls, val_labels,
                     num_classes, epochs=20, lr=1e-3, device="cuda"):
    D = train_cls.shape[1]
    head  = nn.Linear(D, num_classes).to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    train_dl = DataLoader(TensorDataset(train_cls, train_labels),
                          batch_size=1024, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(TensorDataset(val_cls,   val_labels),
                          batch_size=1024, shuffle=False, num_workers=0)
    best = 0.
    for ep in range(epochs):
        head.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(head(x), y)
            optim.zero_grad(); loss.backward(); optim.step()
        sched.step()

        head.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_dl:
                x, y = x.to(device), y.to(device)
                correct += (head(x).argmax(1) == y).sum().item()
                total   += y.size(0)
        acc  = correct / total * 100
        best = max(best, acc)
    print(f"    Classification best Top-1: {best:.2f}%")
    return best


# ─────────────────────────────────────────────────────────────────────────────
# Probe 2: Segmentation (patch tokens → linear head, patch-level mIoU)
# Each patch inherits the image-level label as a pseudo-label.
# This measures whether spatial features are discriminative,
# which correlates well with real segmentation quality.
# ─────────────────────────────────────────────────────────────────────────────

def seg_linear_probe(train_patch, train_labels, val_patch, val_labels,
                     num_classes, epochs=10, lr=1e-3, device="cuda"):
    B_tr, N, D = train_patch.shape

    # Expand image labels to all patches
    tr_flat_x = train_patch.reshape(-1, D)                              # [B*N, D]
    tr_flat_y = train_labels.unsqueeze(1).expand(-1, N).reshape(-1)    # [B*N]
    va_flat_x = val_patch.reshape(-1, D)
    va_flat_y = val_labels.unsqueeze(1).expand(-1, N).reshape(-1)

    head  = nn.Linear(D, num_classes).to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)

    train_dl = DataLoader(TensorDataset(tr_flat_x, tr_flat_y),
                          batch_size=4096, shuffle=True,  num_workers=0)
    val_dl   = DataLoader(TensorDataset(va_flat_x, va_flat_y),
                          batch_size=4096, shuffle=False, num_workers=0)
    best_miou = 0.
    for ep in range(epochs):
        head.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(head(x), y)
            optim.zero_grad(); loss.backward(); optim.step()

        head.eval()
        all_pred, all_gt = [], []
        with torch.no_grad():
            for x, y in val_dl:
                all_pred.append(head(x.to(device)).argmax(1).cpu())
                all_gt.append(y)
        pred = torch.cat(all_pred).numpy()
        gt   = torch.cat(all_gt).numpy()

        ious = []
        for c in range(num_classes):
            inter = int(((pred == c) & (gt == c)).sum())
            union = int(((pred == c) | (gt == c)).sum())
            if union > 0:
                ious.append(inter / union)
        miou = float(np.mean(ious)) * 100 if ious else 0.
        best_miou = max(best_miou, miou)
    print(f"    Segmentation best mIoU: {best_miou:.2f}%")
    return best_miou


# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",    default="/home/xingyu/datasets/imagenet100")
    p.add_argument("--student_ckpt", default="",
                   help="Path to distilled student checkpoint (student_final.pth)")
    p.add_argument("--output_dir",   default="./eval_results")
    p.add_argument("--image_size",   type=int,   default=224)
    p.add_argument("--batch_size",   type=int,   default=128)
    p.add_argument("--num_workers",  type=int,   default=8)
    p.add_argument("--num_classes",  type=int,   default=100)
    p.add_argument("--probe_epochs", type=int,   default=20)
    p.add_argument("--probe_lr",     type=float, default=1e-3)
    p.add_argument("--max_shards",   type=int,   default=None,
                   help="Limit train shards (for quick test)")
    p.add_argument("--smoke_test",   action="store_true",
                   help="Cache only 10 batches per split, probe 3 epochs")
    p.add_argument("--skip_radio",   action="store_true",
                   help="Skip RADIO models (if not available)")
    p.add_argument("--device",       default="cuda")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args   = get_args()
    device = args.device
    os.makedirs(args.output_dir, exist_ok=True)

    if args.smoke_test:
        args.probe_epochs = 3
        args.batch_size   = 64

    print("=" * 70)
    print("Downstream Evaluation on ImageNet-100")
    print(f"device={device}  num_classes={args.num_classes}  "
          f"probe_epochs={args.probe_epochs}")
    print("=" * 70)

    # ── Define all models ─────────────────────────────────────────────────
    # (name, loader_fn, model_type)
    model_defs = [
        ("DINOv2-L/14 (teacher)",
         lambda: load_dinov2("dinov2_vitl14", None, device),
         "dinov2"),

        ("DINOv2-S/14 (pretrained)",
         lambda: load_dinov2("dinov2_vits14", None, device),
         "dinov2"),
    ]

    if args.student_ckpt:
        ckpt = args.student_ckpt  # capture for lambda
        model_defs.append((
            "DINOv2-S/14 (distilled)",
            lambda c=ckpt: load_dinov2("dinov2_vits14", c, device),
            "dinov2",
        ))

    if not args.skip_radio:
        for ver in ["radio_v2.5-l", "c-radio_v4-h"]:
            v = ver
            model_defs.append((
                ver,
                lambda v=v: load_radio(v, device),
                "radio",
            ))

    # ── Build data loaders ────────────────────────────────────────────────
    print("\nLoading datasets ...")
    tf = build_val_transform(args.image_size)

    train_ds = ImageNetParquetDataset(
        root=args.data_root, split="train",
        transform=tf, max_shards=args.max_shards,
    )
    try:
        val_ds = ImageNetParquetDataset(
            root=args.data_root, split="validation", transform=tf)
    except FileNotFoundError:
        print("  validation split not found, using 10% of train as val")
        n_val   = max(1000, len(train_ds) // 10)
        n_train = len(train_ds) - n_val
        train_ds, val_ds = torch.utils.data.random_split(
            train_ds, [n_train, n_val],
            generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, num_workers=args.num_workers,
                              pin_memory=True)

    max_cache_batches = 10 if args.smoke_test else None

    # ── Evaluate each model ───────────────────────────────────────────────
    results = {}

    for name, loader_fn, mtype in model_defs:
        print(f"\n{'─'*60}")
        print(f"  {name}")
        print(f"{'─'*60}")

        model = loader_fn()
        if model is None:
            print("  Skipped (model load failed)")
            continue

        params_m = sum(p.numel() for p in model.parameters()) / 1e6

        # Latency
        lat_ms = benchmark_latency(model, mtype, device,
                                   size=args.image_size, batch_size=1)
        print(f"  Params={params_m:.1f}M  Latency(bs=1)={lat_ms:.1f}ms")

        # Cache features
        print("  Caching train features ...")
        tr_cls, tr_patch, tr_labels = cache_features(
            model, mtype, train_loader, device, max_cache_batches)

        print("  Caching val features ...")
        va_cls, va_patch, va_labels = cache_features(
            model, mtype, val_loader, device, max_cache_batches)

        print(f"  Feature dims: cls={tr_cls.shape[1]}  "
              f"patch={tr_patch.shape[1:]}")

        # Probe 1: Classification
        print("  [Probe 1] Classification linear probe ...")
        top1 = cls_linear_probe(
            tr_cls, tr_labels, va_cls, va_labels,
            num_classes=args.num_classes,
            epochs=args.probe_epochs, lr=args.probe_lr, device=device,
        )

        # Probe 2: Segmentation
        print("  [Probe 2] Segmentation linear probe ...")
        miou = seg_linear_probe(
            tr_patch, tr_labels, va_patch, va_labels,
            num_classes=args.num_classes,
            epochs=max(args.probe_epochs // 2, 3),
            lr=args.probe_lr, device=device,
        )

        results[name] = {
            "params_M":    round(params_m, 1),
            "latency_ms":  round(lat_ms, 1),
            "cls_top1":    round(top1, 2),
            "seg_miou":    round(miou, 2),
        }

        del model, tr_cls, tr_patch, va_cls, va_patch
        torch.cuda.empty_cache()

    # ── Summary table ─────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"{'Model':<35} {'Params':>8} {'Lat(ms)':>9} "
          f"{'Cls Top1':>9} {'Seg mIoU':>9}")
    print("─" * 72)
    for name, r in results.items():
        print(f"{name:<35} "
              f"{r['params_M']:>7.1f}M "
              f"{r['latency_ms']:>8.1f}  "
              f"{r['cls_top1']:>8.2f}%"
              f"{r['seg_miou']:>8.2f}%")
    print("=" * 72)

    # Save
    out_path = os.path.join(args.output_dir, "eval_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {out_path}")

    # Also save a markdown table for easy copy-paste into paper
    md_path = os.path.join(args.output_dir, "eval_results.md")
    with open(md_path, "w") as f:
        f.write("| Model | Params | Latency (ms) | Cls Top-1 (%) | Seg mIoU (%) |\n")
        f.write("|---|---|---|---|---|\n")
        for name, r in results.items():
            f.write(f"| {name} | {r['params_M']}M | {r['latency_ms']} "
                    f"| {r['cls_top1']} | {r['seg_miou']} |\n")
    print(f"Markdown table: {md_path}")


if __name__ == "__main__":
    main()
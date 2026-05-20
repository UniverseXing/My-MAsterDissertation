"""
DINOv2 Knowledge Distillation (single-file, no external imports)
Teacher: DINOv2 ViT-L/14  ->  Student: DINOv2 ViT-S/14
Loss = alpha * MSE(proj(patch_S), patch_T) + beta * MSE(proj(cls_S), cls_T)

Smoke test (single GPU):
    python distill_dino.py \
        --data_root /home/xingyu/datasets/imagenet100 \
        --max_shards 1 --epochs 1 --batch_size 32 --smoke_test

Full training (4x H20):
    torchrun --nproc_per_node=4 distill_dino.py \
        --data_root /home/xingyu/datasets/imagenet100 \
        --output_dir /home/xingyu/vggt-main/distill_output \
        --epochs 100 --batch_size 256 --num_workers 8
"""

import os, sys, io, glob, math, time, argparse, datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.cuda.amp import GradScaler
from PIL import Image
from torchvision import transforms


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

def build_train_transform(size=224):
    return transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.2, 1.0), interpolation=Image.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

def build_val_transform(size=224):
    return transforms.Compose([
        transforms.Resize(int(size * 256 / 224), interpolation=Image.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class ImageNetParquetDataset(Dataset):
    """
    Reads HuggingFace-style parquet shards.
    Schema: image: struct<bytes: binary, path: string>, label: int64
    Supports layouts:
        root/data/train-*.parquet   (imagenet100 default)
        root/train/*.parquet
        root/*.parquet
    """
    def __init__(self, root, split="train", transform=None, max_shards=None):
        try:
            import pyarrow.parquet as pq
            import pyarrow as pa
        except ImportError:
            raise ImportError("Run: pip install pyarrow --break-system-packages")

        # Search patterns in priority order
        patterns = [
            os.path.join(root, "data", f"{split}-*.parquet"),
            os.path.join(root, split, "*.parquet"),
            os.path.join(root, f"{split}*.parquet"),
            os.path.join(root, "**", f"*{split}*.parquet"),
            os.path.join(root, "data", "*.parquet"),
            os.path.join(root, "*.parquet"),
        ]
        # Also try "val" as alias for "validation"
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
                f"No parquet files found for split='{split}' under {root}\n"
                f"Run inspect_parquet.py to diagnose the directory structure."
            )

        if max_shards:
            files = files[:max_shards]

        print(f"[Dataset] split={split} | {len(files)} shards | first={os.path.basename(files[0])}")

        tables = [pq.read_table(f) for f in files]
        self.table = pa.concat_tables(tables)

        cols = set(self.table.schema.names)
        self.img_col = next((c for c in ["image", "img", "pixel_values"] if c in cols), None)
        self.lbl_col = next((c for c in ["label", "labels", "class", "class_index"] if c in cols), None)
        if not self.img_col or not self.lbl_col:
            raise ValueError(f"Cannot find image/label columns. Available: {list(cols)}")

        print(f"[Dataset] {len(self.table):,} rows | "
              f"img_col='{self.img_col}' lbl_col='{self.lbl_col}'")

        self.transform = transform or build_train_transform()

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
            raise ValueError(f"Image dict has no usable bytes. Keys: {list(raw.keys())}")
        if isinstance(raw, (bytes, bytearray)):
            return Image.open(io.BytesIO(raw)).convert("RGB")
        raise TypeError(f"Unknown image type: {type(raw)}")

    def __getitem__(self, idx):
        raw   = self.table[self.img_col][idx].as_py()
        label = int(self.table[self.lbl_col][idx].as_py())
        img   = self._decode(raw)
        return self.transform(img), label


# ─────────────────────────────────────────────────────────────────────────────
# Model helpers
# ─────────────────────────────────────────────────────────────────────────────

class ProjectionHead(nn.Module):
    def __init__(self, in_dim, out_dim, use_mlp=False):
        super().__init__()
        if use_mlp:
            h = (in_dim + out_dim) // 2
            self.proj = nn.Sequential(
                nn.Linear(in_dim, h, bias=False), nn.GELU(),
                nn.LayerNorm(h),
                nn.Linear(h, out_dim, bias=False),
            )
        else:
            self.proj = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x):
        return self.proj(x)


def extract_features(model, x):
    """
    Returns (cls [B,D], patches [B,N,D]) from DINOv2.
    Unwraps DDP/DataParallel before calling model-specific APIs,
    because DDP.forward() returns a tensor, not the feature dict.
    """
    # Unwrap DDP or DataParallel to get the raw ViT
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
    except Exception:
        pass
    raise RuntimeError(
        "Cannot extract DINOv2 features. "
        "Load via: torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')"
    )


# ─────────────────────────────────────────────────────────────────────────────
# LR / DDP / Checkpoint
# ─────────────────────────────────────────────────────────────────────────────

def cosine_lr(base, min_lr, warmup, total, epoch):
    if epoch < warmup:
        return base * max(epoch, 1) / warmup
    p = (epoch - warmup) / max(total - warmup, 1)
    return min_lr + 0.5 * (base - min_lr) * (1 + math.cos(math.pi * p))


def setup_ddp(args):
    if "RANK" in os.environ:
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url)
        args.rank       = dist.get_rank()
        args.world_size = dist.get_world_size()
        args.local_rank = int(os.environ["LOCAL_RANK"])
    else:
        args.rank = 0; args.world_size = 1; args.local_rank = 0
    torch.cuda.set_device(args.local_rank)
    return args.rank == 0

def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()

def save_ckpt(path, epoch, student, proj, optimizer, scaler, args):
    raw_s = student.module if hasattr(student, "module") else student
    raw_p = proj.module    if hasattr(proj,    "module") else proj
    torch.save({"epoch": epoch, "student": raw_s.state_dict(),
                "proj_head": raw_p.state_dict(), "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(), "args": vars(args)}, path)
    print(f"  Saved: {path}")

def load_ckpt(path, student, proj, optimizer, scaler):
    ckpt = torch.load(path, map_location="cpu")
    (student.module if hasattr(student,"module") else student).load_state_dict(ckpt["student"])
    (proj.module    if hasattr(proj,   "module") else proj   ).load_state_dict(ckpt["proj_head"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scaler.load_state_dict(ckpt["scaler"])
    return ckpt["epoch"]


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(student, teacher, proj, loader, optimizer, scaler,
                    epoch, args, is_main):
    student.train(); proj.train(); teacher.eval()
    device = torch.device(f"cuda:{args.local_rank}")
    stats  = {"loss": 0., "cls": 0., "patch": 0.}
    n = 0
    t0 = time.time()
    max_iters = 5 if args.smoke_test else len(loader)

    for i, (imgs, _) in enumerate(loader):
        if i >= max_iters:
            break
        imgs = imgs.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                cls_t, patch_t = extract_features(teacher, imgs)
            cls_s, patch_s = extract_features(student, imgs)

            B, N, _ = patch_s.shape
            cls_proj   = proj(cls_s)
            patch_proj = proj(patch_s.reshape(B * N, -1)).reshape(B, N, -1)

            loss_cls   = F.mse_loss(cls_proj,   cls_t.detach())
            loss_patch = F.mse_loss(patch_proj, patch_t.detach())
            loss = args.alpha * loss_patch + args.beta * loss_cls

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if args.clip_grad > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                list(student.parameters()) + list(proj.parameters()), args.clip_grad)
        scaler.step(optimizer)
        scaler.update()

        stats["loss"]  += loss.item()
        stats["cls"]   += loss_cls.item()
        stats["patch"] += loss_patch.item()
        n += 1

        if is_main and (i + 1) % args.log_every == 0:
            print(f"  [E{epoch:03d} {i+1:5d}/{max_iters}]  "
                  f"loss={stats['loss']/n:.4f}  "
                  f"cls={stats['cls']/n:.4f}  "
                  f"patch={stats['patch']/n:.4f}  "
                  f"it/s={(i+1)/(time.time()-t0):.1f}")

    return {k: v / max(n, 1) for k, v in stats.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Args & main
# ─────────────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_root",     default="/home/xingyu/datasets/imagenet100")
    p.add_argument("--image_size",    type=int,   default=224)
    p.add_argument("--num_workers",   type=int,   default=8)
    p.add_argument("--max_shards",    type=int,   default=None)
    p.add_argument("--epochs",        type=int,   default=100)
    p.add_argument("--batch_size",    type=int,   default=256)
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--min_lr",        type=float, default=1e-6)
    p.add_argument("--weight_decay",  type=float, default=0.04)
    p.add_argument("--warmup_epochs", type=int,   default=10)
    p.add_argument("--clip_grad",     type=float, default=3.0)
    p.add_argument("--alpha",         type=float, default=1.0)
    p.add_argument("--beta",          type=float, default=1.0)
    p.add_argument("--teacher_model", default="dinov2_vitl14")
    p.add_argument("--student_model", default="dinov2_vits14")
    p.add_argument("--teacher_dim",   type=int,   default=1024)
    p.add_argument("--student_dim",   type=int,   default=384)
    p.add_argument("--use_mlp_proj",  action="store_true")
    p.add_argument("--output_dir",    default="./distill_output")
    p.add_argument("--resume",        default="")
    p.add_argument("--save_every",    type=int,   default=5)
    p.add_argument("--log_every",     type=int,   default=50)
    p.add_argument("--smoke_test",    action="store_true")
    p.add_argument("--dist_url",      default="env://")
    p.add_argument("--dist_backend",  default="nccl")
    return p.parse_args()


def main():
    args    = get_args()
    is_main = setup_ddp(args)
    device  = torch.device(f"cuda:{args.local_rank}")

    if is_main:
        os.makedirs(args.output_dir, exist_ok=True)
        print("=" * 70)
        print(f"DINOv2 Distillation | GPUs={args.world_size} | device={device}")
        print(f"Teacher={args.teacher_model} | Student={args.student_model}")
        print(f"Data={args.data_root} | Epochs={args.epochs} | BS/GPU={args.batch_size}")
        if args.smoke_test: print("*** SMOKE TEST MODE (5 iters/epoch) ***")
        print("=" * 70)

    # Models
    if is_main: print("Loading teacher (ViT-L/14, frozen) ...")
    teacher = torch.hub.load("facebookresearch/dinov2", args.teacher_model,
                             pretrained=True, verbose=False).to(device)
    teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)

    if is_main: print("Loading student (ViT-S/14) ...")
    student = torch.hub.load("facebookresearch/dinov2", args.student_model,
                             pretrained=False, verbose=False).to(device)

    proj = ProjectionHead(args.student_dim, args.teacher_dim,
                          args.use_mlp_proj).to(device)

    if is_main:
        print(f"Params  teacher={sum(p.numel() for p in teacher.parameters())/1e6:.1f}M  "
              f"student={sum(p.numel() for p in student.parameters())/1e6:.1f}M  "
              f"proj={sum(p.numel() for p in proj.parameters())/1e6:.3f}M")

    if args.world_size > 1:
        student = DDP(student, device_ids=[args.local_rank])
        proj    = DDP(proj,    device_ids=[args.local_rank])

    optimizer = torch.optim.AdamW([
        {"params": student.parameters(), "lr": args.lr},
        {"params": proj.parameters(),    "lr": args.lr * 10},
    ], weight_decay=args.weight_decay)
    scaler = GradScaler()

    # Dataset
    if is_main: print(f"Building dataset from {args.data_root} ...")
    train_ds = ImageNetParquetDataset(
        root=args.data_root, split="train",
        transform=build_train_transform(args.image_size),
        max_shards=args.max_shards,
    )
    sampler = DistributedSampler(train_ds, shuffle=True) if args.world_size > 1 else None
    loader  = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        shuffle=(sampler is None), num_workers=args.num_workers,
        pin_memory=True, drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    if is_main:
        print(f"Train samples={len(train_ds):,} | Batches/GPU={len(loader)}")

    # Resume
    start = 0
    if args.resume and os.path.isfile(args.resume):
        start = load_ckpt(args.resume, student, proj, optimizer, scaler) + 1
        if is_main: print(f"Resumed from epoch {start}")

    log_path = os.path.join(args.output_dir, "train_log.txt")

    # Training loop
    for epoch in range(start, args.epochs):
        if sampler: sampler.set_epoch(epoch)
        lr = cosine_lr(args.lr, args.min_lr, args.warmup_epochs, args.epochs, epoch)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.param_groups[1]["lr"] = lr * 10

        t0 = time.time()
        m  = train_one_epoch(student, teacher, proj, loader,
                              optimizer, scaler, epoch, args, is_main)
        elapsed = time.time() - t0

        if is_main:
            eta  = str(datetime.timedelta(seconds=int(elapsed * (args.epochs - epoch - 1))))
            line = (f"Epoch {epoch:03d}/{args.epochs}  "
                    f"loss={m['loss']:.4f}  cls={m['cls']:.4f}  patch={m['patch']:.4f}  "
                    f"lr={lr:.2e}  time={elapsed:.1f}s  ETA={eta}")
            print(line)
            with open(log_path, "a") as f: f.write(line + "\n")
            if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
                save_ckpt(os.path.join(args.output_dir, f"ckpt_ep{epoch:03d}.pth"),
                          epoch, student, proj, optimizer, scaler, args)

    if is_main:
        raw_s = student.module if hasattr(student, "module") else student
        final = os.path.join(args.output_dir, "student_final.pth")
        torch.save(raw_s.state_dict(), final)
        print(f"\nDone. Student weights saved: {final}")

    cleanup_ddp()


if __name__ == "__main__":
    main()
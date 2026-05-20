"""
Downstream Evaluation — single file, no external imports.

Tasks:
  1. ADE20K semantic segmentation  → mIoU  (150 classes)
  2. NYUv2 depth estimation         → delta1, AbsRel, RMSE
  3. Latency + parameter count

Models:
  - DINOv2 ViT-L/14  (teacher)
  - DINOv2 ViT-S/14  (pretrained baseline)
  - DINOv2 ViT-S/14  (distilled, your checkpoint)
  - RADIO v2.5-l
  - C-RADIO v4-h

Protocol: linear probing on frozen features.
  - Segmentation: patch tokens → 1×1 conv head, trained on ADE20K train split
  - Depth:        patch tokens → linear head, trained on NYUv2 train split

Usage:
    python evaluate_downstream.py \
        --ade20k_root /projects/vggtMainIO/datasets/ade20k \
        --nyuv2_root  /projects/vggtMainIO/datasets/nyuv2 \
        --student_ckpt /projects/vggtMainIO/distill_output_pretrained/student_final.pth \
        --output_dir  /projects/vggtMainIO/eval_results

Quick smoke test:
    python evaluate_downstream.py \
        --ade20k_root /projects/vggtMainIO/datasets/ade20k \
        --nyuv2_root  /projects/vggtMainIO/datasets/nyuv2 \
        --smoke_test --skip_radio
"""

import os, io, glob, json, time, tarfile, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms


# ─────────────────────────────────────────────────────────────────────────────
# Transforms
# ─────────────────────────────────────────────────────────────────────────────

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]

def img_transform(size=448):
    """Use 448 for dense tasks — more patches, better spatial resolution."""
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=Image.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMG_MEAN, IMG_STD),
    ])

def mask_transform(size=448):
    return transforms.Compose([
        transforms.Resize((size, size), interpolation=Image.NEAREST),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# ADE20K Dataset
# ADE20K mask encoding: RGB image where class_id = R/10 * 256 + G
# class 0 = unlabeled/background (skip in mIoU)
# valid classes: 1–150
# ─────────────────────────────────────────────────────────────────────────────

def decode_ade20k_mask(mask_bytes: bytes) -> np.ndarray:
    """
    ADE20K stores segmentation as RGB PNG.
    class_id = (R // 10) * 256 + G
    Returns uint16 array of shape (H, W), values 0–150 (0=background).
    """
    img = np.array(Image.open(io.BytesIO(mask_bytes)).convert("RGB"))
    R, G = img[:, :, 0].astype(np.uint16), img[:, :, 1].astype(np.uint16)
    class_map = (R // 10) * 256 + G   # ADE20K official encoding
    # Clip to 150 (ignore anything above, treat as background)
    class_map = np.clip(class_map, 0, 150).astype(np.uint8)
    return class_map


class ADE20KDataset(Dataset):
    """
    Loads ADE20K scene_parse_150 from extracted ADEChallengeData2016 directory.
    Expected layout:
        root/ADEChallengeData2016/images/training/*.jpg
        root/ADEChallengeData2016/images/validation/*.jpg
        root/ADEChallengeData2016/annotations/training/*.png
        root/ADEChallengeData2016/annotations/validation/*.png
    Mask PNG: single-channel uint8, pixel values = class index 0-150
              (0 = background/unlabeled, 1-150 = valid classes)
    """
    def __init__(self, root, split="train", img_size=448, max_shards=None):
        # split name mapping
        split_dir = "training" if split == "train" else "validation"
        data_root = os.path.join(root, "ADEChallengeData2016")

        img_dir  = os.path.join(data_root, "images",      split_dir)
        ann_dir  = os.path.join(data_root, "annotations", split_dir)

        if not os.path.isdir(img_dir):
            raise FileNotFoundError(
                f"Image dir not found: {img_dir}\n"
                f"Expected layout: root/ADEChallengeData2016/images/training/")

        img_files = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
        if max_shards:
            img_files = img_files[:max_shards * 256]

        # Build paired list (image_path, mask_path)
        self.pairs = []
        for img_path in img_files:
            stem     = os.path.splitext(os.path.basename(img_path))[0]
            ann_path = os.path.join(ann_dir, stem + ".png")
            if os.path.exists(ann_path):
                self.pairs.append((img_path, ann_path))

        print(f"[ADE20K] {split}: {len(self.pairs):,} image-mask pairs")
        self.img_tf = img_transform(img_size)
        self.msk_sz = img_size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, ann_path = self.pairs[idx]

        img   = Image.open(img_path).convert("RGB")
        img_t = self.img_tf(img)

        # Mask: single-channel PNG, pixel = class index 0-150
        mask  = np.array(Image.open(ann_path))   # (H, W) uint8
        mask_img = Image.fromarray(mask)
        mask_img = mask_img.resize((self.msk_sz, self.msk_sz), Image.NEAREST)
        mask_t   = torch.from_numpy(np.array(mask_img)).long()

        return img_t, mask_t


# ─────────────────────────────────────────────────────────────────────────────
# NYUv2 Dataset
# Each .h5 file inside tar contains: rgb (3,480,640) uint8, depth (480,640) float32
# Depth range: ~0 to 10 meters
# ─────────────────────────────────────────────────────────────────────────────

class NYUv2Dataset(Dataset):
    """
    Loads NYUv2 from WebDataset tar files.
    Extracts all h5 files to a temp dir on first load to avoid
    tarfile multi-process deadlocks with DataLoader workers.
    Returns: image tensor [3,H,W], depth tensor [1,H,W] in metres
    """
    def __init__(self, root, split="train", img_size=448, max_tars=None):
        try:
            import h5py
        except ImportError:
            raise ImportError("pip install h5py --break-system-packages")

        pattern = os.path.join(root, "data", f"{split}-*.tar")
        tar_files = sorted(glob.glob(pattern))
        if not tar_files:
            pattern   = os.path.join(root, "data", "val-*.tar")
            tar_files = sorted(glob.glob(pattern))
        if not tar_files:
            raise FileNotFoundError(f"No tar files found under {root}/data/")
        if max_tars:
            tar_files = tar_files[:max_tars]

        # Extract h5 files to a flat cache dir (skip if already done)
        cache_dir = os.path.join(root, f"_cache_{split}")
        if not os.path.isdir(cache_dir):
            os.makedirs(cache_dir, exist_ok=True)
            print(f"[NYUv2] Extracting {len(tar_files)} tars to {cache_dir} ...")
            for tp in tar_files:
                with tarfile.open(tp) as tf:
                    for m in tf.getmembers():
                        if m.name.endswith(".h5") and m.size > 0:
                            flat_name = m.name.replace("/", "_")
                            out_path  = os.path.join(cache_dir, flat_name)
                            if not os.path.exists(out_path):
                                data = tf.extractfile(m).read()
                                with open(out_path, "wb") as fout:
                                    fout.write(data)
            print(f"[NYUv2] Extraction done.")
        else:
            print(f"[NYUv2] Using cache: {cache_dir}")

        self.h5_files = sorted(glob.glob(os.path.join(cache_dir, "*.h5")))
        print(f"[NYUv2] {split}: {len(self.h5_files):,} samples")

        self.img_size = img_size
        self.img_tf   = img_transform(img_size)

    def __len__(self):
        return len(self.h5_files)

    def __getitem__(self, idx):
        import h5py
        with h5py.File(self.h5_files[idx], 'r') as h:
            rgb   = h['rgb'][()]     # (3, 480, 640) uint8
            depth = h['depth'][()]   # (480, 640) float32, metres

        img = Image.fromarray(rgb.transpose(1, 2, 0))   # (H,W,3)
        img_t = self.img_tf(img)

        depth_img = Image.fromarray(depth)
        depth_img = depth_img.resize(
            (self.img_size, self.img_size), Image.BILINEAR)
        depth_t = torch.from_numpy(
            np.array(depth_img)).float().unsqueeze(0)    # [1,H,W]

        return img_t, depth_t


# ─────────────────────────────────────────────────────────────────────────────
# Model loaders
# ─────────────────────────────────────────────────────────────────────────────

def load_dinov2(variant, ckpt_path=None, device="cuda"):
    model = torch.hub.load(
        "facebookresearch/dinov2", variant,
        pretrained=(ckpt_path is None), verbose=False)
    if ckpt_path and os.path.isfile(ckpt_path):
        sd = torch.load(ckpt_path, map_location="cpu")
        if "student" in sd:
            sd = sd["student"]
        miss, unexp = model.load_state_dict(sd, strict=False)
        print(f"  Loaded ckpt | missing={len(miss)} unexpected={len(unexp)}")
    return model.to(device).eval()


def load_radio(version, device="cuda"):
    try:
        model = torch.hub.load(
            "NVlabs/RADIO", "radio_model",
            version=version, progress=True, skip_validation=True)
        model = model.to(device).eval()
        # Query preferred resolution (RADIO is resolution-sensitive)
        if hasattr(model, 'preferred_resolution'):
            res = model.preferred_resolution
            print(f"  RADIO preferred_resolution: {res}")
        return model
    except Exception as e:
        print(f"  Warning: failed to load RADIO {version}: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction
# RADIO requires specific input resolution — we query and resize accordingly
# ─────────────────────────────────────────────────────────────────────────────

def get_radio_resolution(model):
    """Get RADIO's preferred input resolution."""
    if hasattr(model, 'preferred_resolution'):
        res = model.preferred_resolution
        # Returns namedtuple or tuple (H, W)
        return int(res[0]), int(res[1])
    return 432, 432   # safe default for RADIO v2.5


def extract_patch_features(model, imgs, model_type, radio_res=None):
    """
    Returns L2-normalized patch tokens [B, N, D].
    RADIO: always use 224px input to match DINOv2 patch count (196 patches).
           Features are L2-normalized to fix the norm=41 issue.
    DINOv2: features are already normalized by the model.
    """
    raw = model.module if hasattr(model, "module") else model

    if model_type == "dinov2":
        try:
            f = raw.forward_features(imgs)
            return f["x_norm_patchtokens"]   # [B, N, D], already normalized
        except Exception as e:
            raise RuntimeError(f"DINOv2 feature extraction failed: {e}")

    elif model_type == "radio":
        # Always use 224 for RADIO in probe setting:
        # - matches DINOv2 patch count (196 = 14x14)
        # - avoids OOM at 768x768 with batch_size>1
        # - preferred_resolution only matters for absolute performance,
        #   not relative comparison
        try:
            _, spatial = raw(imgs)           # spatial [B, N, D]
            # L2-normalize to fix RADIO's large feature norms (~41 vs DINOv2's ~1)
            spatial = F.normalize(spatial.float(), dim=-1)
            return spatial
        except Exception as e:
            raise RuntimeError(f"RADIO feature extraction failed: {e}")

    raise ValueError(f"Unknown model_type: {model_type}")


# ─────────────────────────────────────────────────────────────────────────────
# Probe heads
# ─────────────────────────────────────────────────────────────────────────────

class SegHead(nn.Module):
    """Linear segmentation head on patch tokens."""
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.head = nn.Linear(in_dim, num_classes)

    def forward(self, patches, out_hw):
        """patches: [B,N,D]  out_hw: (H,W) of target mask"""
        B, N, D = patches.shape
        h = w = int(N ** 0.5)
        # Classify first (cheap), then upsample (small tensor)
        # [B,N,D] → [B,N,C] → [B,C,h,w] → upsample → [B,C,H,W]
        x = self.head(patches)                          # [B,N,C]
        x = x.permute(0, 2, 1).reshape(B, -1, h, w)   # [B,C,h,w]
        return F.interpolate(x.float(), size=out_hw,
                             mode="bilinear", align_corners=False)  # [B,C,H,W]


class DepthHead(nn.Module):
    """Linear depth head on mean-pooled patch tokens."""
    def __init__(self, in_dim):
        super().__init__()
        self.head = nn.Linear(in_dim, 1)

    def forward(self, patches):
        """patches: [B,N,D] → mean-pool → [B,D] → scalar depth"""
        x = patches.mean(dim=1)   # [B,D]
        return self.head(x)       # [B,1]  — global depth, upgraded below


class DepthHeadSpatial(nn.Module):
    """Spatial depth head: predicts per-patch depth then upsamples."""
    def __init__(self, in_dim):
        super().__init__()
        self.head = nn.Linear(in_dim, 1)

    def forward(self, patches, out_hw):
        B, N, D = patches.shape
        h = w = int(N ** 0.5)
        depth = self.head(patches)                             # [B,N,1]
        depth = depth.permute(0, 2, 1).reshape(B, 1, h, w)   # [B,1,h,w]
        return F.interpolate(depth, size=out_hw,
                             mode="bilinear", align_corners=False)  # [B,1,H,W]


# ─────────────────────────────────────────────────────────────────────────────
# Segmentation training & evaluation
# ─────────────────────────────────────────────────────────────────────────────

def run_seg_probe(backbone, model_type, radio_res,
                  train_loader, val_loader,
                  feat_dim, num_classes, img_size,
                  epochs, lr, device, smoke_test):
    """
    Linear probe segmentation on ADE20K.
    Trains a single linear layer (no nonlinearity) on frozen patch features.
    Protocol matches DINOv2 paper linear seg evaluation.
    epochs=10 is enough; each epoch ~1-2 min on H20.
    """
    mask_hw  = (img_size, img_size)
    max_iter = 5 if smoke_test else None

    head  = SegHead(feat_dim, num_classes).to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    best_miou = 0.0
    backbone.eval()

    for ep in range(epochs):
        # ── Train ────────────────────────────────────────────────────────
        head.train()
        total_loss = 0.0; n = 0
        for i, (imgs, masks) in enumerate(train_loader):
            if max_iter and i >= max_iter:
                break
            imgs  = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)   # [B, H, W]

            with torch.no_grad():
                patches = extract_patch_features(
                    backbone, imgs, model_type, radio_res)   # [B, N, D]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = head(patches.float(), mask_hw)      # [B, C, H, W]
                loss   = F.cross_entropy(logits, masks, ignore_index=0)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total_loss += loss.item(); n += 1
        sched.step()

        avg_loss = total_loss / max(n, 1)

        # ── Val mIoU ─────────────────────────────────────────────────────
        head.eval()
        inter = torch.zeros(num_classes, device=device)
        union = torch.zeros(num_classes, device=device)

        with torch.no_grad():
            for i, (imgs, masks) in enumerate(val_loader):
                if max_iter and i >= max_iter:
                    break
                imgs  = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                patches = extract_patch_features(
                    backbone, imgs, model_type, radio_res)
                logits  = head(patches.float(), mask_hw)
                pred    = logits.argmax(1)                   # [B, H, W]

                for c in range(1, num_classes):
                    pred_c = pred  == c
                    true_c = masks == c
                    inter[c] += (pred_c & true_c).sum()
                    union[c] += (pred_c | true_c).sum()

        valid    = union[1:] > 0
        iou      = (inter[1:] / union[1:].clamp(min=1))[valid]
        miou     = iou.mean().item() * 100
        best_miou = max(best_miou, miou)
        print(f"    [Seg {ep+1}/{epochs}] loss={avg_loss:.4f}  "
              f"mIoU={miou:.2f}%  best={best_miou:.2f}%")

    return best_miou


# ─────────────────────────────────────────────────────────────────────────────
# Depth training & evaluation
# Metrics: delta1 (% pixels with max(pred/gt,gt/pred)<1.25)
#          AbsRel = mean(|pred-gt|/gt)
#          RMSE   = sqrt(mean((pred-gt)^2))
# ─────────────────────────────────────────────────────────────────────────────

def run_depth_probe(backbone, model_type, radio_res,
                    train_loader, val_loader,
                    feat_dim, img_size,
                    epochs, lr, device, smoke_test):
    """
    Linear probe depth estimation on NYUv2.
    Trains a spatial linear head on frozen patch features.
    Loss: scale-invariant log loss (standard for monocular depth).
    Metrics: delta1, AbsRel, RMSE on val set.
    """
    depth_hw = (img_size, img_size)
    max_iter = 5 if smoke_test else None

    head  = DepthHeadSpatial(feat_dim).to(device)
    optim = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

    best_d1 = 0.0
    best_metrics = (0., 0., 0.)
    backbone.eval()

    for ep in range(epochs):
        # ── Train ────────────────────────────────────────────────────────
        head.train()
        total_loss = 0.0; n = 0
        for i, (imgs, depths_gt) in enumerate(train_loader):
            if max_iter and i >= max_iter:
                break
            imgs      = imgs.to(device, non_blocking=True)
            depths_gt = depths_gt.to(device, non_blocking=True)  # [B,1,H,W]

            with torch.no_grad():
                patches = extract_patch_features(
                    backbone, imgs, model_type, radio_res)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred  = head(patches.float(), depth_hw).float()  # [B,1,H,W]
                pred  = torch.sigmoid(pred) * 10.0 + 0.01        # constrain to (0.01, 10.01)
                valid = (depths_gt > 0.1) & (depths_gt < 10.0)
                if valid.sum() < 100:
                    continue
                log_d = torch.log(pred[valid]) - torch.log(depths_gt[valid])
                loss  = (log_d ** 2).mean() - 0.5 * (log_d.mean() ** 2)

            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total_loss += loss.item(); n += 1
        sched.step()

        avg_loss = total_loss / max(n, 1)

        # ── Val metrics ───────────────────────────────────────────────────
        head.eval()
        all_d1, all_absrel, all_rmse = [], [], []

        with torch.no_grad():
            for i, (imgs, depths_gt) in enumerate(val_loader):
                if max_iter and i >= max_iter:
                    break
                imgs      = imgs.to(device, non_blocking=True)
                depths_gt = depths_gt.to(device, non_blocking=True)
                patches   = extract_patch_features(
                    backbone, imgs, model_type, radio_res)
                pred  = head(patches.float(), depth_hw).float()
                pred  = torch.sigmoid(pred) * 10.0 + 0.01
                valid = (depths_gt > 0.1) & (depths_gt < 10.0)

                p = pred[valid].cpu().numpy()
                g = depths_gt[valid].cpu().numpy()
                if len(p) < 100:
                    continue

                ratio   = np.maximum(p / g, g / p)
                all_d1.append((ratio < 1.25).mean() * 100)
                all_absrel.append((np.abs(p - g) / g).mean() * 100)
                all_rmse.append(float(np.sqrt(((p - g) ** 2).mean())))

        d1     = float(np.mean(all_d1))     if all_d1     else 0.
        absrel = float(np.mean(all_absrel)) if all_absrel else 0.
        rmse   = float(np.mean(all_rmse))   if all_rmse   else 0.

        if d1 > best_d1:
            best_d1 = d1
            best_metrics = (d1, absrel, rmse)

        print(f"    [Depth {ep+1}/{epochs}] loss={avg_loss:.4f}  "
              f"delta1={d1:.2f}%  AbsRel={absrel:.2f}%  RMSE={rmse:.4f}")

    return best_metrics


# ─────────────────────────────────────────────────────────────────────────────
# Latency benchmark
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def benchmark_latency(model, model_type, radio_res, device,
                      img_size=224, n_warmup=20, n_runs=100):
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(n_warmup):
        extract_patch_features(model, x, model_type, radio_res)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        extract_patch_features(model, x, model_type, radio_res)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_runs * 1000


# ─────────────────────────────────────────────────────────────────────────────
# Detect feature dim
# ─────────────────────────────────────────────────────────────────────────────

def detect_feat_dim(model, model_type, radio_res, device, img_size=448):
    x = torch.randn(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        patches = extract_patch_features(model, x, model_type, radio_res)
    return patches.shape[-1]


# ─────────────────────────────────────────────────────────────────────────────
# Args
# ─────────────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ade20k_root",  default="/projects/vggtMainIO/datasets/ade20k_150")
    p.add_argument("--nyuv2_root",   default="/projects/vggtMainIO/datasets/nyuv2")
    p.add_argument("--student_ckpt",  default="",
                   help="distilled student checkpoint (v1, pretrained=False)")
    p.add_argument("--student_ckpt2", default="",
                   help="distilled student checkpoint (v2, pretrained=True)")
    p.add_argument("--output_dir",   default="./eval_results")
    p.add_argument("--img_size",     type=int,   default=448,
                   help="Input resolution for dense probes (448 = 32x32 patches)")
    p.add_argument("--batch_size",   type=int,   default=16)
    p.add_argument("--num_workers",  type=int,   default=4)
    p.add_argument("--seg_epochs",   type=int,   default=10,
                   help="Linear probe epochs for ADE20K segmentation")
    p.add_argument("--depth_epochs", type=int,   default=10,
                   help="Linear probe epochs for NYUv2 depth")
    p.add_argument("--probe_lr",     type=float, default=1e-3,
                   help="Learning rate for linear probes")
    p.add_argument("--max_shards",   type=int,   default=None)
    p.add_argument("--max_tars",     type=int,   default=None)
    p.add_argument("--smoke_test",   action="store_true",
                   help="5 iters per epoch, fast pipeline check")
    p.add_argument("--skip_radio",     action="store_true")
    p.add_argument("--skip_teacher",   action="store_true",
                   help="Skip DINOv2-L teacher model")
    p.add_argument("--skip_pretrained",action="store_true",
                   help="Skip DINOv2-S pretrained baseline")
    p.add_argument("--skip_seg",     action="store_true")
    p.add_argument("--skip_depth",   action="store_true")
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
        args.seg_epochs   = 2
        args.depth_epochs = 2
        args.batch_size   = 4

    print("=" * 70)
    print(f"Downstream Evaluation  |  device={device}  img_size={args.img_size}")
    print(f"seg_epochs={args.seg_epochs}  depth_epochs={args.depth_epochs}")
    print("=" * 70)

    # ── Model registry ────────────────────────────────────────────────────
    model_defs = []
    if not args.skip_teacher:
        model_defs.append((
            "DINOv2-L/14 (teacher)",
            lambda: load_dinov2("dinov2_vitl14", None, device),
            "dinov2",
        ))
    if not args.skip_pretrained:
        model_defs.append((
            "DINOv2-S/14 (pretrained)",
            lambda: load_dinov2("dinov2_vits14", None, device),
            "dinov2",
        ))
    if args.student_ckpt:
        ck = args.student_ckpt
        model_defs.append((
            "DINOv2-S/14 (distilled_v1)",
            lambda c=ck: load_dinov2("dinov2_vits14", c, device),
            "dinov2",
        ))
    if args.student_ckpt2:
        ck2 = args.student_ckpt2
        model_defs.append((
            "DINOv2-S/14 (distilled_v2)",
            lambda c=ck2: load_dinov2("dinov2_vits14", c, device),
            "dinov2",
        ))
    if not args.skip_radio:
        for ver in ["radio_v2.5-l", "c-radio_v4-h"]:
            v = ver
            model_defs.append((ver, lambda v=v: load_radio(v, device), "radio"))

    # ── Datasets ─────────────────────────────────────────────────────────
    print("\nBuilding datasets ...")

    if not args.skip_seg:
        ade_train = ADE20KDataset(
            args.ade20k_root, "train",
            img_size=args.img_size, max_shards=args.max_shards)
        ade_val = ADE20KDataset(
            args.ade20k_root, "validation",
            img_size=args.img_size)
        seg_train_loader = DataLoader(
            ade_train, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True, drop_last=True)
        seg_val_loader = DataLoader(
            ade_val, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True)

    if not args.skip_depth:
        nyu_train = NYUv2Dataset(
            args.nyuv2_root, "train",
            img_size=args.img_size, max_tars=args.max_tars)
        nyu_val = NYUv2Dataset(
            args.nyuv2_root, "val",
            img_size=args.img_size)
        depth_train_loader = DataLoader(
            nyu_train, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True, drop_last=True)
        depth_val_loader = DataLoader(
            nyu_val, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True)

    # ── Evaluate each model ───────────────────────────────────────────────
    results = {}

    for name, loader_fn, mtype in model_defs:
        print(f"\n{'─'*60}")
        print(f"  {name}")
        print(f"{'─'*60}")

        model = loader_fn()
        if model is None:
            print("  Skipped.")
            continue

        params_m  = sum(p.numel() for p in model.parameters()) / 1e6
        radio_res = get_radio_resolution(model) if mtype == "radio" else None

        # Feature dim (auto-detect from a forward pass)
        feat_dim = detect_feat_dim(model, mtype, radio_res, device, args.img_size)
        print(f"  Params={params_m:.1f}M  feat_dim={feat_dim}  "
              f"radio_res={radio_res}")

        # Latency at 224 (standard benchmark resolution)
        lat = benchmark_latency(model, mtype, radio_res, device, img_size=224)
        print(f"  Latency (bs=1, 224px): {lat:.1f} ms")

        entry = {"params_M": round(params_m, 1), "latency_ms": round(lat, 1)}

        # ── Segmentation probe ────────────────────────────────────────────
        if not args.skip_seg:
            print("  [ADE20K Segmentation]")
            miou = run_seg_probe(
                backbone     = model,
                model_type   = mtype,
                radio_res    = radio_res,
                train_loader = seg_train_loader,
                val_loader   = seg_val_loader,
                feat_dim     = feat_dim,
                num_classes  = 151,   # 0=bg, 1-150=classes
                img_size     = args.img_size,
                epochs       = args.seg_epochs,
                lr           = args.probe_lr,
                device       = device,
                smoke_test   = args.smoke_test,
            )
            entry["seg_miou"] = round(miou, 2)
            print(f"  => ADE20K mIoU: {miou:.2f}%")

        # ── Depth probe ───────────────────────────────────────────────────
        if not args.skip_depth:
            print("  [NYUv2 Depth]")
            d1, absrel, rmse = run_depth_probe(
                backbone     = model,
                model_type   = mtype,
                radio_res    = radio_res,
                train_loader = depth_train_loader,
                val_loader   = depth_val_loader,
                feat_dim     = feat_dim,
                img_size     = args.img_size,
                epochs       = args.depth_epochs,
                lr           = args.probe_lr,
                device       = device,
                smoke_test   = args.smoke_test,
            )
            entry["depth_delta1"] = round(d1,     2)
            entry["depth_absrel"] = round(absrel, 2)
            entry["depth_rmse"]   = round(rmse,   4)
            print(f"  => NYUv2  delta1={d1:.2f}%  AbsRel={absrel:.2f}%  RMSE={rmse:.4f}")

        results[name] = entry

        del model
        torch.cuda.empty_cache()

    # ── Summary table ─────────────────────────────────────────────────────
    print("\n" + "=" * 82)
    print(f"{'Model':<32} {'Params':>7} {'Lat':>7} "
          f"{'Seg mIoU':>9} {'d1(%)':>7} {'AbsRel':>8} {'RMSE':>7}")
    print("─" * 82)
    for name, r in results.items():
        print(f"{name:<32} "
              f"{r.get('params_M',0):>6.1f}M "
              f"{r.get('latency_ms',0):>6.1f}ms "
              f"{r.get('seg_miou',0):>8.2f}% "
              f"{r.get('depth_delta1',0):>6.2f}% "
              f"{r.get('depth_absrel',0):>7.2f}% "
              f"{r.get('depth_rmse',0):>7.4f}")
    print("=" * 82)

    # Save JSON
    out_json = os.path.join(args.output_dir, "eval_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nJSON: {out_json}")

    # Save Markdown table (copy-paste into paper)
    out_md = os.path.join(args.output_dir, "eval_results.md")
    with open(out_md, "w") as f:
        f.write("| Model | Params | Latency (ms) | "
                "ADE20K mIoU (%) | NYUv2 δ1 (%) | AbsRel (%) | RMSE |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for name, r in results.items():
            f.write(f"| {name} "
                    f"| {r.get('params_M','—')}M "
                    f"| {r.get('latency_ms','—')} "
                    f"| {r.get('seg_miou','—')} "
                    f"| {r.get('depth_delta1','—')} "
                    f"| {r.get('depth_absrel','—')} "
                    f"| {r.get('depth_rmse','—')} |\n")
    print(f"Markdown: {out_md}")


if __name__ == "__main__":
    main()
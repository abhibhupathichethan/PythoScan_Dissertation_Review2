"""GPU fine-tuning script for PhytoScan ResNet50 (PyTorch CUDA -> Keras NPZ/BIN export).

Combines PlantVillage (38 controlled classes) with PlantDoc (real-world field images)
using multi-view domain augmentations (cover, aspect-preserving gray-128 contain, fill)
and conv4 + conv5 fine-tuning so the model distinguishes closely related field diseases
(such as Tomato Septoria leaf spot vs Early blight vs Bacterial spot).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFile, ImageOps
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from keras_resnet50_torch import KerasResNet50Torch
from verify_weights import load_catalog_class_ids

ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT_DIR = Path(__file__).resolve().parent.parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TTA_WEIGHTS = (0.15, 0.35, 0.25, 0.25)  # fill, cover, cover-flip, contain

PLANTDOC_TO_CANONICAL: dict[str, str] = {
    "apple scab leaf": "Apple___Apple_scab",
    "apple leaf": "Apple___healthy",
    "apple rust leaf": "Apple___Cedar_apple_rust",
    "bell pepper leaf": "Pepper,_bell___healthy",
    "bell pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "blueberry leaf": "Blueberry___healthy",
    "cherry leaf": "Cherry_(including_sour)___healthy",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust leaf": "Corn_(maize)___Common_rust_",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
    "peach leaf": "Peach___healthy",
    "potato leaf early blight": "Potato___Early_blight",
    "potato leaf late blight": "Potato___Late_blight",
    "raspberry leaf": "Raspberry___healthy",
    "soyabean leaf": "Soybean___healthy",
    "soybean leaf": "Soybean___healthy",
    "squash powdery mildew leaf": "Squash___Powdery_mildew",
    "strawberry leaf": "Strawberry___healthy",
    "tomato early blight leaf": "Tomato___Early_blight",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato leaf": "Tomato___healthy",
    "tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "tomato leaf late blight": "Tomato___Late_blight",
    "tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "tomato mold leaf": "Tomato___Leaf_Mold",
    "tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
}


def resolve_canonical_class(folder_name: str, valid_set: set[str]) -> str | None:
    if folder_name in valid_set:
        return folder_name
    norm = " ".join(folder_name.replace("_", " ").strip().lower().split())
    mapped = PLANTDOC_TO_CANONICAL.get(norm)
    if mapped and mapped in valid_set:
        return mapped
    return None


def scan_folder(root: Path, class_to_idx: dict[str, int], valid_set: set[str], domain: str) -> list[tuple[str, int, str]]:
    samples: list[tuple[str, int, str]] = []
    if not root.exists():
        return samples
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        cid = resolve_canonical_class(sub.name, valid_set)
        if cid is None:
            continue
        idx = class_to_idx[cid]
        for p in sorted(sub.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                samples.append((str(p), idx, domain))
    return samples


def _pil_to_caffe_tensor(img: Image.Image) -> torch.Tensor:
    arr = np.asarray(img, dtype=np.float32)
    bgr = arr[:, :, ::-1].copy()
    bgr[:, :, 0] -= 103.939
    bgr[:, :, 1] -= 116.779
    bgr[:, :, 2] -= 123.68
    return torch.from_numpy(np.transpose(bgr, (2, 0, 1)))


def _resize_cover_224(img: Image.Image) -> Image.Image:
    w, h = img.size
    if w == 0 or h == 0:
        return img.resize((224, 224), Image.Resampling.BILINEAR)
    scale = 224.0 / min(w, h)
    nw = max(224, int(round(w * scale)))
    nh = max(224, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    left = max(0, (nw - 224) // 2)
    top = max(0, (nh - 224) // 2)
    return resized.crop((left, top, left + 224, top + 224))


class LeafTensorDataset(Dataset):
    def __init__(self, items: list[tuple[str, int, str]], augment: bool, tta: bool = False) -> None:
        self.items = items
        self.augment = augment
        self.tta = tta
        self.crop_tf = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.45, 1.0), ratio=(0.75, 1.33)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.35),
            transforms.RandomRotation(degrees=40),
            transforms.RandomPerspective(distortion_scale=0.18, p=0.25),
            transforms.ColorJitter(brightness=0.28, contrast=0.28, saturation=0.25, hue=0.05),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.4))], p=0.15),
        ])
        self.post_tf = transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.25),
            transforms.ColorJitter(brightness=0.24, contrast=0.24, saturation=0.22, hue=0.04),
        ])
        self.random_erase = transforms.RandomErasing(p=0.15, scale=(0.02, 0.12), value=128)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label, domain = self.items[idx]
        with Image.open(path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")
            if self.tta and not self.augment:
                v0 = img.resize((224, 224), Image.Resampling.BILINEAR)
                v1 = _resize_cover_224(img)
                v2 = ImageOps.mirror(v1)
                v3 = ImageOps.pad(img, (224, 224), color=(128, 128, 128))
                views = torch.stack([_pil_to_caffe_tensor(v) for v in (v0, v1, v2, v3)], dim=0)
                return views, label, domain

            if self.augment:
                r = random.random()
                if r < 0.62:
                    img = self.crop_tf(img)
                elif r < 0.82:
                    img = ImageOps.pad(img, (224, 224), color=(128, 128, 128))
                    img = self.post_tf(img)
                else:
                    img = img.resize((224, 224), Image.Resampling.BILINEAR)
                    img = self.post_tf(img)
                tensor = _pil_to_caffe_tensor(img)
                # RandomErasing simulates natural occlusion by stems/neighboring leaves
                tensor = self.random_erase(tensor)
                return tensor, label, domain

            img = _resize_cover_224(img)
            return _pil_to_caffe_tensor(img), label, domain


def apply_cutmix_or_mixup(
    xb: torch.Tensor,
    yb: torch.Tensor,
    num_classes: int,
    label_smoothing: float = 0.05,
    cutmix_prob: float = 0.30,
    mixup_prob: float = 0.20,
    masked_indices: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Blend field/studio patches via CutMix or MixUp while zeroing masked untrained classes."""
    bsz, _, h, w = xb.shape
    active_classes = num_classes - (len(masked_indices) if masked_indices else 0)
    targets = torch.full(
        (bsz, num_classes),
        label_smoothing / max(1, active_classes - 1),
        device=xb.device,
        dtype=torch.float32,
    )
    if masked_indices:
        targets[:, masked_indices] = 0.0
    targets.scatter_(1, yb.unsqueeze(1), 1.0 - label_smoothing)

    r = random.random()
    if bsz < 2 or r >= (cutmix_prob + mixup_prob):
        return xb, targets

    perm = torch.randperm(bsz, device=xb.device)
    if r < cutmix_prob:
        lam = float(np.random.beta(1.0, 1.0))
        cut_ratio = np.sqrt(1.0 - lam)
        cut_w = int(w * cut_ratio)
        cut_h = int(h * cut_ratio)
        cx = random.randint(0, w)
        cy = random.randint(0, h)
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(w, cx + cut_w // 2)
        y2 = min(h, cy + cut_h // 2)
        xb_mix = xb.clone()
        xb_mix[:, :, y1:y2, x1:x2] = xb[perm, :, y1:y2, x1:x2]
        lam_adj = 1.0 - ((x2 - x1) * (y2 - y1) / float(w * h))
        targets = lam_adj * targets + (1.0 - lam_adj) * targets[perm]
        return xb_mix, targets

    lam = float(np.random.beta(0.4, 0.4))
    xb_mix = lam * xb + (1.0 - lam) * xb[perm]
    targets = lam * targets + (1.0 - lam) * targets[perm]
    return xb_mix, targets


def soft_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    return -(soft_targets * log_probs).sum(dim=1).mean()


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    def _nll(temp: float) -> float:
        scaled = val_logits / temp
        scaled -= np.max(scaled, axis=1, keepdims=True)
        log_probs = scaled - np.log(np.sum(np.exp(scaled), axis=1, keepdims=True))
        return float(-np.mean(log_probs[np.arange(len(val_labels)), val_labels]))

    res = minimize_scalar(_nll, bounds=(0.5, 3.5), method="bounded")
    return float(res.x)


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_edges[i]) & (confidences <= bin_edges[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(y_true)) * abs(
                float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask]))
            )
    return float(ece)


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU fine-tune PhytoScan ResNet50 (stages[0..3]+head).")
    parser.add_argument("--plantvillage", type=Path, required=True)
    parser.add_argument("--plantdoc-train", type=Path, required=True)
    parser.add_argument("--plantdoc-test", type=Path, required=True)
    parser.add_argument("--plantwild", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--samples-per-epoch", type=int, default=20000)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    all_class_ids = load_catalog_class_ids()
    class_ids = all_class_ids if (args.plantwild and args.plantwild.exists()) else all_class_ids[:38]
    num_classes = len(class_ids)
    class_to_idx = {cid: i for i, cid in enumerate(class_ids)}
    valid_set = set(class_ids)

    pv_items = scan_folder(args.plantvillage, class_to_idx, valid_set, "plantvillage")
    pd_train_all = scan_folder(args.plantdoc_train, class_to_idx, valid_set, "plantdoc")
    pd_test = scan_folder(args.plantdoc_test, class_to_idx, valid_set, "plantdoc")
    pw_items = (
        scan_folder(args.plantwild, class_to_idx, valid_set, "plantwild")
        if (args.plantwild and args.plantwild.exists())
        else []
    )

    print(
        f"Scanned PlantVillage: {len(pv_items)} | PlantDoc train: {len(pd_train_all)} | PlantDoc test: {len(pd_test)} | PlantWild: {len(pw_items)}",
        flush=True,
    )

    pv_labels = [y for _, y, _ in pv_items]
    pv_train, pv_temp = train_test_split(pv_items, test_size=0.20, stratify=pv_labels, random_state=42)
    pv_val, pv_test = train_test_split(pv_temp, test_size=0.50, stratify=[y for _, y, _ in pv_temp], random_state=42)

    # Stratified PlantDoc validation split; keep ultra-rare classes (<5 samples) in train
    pd_all_counts = np.bincount([y for _, y, _ in pd_train_all], minlength=num_classes)
    pd_splittable = [item for item in pd_train_all if pd_all_counts[item[1]] >= 5]
    pd_rare = [item for item in pd_train_all if pd_all_counts[item[1]] < 5]
    pd_tr_split, pd_val = train_test_split(
        pd_splittable,
        test_size=0.12,
        stratify=[y for _, y, _ in pd_splittable],
        random_state=42,
    )
    pd_train = pd_tr_split + pd_rare

    pw_train, pw_val, pw_test = [], [], []
    if pw_items:
        pw_labels = [y for _, y, _ in pw_items]
        pw_train, pw_temp = train_test_split(pw_items, test_size=0.18, stratify=pw_labels, random_state=42)
        pw_val, pw_test = train_test_split(
            pw_temp,
            test_size=0.45,
            stratify=[y for _, y, _ in pw_temp],
            random_state=42,
        )

    train_items = pv_train + pd_train + pw_train
    train_counts_total = np.bincount([y for _, y, _ in train_items], minlength=num_classes)
    masked_indices = [i for i in range(num_classes) if train_counts_total[i] == 0]
    trained_indices = [i for i in range(num_classes) if train_counts_total[i] > 0]
    print(f"Active trained classes: {len(trained_indices)}/{num_classes} | Masked untrained: {masked_indices}", flush=True)

    # Balanced PlantVillage val subset (500) + stratified PlantDoc val + PlantWild val for TTA validation
    pv_val_sub, _ = train_test_split(
        pv_val,
        train_size=min(500, len(pv_val) // 2),
        stratify=[y for _, y, _ in pv_val],
        random_state=42,
    )
    val_items = pv_val_sub + pd_val + pw_val

    # Domain-balanced + class-balanced sample weights
    pd_counts = np.bincount([y for _, y, _ in pd_train], minlength=num_classes).astype(np.float64)
    pv_counts = np.bincount([y for _, y, _ in pv_train], minlength=num_classes).astype(np.float64)
    pw_counts = np.bincount([y for _, y, _ in pw_train], minlength=num_classes).astype(np.float64)
    sample_weights = []
    pv_len = max(1, len(pv_train))
    pd_len = max(1, len(pd_train))
    pw_len = max(1, len(pw_train))
    dom_weights = (0.36, 0.36, 0.28) if pw_train else (0.0, 0.62, 0.38)
    for _, y, dom in train_items:
        if dom == "plantwild":
            eff_count = max(16.0, pw_counts[y])
            cls_w = (1.0 / eff_count) ** 0.68
            sample_weights.append((dom_weights[0] / pw_len) * cls_w)
        elif dom == "plantdoc":
            eff_count = max(18.0, pd_counts[y])
            cls_w = (1.0 / eff_count) ** 0.72
            sample_weights.append((dom_weights[1] / pd_len) * cls_w)
        else:
            cls_w = (1.0 / max(1.0, pv_counts[y])) ** 0.45
            sample_weights.append((dom_weights[2] / pv_len) * cls_w)

    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=args.samples_per_epoch,
        replacement=True,
    )

    train_loader = DataLoader(
        LeafTensorDataset(train_items, augment=True),
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=False,
    )
    val_loader = DataLoader(
        LeafTensorDataset(val_items, augment=False, tta=True),
        batch_size=16,
        shuffle=False,
        num_workers=2,
        pin_memory=False,
    )
    pv_test_loader = DataLoader(
        LeafTensorDataset(pv_test, augment=False, tta=False),
        batch_size=48,
        shuffle=False,
        num_workers=2,
        pin_memory=False,
    )
    pd_test_loader = DataLoader(
        LeafTensorDataset(pd_test, augment=False, tta=True),
        batch_size=16,
        shuffle=False,
        num_workers=2,
        pin_memory=False,
    )
    pw_test_loader = (
        DataLoader(
            LeafTensorDataset(pw_test, augment=False, tta=True),
            batch_size=16,
            shuffle=False,
            num_workers=2,
            pin_memory=False,
        )
        if pw_test
        else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:", device)

    ft_npz = ROOT_DIR / "models" / "resnet_weights_finetuned.npz"
    base_npz = ROOT_DIR / "models" / "resnet_weights.npz"
    init_npz = ft_npz if (ft_npz.exists() and ft_npz.stat().st_size > 50_000_000) else base_npz
    print("Initializing weights from:", init_npz, flush=True)
    model = KerasResNet50Torch(init_npz, head_bin_path=None, num_classes=num_classes).to(device)

    # Unfreeze stages[0..3] + classifier head; keep stem frozen for stable edge filters
    for param in model.parameters():
        param.requires_grad = False
    for stage in model.stages:
        for param in stage.parameters():
            param.requires_grad = True
    for param in model.head_dense.parameters():
        param.requires_grad = True
    for param in model.pred_logits.parameters():
        param.requires_grad = True

    def set_bn_modes() -> None:
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        for s_idx in (1, 2, 3):
            for m in model.stages[s_idx].modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.momentum = 0.02
                    m.train()
                    for p in m.parameters():
                        p.requires_grad = True

    set_bn_modes()

    base_lrs = [6.0e-6, 2.0e-5, 5.0e-5, 9.0e-5, 2.5e-4, 3.5e-4]
    optimizer = torch.optim.AdamW(
        [
            {"params": model.stages[0].parameters(), "lr": base_lrs[0], "weight_decay": 1e-4},
            {"params": model.stages[1].parameters(), "lr": base_lrs[1], "weight_decay": 1e-4},
            {"params": model.stages[2].parameters(), "lr": base_lrs[2], "weight_decay": 1e-4},
            {"params": model.stages[3].parameters(), "lr": base_lrs[3], "weight_decay": 1e-4},
            {"params": model.head_dense.parameters(), "lr": base_lrs[4], "weight_decay": 2e-4},
            {"params": model.pred_logits.parameters(), "lr": base_lrs[5], "weight_decay": 2e-4},
        ]
    )
    warmup_epochs = 2

    def lr_lambda(ep_zero_based: int) -> float:
        if ep_zero_based < warmup_epochs:
            return float(ep_zero_based + 1) / float(warmup_epochs)
        progress = float(ep_zero_based - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
        return max(0.02, 0.5 * (1.0 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    ema_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ema_decay = 0.88

    def update_ema() -> None:
        with torch.no_grad():
            msd = model.state_dict()
            for k, v in msd.items():
                v_cpu = v.detach().cpu()
                if v_cpu.is_floating_point():
                    ema_state[k].mul_(ema_decay).add_(v_cpu, alpha=1.0 - ema_decay)
                else:
                    ema_state[k].copy_(v_cpu)

    def apply_class_mask(logits: torch.Tensor) -> torch.Tensor:
        if not masked_indices:
            return logits
        masked = logits.clone()
        masked[:, masked_indices] = -1e4 if masked.dtype == torch.float16 else -1e9
        return masked

    best_score = -1.0
    best_state = None
    tta_w = torch.tensor(TTA_WEIGHTS, device=device, dtype=torch.float32).view(1, 4, 1)

    def evaluate_loader(eval_model: nn.Module, loader: DataLoader, is_tta: bool) -> tuple[np.ndarray, np.ndarray]:
        eval_model.eval()
        all_logits, all_y = [], []
        with torch.no_grad():
            for xb, yb, _ in loader:
                xb = xb.to(device)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    if is_tta:
                        bsz, n_views, c, h, w = xb.shape
                        lg = eval_model(xb.view(bsz * n_views, c, h, w)).view(bsz, n_views, -1)
                        lg = (lg.float() * tta_w).sum(dim=1)
                    else:
                        lg = eval_model(xb).float()
                if masked_indices:
                    lg[:, masked_indices] = -1e9
                all_logits.append(lg.cpu().numpy())
                all_y.append(yb.numpy())
        return np.concatenate(all_logits, axis=0), np.concatenate(all_y, axis=0)

    for epoch in range(1, args.epochs + 1):
        model.train()
        set_bn_modes()

        # Phase 1 (Epochs 1..5): CutMix/MixUp for field generalization; Phase 2 (6..end): clean fine-grained sharpening
        if epoch <= 5:
            cm_prob, mu_prob, ls_eps = 0.20, 0.15, 0.05
        else:
            cm_prob, mu_prob, ls_eps = 0.0, 0.0, 0.02

        running_loss = 0.0
        n_batches = 0
        for xb, yb, _ in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            xb_aug, soft_targets = apply_cutmix_or_mixup(
                xb,
                yb,
                num_classes=num_classes,
                label_smoothing=ls_eps,
                cutmix_prob=cm_prob,
                mixup_prob=mu_prob,
                masked_indices=masked_indices,
            )
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = apply_class_mask(model(xb_aug))
                loss = soft_cross_entropy(logits, soft_targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=3.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            n_batches += 1
            if n_batches % 40 == 0:
                update_ema()

        update_ema()
        scheduler.step()

        train_snapshot = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({k: v.to(device) for k, v in ema_state.items()})
        if device.type == "cuda":
            torch.cuda.empty_cache()

        val_lg, val_y = evaluate_loader(model, val_loader, is_tta=True)
        val_domains = np.array([d for _, _, d in val_items])
        pv_val_acc = accuracy_score(val_y[val_domains == "plantvillage"], np.argmax(val_lg[val_domains == "plantvillage"], 1))
        pd_val_acc = accuracy_score(val_y[val_domains == "plantdoc"], np.argmax(val_lg[val_domains == "plantdoc"], 1))
        if np.any(val_domains == "plantwild"):
            pw_val_acc = accuracy_score(val_y[val_domains == "plantwild"], np.argmax(val_lg[val_domains == "plantwild"], 1))
            combined = 0.20 * pv_val_acc + 0.45 * pd_val_acc + 0.35 * pw_val_acc
            pw_str = f" | val_PlantWild={pw_val_acc:.4f}"
        else:
            combined = 0.25 * pv_val_acc + 0.75 * pd_val_acc
            pw_str = ""
        print(
            f"Epoch {epoch}/{args.epochs} | loss={running_loss/max(1,n_batches):.4f} | val_PV={pv_val_acc:.4f} | val_PlantDoc={pd_val_acc:.4f}{pw_str}",
            flush=True,
        )
        if combined > best_score:
            best_score = combined
            best_state = {k: v.clone() for k, v in ema_state.items()}

        model.load_state_dict({k: v.to(device) for k, v in train_snapshot.items()})
        del train_snapshot
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Fit temperature scaling on a domain-balanced validation subset using TTA logits
    val_lg, val_y = evaluate_loader(model, val_loader, is_tta=True)
    val_domains = np.array([d for _, _, d in val_items])
    pd_idx = np.where(val_domains == "plantdoc")[0]
    pw_idx = np.where(val_domains == "plantwild")[0]
    pv_idx = np.where(val_domains == "plantvillage")[0][: max(len(pd_idx), len(pw_idx))]
    bal_idx = np.concatenate([pd_idx, pw_idx, pv_idx])
    temperature = fit_temperature(val_lg[bal_idx], val_y[bal_idx])
    calib_payload = {
        "temperature": round(temperature, 4),
        "trainedClasses": len(trained_indices),
        "maskedClassIndices": masked_indices,
    }
    (ROOT_DIR / "models" / "calibration.json").write_text(
        json.dumps(calib_payload, indent=2), encoding="utf-8"
    )
    print(f"Fitted domain-balanced validation calibration temperature T={temperature:.4f}", flush=True)

    pv_lg, pv_y = evaluate_loader(model, pv_test_loader, is_tta=False)
    pd_lg, pd_y = evaluate_loader(model, pd_test_loader, is_tta=True)
    pw_lg, pw_y = evaluate_loader(model, pw_test_loader, is_tta=True) if pw_test_loader is not None else (None, None)

    def summarize(logits: np.ndarray, y: np.ndarray) -> dict:
        probs_raw = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
        probs_cal = torch.softmax(torch.from_numpy(logits / temperature), dim=1).numpy()
        preds = np.argmax(probs_cal, axis=1)
        p_m, r_m, f1_m, _ = precision_recall_fscore_support(y, preds, average="macro", zero_division=0)
        return {
            "samples": int(len(y)),
            "accuracy": float(accuracy_score(y, preds)),
            "top3_accuracy": float(top_k_accuracy_score(y, probs_cal, k=3, labels=list(range(num_classes)))),
            "macro_precision": float(p_m),
            "macro_recall": float(r_m),
            "macro_f1": float(f1_m),
            "raw_ece": compute_ece(probs_raw, y),
            "calibrated_ece": compute_ece(probs_cal, y),
        }

    pv_metrics = summarize(pv_lg, pv_y)
    pd_metrics = summarize(pd_lg, pd_y)
    print("Final PlantVillage Test:", pv_metrics, flush=True)
    print("Final PlantDoc Field Test:", pd_metrics, flush=True)
    pw_metrics = None
    if pw_lg is not None and pw_y is not None:
        pw_metrics = summarize(pw_lg, pw_y)
        print("Final PlantWild v2 Field Test:", pw_metrics, flush=True)

    pd_probs = torch.softmax(torch.from_numpy(pd_lg / temperature), dim=1).numpy()
    pd_preds = np.argmax(pd_probs, axis=1)
    metrics_out = {
        "trained_classes": len(trained_indices),
        "catalog_classes": num_classes,
        "masked_class_indices": masked_indices,
        "calibration_temperature": temperature,
        "plantvillage_test": pv_metrics,
        "plantdoc_field_test": pd_metrics,
        "plantwild_field_test": pw_metrics,
        "plantdoc_confusion_matrix": confusion_matrix(pd_y, pd_preds, labels=list(range(num_classes))).tolist(),
        "plantdoc_per_class": classification_report(
            pd_y, pd_preds, labels=list(range(num_classes)), target_names=class_ids, output_dict=True, zero_division=0
        ),
    }
    (ROOT_DIR / "models" / "evaluation_metrics.json").write_text(
        json.dumps(metrics_out, indent=2), encoding="utf-8"
    )

    out_head = ROOT_DIR / "models" / "resnet_head_finetuned.bin"
    out_npz = ROOT_DIR / "models" / "resnet_weights_finetuned.npz"
    model.export_artifacts(out_head, out_npz)
    print(f"Exported {out_head} ({out_head.stat().st_size} bytes) and {out_npz} ({out_npz.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()

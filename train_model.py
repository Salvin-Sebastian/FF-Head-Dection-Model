"""
Training Script for Free Fire Head Detection Model
Trains the CNN head detector on Free Fire gameplay screenshots
Author: Salvin Sebastian (https://github.com/Salvin-Sebastian)

Usage:
    python train_model.py --data_dir ./training_data --epochs 50 --batch_size 32

Training data format:
    training_data/
        heads/          # Images with heads (positive samples)
        non_heads/      # Images without heads (negative samples)
        annotations.json  # JSON with bounding box annotations
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import json
import os
import argparse
import logging
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger("AimAssist.Training")


class FreeFireHeadDataset(Dataset):
    """
    Dataset for Free Fire head detection training.

    Each sample produces:
    - Grayscale 64x64 image patch matching the sliding-window detector input
    - Patch-relative bounding box [x, y, w, h] normalized in [0, 1]
    - Label: 1.0 (head) or 0.0 (background / non-head)
    """

    def __init__(self, data_dir, transform=None, augment=False,
                 negatives_per_frame=3, positives_per_box=3, samples=None,
                 brutal=False):
        self.data_dir = data_dir
        self.transform = transform
        self.augment = augment
        self.brutal = brutal
        self.negatives_per_frame = negatives_per_frame
        self.positives_per_box = positives_per_box
        self._img_cache = {}
        self._max_cached_images = 150
        self.samples = list(samples) if samples is not None else []
        if samples is None:
            self._load_annotations()

    def _load_annotations(self):
        """Load annotations from JSON or directory structure and build patch samples."""
        annotations_path = os.path.join(self.data_dir, "annotations.json")
        raw_samples = []

        if os.path.exists(annotations_path):
            with open(annotations_path, "r") as f:
                annotations = json.load(f)

            for ann in annotations:
                rel_path = ann["image_path"]
                img_path = rel_path if os.path.isabs(rel_path) else os.path.join(self.data_dir, rel_path)
                if not os.path.exists(img_path) and os.path.exists(rel_path):
                    img_path = rel_path
                if os.path.exists(img_path):
                    raw_samples.append({
                        "image_path": img_path,
                        "bbox": ann["bbox"],
                        "label": int(ann.get("label", 1)),
                    })
        else:
            heads_dir = os.path.join(self.data_dir, "heads")
            non_heads_dir = os.path.join(self.data_dir, "non_heads")

            if os.path.exists(heads_dir):
                for fname in os.listdir(heads_dir):
                    if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                        raw_samples.append({
                            "image_path": os.path.join(heads_dir, fname),
                            "bbox": [0.25, 0.25, 0.5, 0.5],
                            "label": 1,
                        })

            if os.path.exists(non_heads_dir):
                for fname in os.listdir(non_heads_dir):
                    if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                        raw_samples.append({
                            "image_path": os.path.join(non_heads_dir, fname),
                            "bbox": [0.0, 0.0, 0.0, 0.0],
                            "label": 0,
                        })

        has_negatives = any(s["label"] == 0 for s in raw_samples)
        for sample in raw_samples:
            img = cv2.imread(sample["image_path"])
            if img is None:
                continue
            h, w = img.shape[:2]
            is_full_frame = (w > 128 or h > 128)

            if is_full_frame and sample["label"] == 1:
                # Generate jittered sliding-window-style positive crops around the head
                for _ in range(self.positives_per_box):
                    self.samples.append({
                        "image_path": sample["image_path"],
                        "bbox": sample["bbox"],
                        "label": 1,
                        "mode": "jittered_head_crop",
                    })
                # Mine background negatives from the same full frame so class balance exists
                for _ in range(self.negatives_per_frame if not has_negatives else 1):
                    self.samples.append({
                        "image_path": sample["image_path"],
                        "bbox": sample["bbox"],
                        "label": 0,
                        "mode": "background_crop",
                    })
            elif is_full_frame and sample["label"] == 0 and len(sample["bbox"]) == 4 and sample["bbox"][2] > 0 and sample["bbox"][3] > 0:
                # Explicit hard negative on a full frame (e.g., player's own head or HUD/prop false positive)
                self.samples.append({
                    "image_path": sample["image_path"],
                    "bbox": sample["bbox"],
                    "label": 0,
                    "mode": "hard_negative_crop",
                })
            else:
                self.samples.append({
                    "image_path": sample["image_path"],
                    "bbox": sample["bbox"],
                    "label": sample["label"],
                    "mode": "direct_patch",
                })

        logger.info(f"Loaded {len(self.samples)} training samples")

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _clamp_bbox(bbox, w, h):
        x, y, bw, bh = bbox
        x1 = max(0.0, min(float(w), float(x) * w))
        y1 = max(0.0, min(float(h), float(y) * h))
        x2 = max(0.0, min(float(w), (float(x) + float(bw)) * w))
        y2 = max(0.0, min(float(h), (float(y) + float(bh)) * h))
        return x1, y1, x2, y2

    def _sample_jittered_head_patch(self, img, bbox, rng=None):
        """Crop a square patch containing the head at varied position/scale, returning patch & patch-relative bbox."""
        r = rng if rng is not None else np.random
        h, w = img.shape[:2]
        x1, y1, x2, y2 = self._clamp_bbox(bbox, w, h)
        if x2 <= x1 or y2 <= y1:
            return cv2.resize(img, (64, 64)), [0.25, 0.25, 0.5, 0.5]

        bw = x2 - x1
        bh = y2 - y1
        head_size = max(bw, bh, 16.0)
        # Match sliding-window scale: head typically spans 25%-85% of the 64x64 patch
        crop_size = int(min(min(w, h), max(64.0, head_size * float(r.uniform(1.2, 2.8)))))

        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        max_shift = max(0.0, (crop_size - head_size) * 0.4)
        crop_cx = cx + float(r.uniform(-max_shift, max_shift))
        crop_cy = cy + float(r.uniform(-max_shift, max_shift))

        px1 = int(max(0, min(w - crop_size, crop_cx - crop_size * 0.5)))
        py1 = int(max(0, min(h - crop_size, crop_cy - crop_size * 0.5)))
        px2 = min(w, px1 + crop_size)
        py2 = min(h, py1 + crop_size)

        patch = img[py1:py2, px1:px2]
        if patch.size == 0:
            return cv2.resize(img, (64, 64)), [0.25, 0.25, 0.5, 0.5]

        pw = max(1, px2 - px1)
        ph = max(1, py2 - py1)
        rel_x1 = max(0.0, min(1.0, (x1 - px1) / pw))
        rel_y1 = max(0.0, min(1.0, (y1 - py1) / ph))
        rel_x2 = max(rel_x1, min(1.0, (x2 - px1) / pw))
        rel_y2 = max(rel_y1, min(1.0, (y2 - py1) / ph))

        patch = cv2.resize(patch, (64, 64))
        return patch, [rel_x1, rel_y1, rel_x2 - rel_x1, rel_y2 - rel_y1]

    def _sample_background_patch(self, img, avoid_bbox, rng=None, avoid_bboxes=None):
        """Sample a 64x64 (or scaled) negative patch that does not overlap any head box in the frame."""
        r = rng if rng is not None else np.random
        h, w = img.shape[:2]
        raw_boxes = avoid_bboxes if avoid_bboxes else [avoid_bbox]
        clamped_boxes = [self._clamp_bbox(b, w, h) for b in raw_boxes if b and len(b) == 4 and b[2] > 0 and b[3] > 0]
        crop_size = min(w, h, int(r.choice([64, 96, 128])))

        for _ in range(25):
            px1 = int(r.integers(0, max(1, w - crop_size + 1))) if rng is not None else int(np.random.randint(0, max(1, w - crop_size + 1)))
            py1 = int(r.integers(0, max(1, h - crop_size + 1))) if rng is not None else int(np.random.randint(0, max(1, h - crop_size + 1)))
            px2 = px1 + crop_size
            py2 = py1 + crop_size
            # Require zero intersection with any annotated head in the frame
            if all(px2 <= ax1 or px1 >= ax2 or py2 <= ay1 or py1 >= ay2 for ax1, ay1, ax2, ay2 in clamped_boxes):
                patch = img[py1:py2, px1:px2]
                if patch.size > 0:
                    return cv2.resize(patch, (64, 64))

        patch = img[0:min(h, 64), 0:min(w, 64)]
        if patch.size == 0:
            patch = img
        return cv2.resize(patch, (64, 64))

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = sample["image_path"]
        img = self._img_cache.get(img_path)
        if img is None:
            bgr = cv2.imread(img_path)
            if bgr is None:
                raise FileNotFoundError(f"Could not read image: {img_path}")
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if len(self._img_cache) < self._max_cached_images:
                self._img_cache[img_path] = img

        mode = sample.get("mode", "direct_patch")
        label_val = float(sample["label"])
        crop_rng = None if self.augment else np.random.default_rng(1337 + idx)

        if mode == "jittered_head_crop":
            patch, rel_bbox = self._sample_jittered_head_patch(img, sample["bbox"], rng=crop_rng)
        elif mode == "hard_negative_crop":
            patch, _ = self._sample_jittered_head_patch(img, sample["bbox"], rng=crop_rng)
            rel_bbox = [0.0, 0.0, 0.0, 0.0]
        elif mode == "background_crop":
            patch = self._sample_background_patch(
                img,
                sample["bbox"],
                rng=crop_rng,
                avoid_bboxes=sample.get("avoid_bboxes"),
            )
            rel_bbox = [0.0, 0.0, 0.0, 0.0]
        else:
            h, w = img.shape[:2]
            if w <= 128 and h <= 128:
                patch = cv2.resize(img, (64, 64))
                rel_bbox = list(sample["bbox"]) if label_val > 0.5 else [0.0, 0.0, 0.0, 0.0]
            else:
                patch, rel_bbox = self._sample_jittered_head_patch(img, sample["bbox"], rng=crop_rng)

        patch = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)

        if self.augment:
            if np.random.rand() < 0.5:
                patch = np.fliplr(patch).copy()
                if label_val > 0.5:
                    rel_bbox[0] = max(0.0, min(1.0 - rel_bbox[2], 1.0 - rel_bbox[0] - rel_bbox[2]))
            if self.brutal:
                if np.random.rand() < 0.25:
                    k = int(np.random.choice([3, 5]))
                    patch = cv2.GaussianBlur(patch, (k, k), 0)
                alpha = np.random.uniform(0.78, 1.22)
                beta = np.random.uniform(-18.0, 18.0)
                patch_f = patch.astype(np.float32) * alpha + beta
                if np.random.rand() < 0.25:
                    noise = np.random.normal(0.0, 5.5, patch_f.shape).astype(np.float32)
                    patch_f = patch_f + noise
                patch = np.clip(patch_f, 0.0, 255.0)
            else:
                alpha = np.random.uniform(0.85, 1.15)
                beta = np.random.uniform(-12.0, 12.0)
                patch = np.clip(patch.astype(np.float32) * alpha + beta, 0.0, 255.0)
        else:
            patch = patch.astype(np.float32)

        patch = patch / 255.0

        if self.transform:
            patch = self.transform(patch)

        patch_tensor = torch.from_numpy(patch).unsqueeze(0)  # [1, 64, 64]
        bbox = torch.tensor(rel_bbox, dtype=torch.float32)
        label = torch.tensor(label_val, dtype=torch.float32)

        return patch_tensor, bbox, label


class HeadDetectionTrainer:
    """Trains the Free Fire head detection CNN model"""

    def __init__(self, model, device="cpu", learning_rate=0.001, label_smoothing=0.02,
                 weight_decay=1e-3, pos_weight=None):
        self.model = model
        self.device = torch.device(device)
        self.model.to(self.device)
        self.base_lr = float(learning_rate)
        self.label_smoothing = float(label_smoothing)
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=float(weight_decay))
        self.bbox_criterion = nn.SmoothL1Loss(reduction="none")
        if pos_weight is not None:
            pw_tensor = torch.tensor([float(pos_weight)], dtype=torch.float32, device=self.device)
            self.conf_criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)
        else:
            self.conf_criterion = nn.BCEWithLogitsLoss()
        self.loss_history = []
        self.val_loss_history = []
        self.val_acc_history = []
        self.best_loss = float("inf")
        self.best_acc = 0.0

    def _compute_loss(self, outputs, bboxes, labels):
        """Compute label-smoothed BCE confidence loss + positive-masked sigmoid bbox regression loss."""
        conf_logits = outputs[:, 4]
        targets = labels
        if self.label_smoothing > 0.0 and self.model.training:
            targets = labels * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        conf_loss = self.conf_criterion(conf_logits, targets)

        pos_mask = (labels > 0.5).float()
        if pos_mask.sum() > 0:
            pred_bboxes = torch.sigmoid(outputs[:, :4])
            raw_bbox_loss = self.bbox_criterion(pred_bboxes, bboxes).mean(dim=1)
            bbox_loss = (raw_bbox_loss * pos_mask).sum() / pos_mask.sum()
        else:
            bbox_loss = torch.tensor(0.0, device=self.device)

        return conf_loss + 2.0 * bbox_loss, conf_logits

    def train_epoch(self, dataloader, epoch: int) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for patches, bboxes, labels in tqdm(dataloader, desc=f"Epoch {epoch}"):
            patches = patches.to(self.device)
            bboxes = bboxes.to(self.device)
            labels = labels.to(self.device)

            single_sample_batch = patches.size(0) == 1
            if single_sample_batch:
                for module in self.model.modules():
                    if isinstance(module, nn.BatchNorm2d):
                        module.eval()

            outputs = self.model(patches)

            if single_sample_batch:
                for module in self.model.modules():
                    if isinstance(module, nn.BatchNorm2d):
                        module.train()

            loss, conf_logits = self._compute_loss(outputs, bboxes, labels)

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
            self.optimizer.step()

            total_loss += loss.item()
            preds = (torch.sigmoid(conf_logits) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        avg_loss = total_loss / max(1, len(dataloader))
        acc = correct / max(1, total)
        self.loss_history.append(avg_loss)
        logger.info(f"Epoch {epoch}: Train Loss = {avg_loss:.4f} | Acc = {acc:.2%}")
        return avg_loss

    def validate_epoch(self, dataloader) -> float:
        """Evaluate on validation split."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for patches, bboxes, labels in dataloader:
                patches = patches.to(self.device)
                bboxes = bboxes.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(patches)
                loss, conf_logits = self._compute_loss(outputs, bboxes, labels)
                total_loss += loss.item()
                preds = (torch.sigmoid(conf_logits) >= 0.5).float()
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        avg_loss = total_loss / max(1, len(dataloader))
        acc = correct / max(1, total)
        self.val_loss_history.append(avg_loss)
        self.val_acc_history.append(acc)
        logger.info(f"Validation: Loss = {avg_loss:.4f} | Acc = {acc:.2%}")
        return avg_loss

    def train(self, train_dataset, val_dataset=None, epochs=50,
              batch_size=32, save_path="models/head_detector.pth",
              use_cosine=False, patience=18, warmup_epochs=0, min_delta=1e-4):
        """Full training loop with stratified validation split, LR warmup/scheduling, and early stopping."""
        if val_dataset is None and len(train_dataset) >= 10 and hasattr(train_dataset, "samples"):
            pos_idx = [i for i, s in enumerate(train_dataset.samples) if s["label"] == 1]
            neg_idx = [i for i, s in enumerate(train_dataset.samples) if s["label"] == 0]
            if len(pos_idx) >= 2 and len(neg_idx) >= 2:
                np.random.shuffle(pos_idx)
                np.random.shuffle(neg_idx)
                pv = max(1, int(0.2 * len(pos_idx)))
                nv = max(1, int(0.2 * len(neg_idx)))
                val_indices = set(pos_idx[:pv] + neg_idx[:nv])
                val_samples = [train_dataset.samples[i] for i in val_indices]
                train_samples = [s for i, s in enumerate(train_dataset.samples) if i not in val_indices]
                train_dataset = FreeFireHeadDataset(
                    train_dataset.data_dir,
                    transform=train_dataset.transform,
                    augment=True,
                    samples=train_samples,
                )
                val_dataset = FreeFireHeadDataset(
                    train_dataset.data_dir,
                    transform=train_dataset.transform,
                    augment=False,
                    samples=val_samples,
                )

        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )
        val_loader = (
            DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
            if val_dataset is not None and len(val_dataset) > 0
            else None
        )

        logger.info(f"Starting training for {epochs} epochs")
        logger.info(f"Training samples: {len(train_dataset)}" + (f" | Val samples: {len(val_dataset)}" if val_loader else ""))

        scheduler = None
        plateau_scheduler = None
        if use_cosine:
            import math
            w_epochs = max(0, int(warmup_epochs))
            total_epochs = max(1, int(epochs))
            eta_ratio = min(1.0, 1e-5 / max(1e-8, self.base_lr))

            def _lr_lambda(ep_idx):
                if w_epochs > 0 and ep_idx < w_epochs:
                    return 0.2 + 0.8 * (ep_idx + 1) / w_epochs
                denom = max(1, total_epochs - w_epochs)
                progress = min(1.0, max(0.0, (ep_idx - w_epochs) / denom))
                return eta_ratio + (1.0 - eta_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

            scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=_lr_lambda)
        elif val_loader is not None:
            plateau_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-5
            )

        epochs_without_improve = 0
        for epoch in range(1, epochs + 1):
            train_loss = self.train_epoch(train_loader, epoch)
            metric_loss = self.validate_epoch(val_loader) if val_loader else train_loss
            val_acc = self.val_acc_history[-1] if (val_loader and self.val_acc_history) else 0.0

            improved = metric_loss < (self.best_loss - min_delta)
            if metric_loss < self.best_loss:
                self.best_loss = metric_loss
                self.best_acc = max(self.best_acc, val_acc)
                self.save_model(save_path)
                logger.info(f"New best model saved! Loss: {metric_loss:.4f}")

            if val_loader and patience and patience > 0:
                if improved:
                    epochs_without_improve = 0
                else:
                    epochs_without_improve += 1
                    if epochs_without_improve >= patience and epoch > max(10, int(warmup_epochs) + 5):
                        logger.info(
                            f"Early stopping at epoch {epoch}: val_loss did not improve for {patience} epochs "
                            f"(best_loss={self.best_loss:.4f})"
                        )
                        break

            if scheduler is not None:
                scheduler.step()
            elif plateau_scheduler is not None:
                plateau_scheduler.step(metric_loss)
            elif epoch % 10 == 0:
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] *= 0.8
                logger.info("Learning rate reduced")

        logger.info(f"Training complete! Best loss: {self.best_loss:.4f}")
        return self.loss_history
    
    def save_model(self, path: str):
        """Save model weights"""
        parent_dir = os.path.dirname(path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model weights"""
        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        logger.info(f"Model loaded from {path}")
    
    def plot_loss(self, save_path="logs/training_loss.png"):
        """Plot training loss curve"""
        try:
            import matplotlib.pyplot as plt
            parent_dir = os.path.dirname(save_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            plt.figure(figsize=(10, 6))
            plt.plot(self.loss_history, label="Training Loss")
            if self.val_loss_history:
                plt.plot(self.val_loss_history, label="Validation Loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title("Head Detection Model Training Loss")
            plt.legend()
            plt.grid(True)
            plt.savefig(save_path)
            plt.close()
            logger.info(f"Loss plot saved to {save_path}")
        except ImportError:
            logger.info("matplotlib not available, skipping loss plot")


def generate_sample_data(data_dir: str, num_samples: int = 100):
    """
    Generate sample training data for initial testing
    
    Creates random patches that simulate Free Fire head detection
    """
    import random
    
    os.makedirs(os.path.join(data_dir, "heads"), exist_ok=True)
    os.makedirs(os.path.join(data_dir, "non_heads"), exist_ok=True)
    
    annotations = []
    
    for i in range(num_samples):
        # Generate random 64x64 patch
        if random.random() > 0.5:
            # Head sample (slightly brighter, with a "head-like" region)
            img = np.random.randint(50, 200, (64, 64, 3), dtype=np.uint8)
            # Add a circular "head" region
            center = (random.randint(15, 45), random.randint(15, 45))
            radius = random.randint(8, 15)
            cv2.circle(img, center, radius, (200, 180, 150), -1)
            label = 1
            subdir = "heads"
            bbox = [
                max(0.0, (center[0] - radius) / 64.0),
                max(0.0, (center[1] - radius) / 64.0),
                min(1.0, (2 * radius) / 64.0),
                min(1.0, (2 * radius) / 64.0),
            ]
        else:
            # Non-head sample (random background)
            img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            label = 0
            subdir = "non_heads"
            bbox = [0.0, 0.0, 0.0, 0.0]
        
        save_dir = os.path.join(data_dir, subdir)
        # Save image
        fname = f"sample_{i:04d}.png"
        cv2.imwrite(os.path.join(save_dir, fname), img)
        
        # Save annotation (path relative to data_dir)
        annotations.append({
            "image_path": f"{subdir}/{fname}",
            "bbox": [round(v, 4) for v in bbox],
            "label": label,
        })
    
    # Save annotations
    with open(os.path.join(data_dir, "annotations.json"), "w") as f:
        json.dump(annotations, f, indent=2)
    
    logger.info(f"Generated {num_samples} sample training data in {data_dir}")


def main():
    parser = argparse.ArgumentParser(description="Train Free Fire Head Detection Model")
    parser.add_argument("--data_dir", type=str, default="./training_data",
                       help="Directory containing training data")
    parser.add_argument("--epochs", type=int, default=50,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.001,
                       help="Learning rate")
    parser.add_argument("--generate_data", action="store_true",
                       help="Generate sample data for testing")
    parser.add_argument("--save_path", type=str, default="models/head_detector.pth",
                       help="Path to save the trained model")
    
    args = parser.parse_args()
    
    # Generate sample data if requested
    if args.generate_data:
        generate_sample_data(args.data_dir, num_samples=200)
    
    # Create dataset
    dataset = FreeFireHeadDataset(args.data_dir)
    
    if len(dataset) == 0:
        logger.warning("No training data found. Generating sample data...")
        generate_sample_data(args.data_dir, num_samples=200)
        dataset = FreeFireHeadDataset(args.data_dir)
    
    # Create model
    from head_detector import HeadDetectorCNN
    model = HeadDetectorCNN()
    
    # Create trainer
    trainer = HeadDetectionTrainer(model, device="cpu", learning_rate=args.lr)
    
    # Train
    history = trainer.train(
        train_dataset=dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_path=args.save_path,
    )
    
    # Plot loss
    trainer.plot_loss()
    
    logger.info("Training complete!")


if __name__ == "__main__":
    main()

"""
Enhanced Segmentation Training Script v4
Improvements over v3:
1. ViT-Base backbone (vitb14_reg) instead of ViT-Small — more powerful features
2. 60 epochs instead of 30 — curves were still rising at epoch 30
3. LR Warmup for first 5 epochs — gentle start for larger backbone
4. All v3 improvements retained
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
from PIL import Image
import os
import random
from tqdm import tqdm

plt.switch_backend('Agg')

# ============================================================================
# Mask Conversion
# ============================================================================

value_map = {
    0: 0,        # Background
    100: 1,      # Trees
    200: 2,      # Lush Bushes
    300: 3,      # Dry Grass
    500: 4,      # Dry Bushes
    550: 5,      # Ground Clutter
    700: 6,      # Logs
    800: 7,      # Rocks
    7100: 8,     # Landscape
    10000: 9     # Sky
}
n_classes = len(value_map)

# Class weights — rare classes penalized more
CLASS_WEIGHTS = [
    0.5,   # 0: Background    (very common)
    0.8,   # 1: Trees         (common)
    1.5,   # 2: Lush Bushes   (moderate)
    1.5,   # 3: Dry Grass     (moderate)
    2.0,   # 4: Dry Bushes    (less common)
    3.5,   # 5: Ground Clutter (rare)
    4.0,   # 6: Logs          (very rare)
    3.5,   # 7: Rocks         (rare)
    1.0,   # 8: Landscape     (moderate)
    0.5,   # 9: Sky           (very common)
]


def convert_mask(mask):
    arr = np.array(mask)
    new_arr = np.zeros_like(arr, dtype=np.uint8)
    for raw_value, new_value in value_map.items():
        new_arr[arr == raw_value] = new_value
    return Image.fromarray(new_arr)


# ============================================================================
# Dataset
# ============================================================================

class EnhancedMaskDataset(Dataset):
    def __init__(self, data_dir, is_train=False):
        self.image_dir = os.path.join(data_dir, 'Color_Images')
        self.masks_dir = os.path.join(data_dir, 'Segmentation')
        self.is_train = is_train
        self.data_ids = os.listdir(self.image_dir)
        self.w = int(((960 / 2) // 14) * 14)
        self.h = int(((540 / 2) // 14) * 14)

    def __len__(self):
        return len(self.data_ids)

    def __getitem__(self, idx):
        data_id = self.data_ids[idx]
        img_path = os.path.join(self.image_dir, data_id)
        mask_path = os.path.join(self.masks_dir, data_id)

        try:
            image = Image.open(img_path).convert("RGB")
            mask = Image.open(mask_path)
            mask = convert_mask(mask)
        except Exception as e:
            print(f"Error loading {data_id}: {e}")
            raise

        image = TF.resize(image, (self.h, self.w))
        mask = TF.resize(mask, (self.h, self.w), interpolation=transforms.InterpolationMode.NEAREST)

        if self.is_train:
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
            if random.random() > 0.5:
                angle = random.uniform(-15, 15)
                image = TF.rotate(image, angle)
                mask = TF.rotate(mask, angle)
            if random.random() > 0.5:
                jitter = transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05)
                image = jitter(image)

        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        mask = torch.as_tensor(np.array(mask), dtype=torch.long).unsqueeze(0)

        return image, mask


# ============================================================================
# Model
# ============================================================================

class SegmentationHeadV4(nn.Module):
    def __init__(self, in_channels, out_channels, tokenW, tokenH):
        super().__init__()
        self.H, self.W = tokenH, tokenW

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 256, kernel_size=7, padding=3),
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        self.block1 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=7, padding=3, groups=256),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 256, kernel_size=1),
            nn.GELU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.classifier = nn.Conv2d(128, out_channels, 1)

    def forward(self, x):
        B, N, C = x.shape
        x = x.reshape(B, self.H, self.W, C).permute(0, 3, 1, 2)
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        return self.classifier(x)


# ============================================================================
# Loss
# ============================================================================

def dice_loss(pred, target, smooth=1.):
    pred = F.softmax(pred, dim=1)
    target_one_hot = F.one_hot(target, num_classes=pred.shape[1]).permute(0, 3, 1, 2).float()
    intersection = (pred * target_one_hot).sum(dim=(2, 3))
    union = pred.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
    return 1 - ((2. * intersection + smooth) / (union + smooth)).mean()


# ============================================================================
# Metrics
# ============================================================================

def compute_iou(pred, target, num_classes=10, ignore_index=255):
    pred = torch.argmax(pred, dim=1).view(-1)
    target = target.view(-1)
    iou_per_class = []
    for class_id in range(num_classes):
        if class_id == ignore_index:
            continue
        pred_inds = pred == class_id
        target_inds = target == class_id
        intersection = (pred_inds & target_inds).sum().float()
        union = (pred_inds | target_inds).sum().float()
        if union == 0:
            iou_per_class.append(float('nan'))
        else:
            iou_per_class.append((intersection / union).cpu().numpy())
    return np.nanmean(iou_per_class)


def compute_dice(pred, target, num_classes=10, smooth=1e-6):
    pred = torch.argmax(pred, dim=1).view(-1)
    target = target.view(-1)
    dice_per_class = []
    for class_id in range(num_classes):
        pred_inds = pred == class_id
        target_inds = target == class_id
        intersection = (pred_inds & target_inds).sum().float()
        dice_score = (2. * intersection + smooth) / (pred_inds.sum().float() + target_inds.sum().float() + smooth)
        dice_per_class.append(dice_score.cpu().numpy())
    return np.mean(dice_per_class)


def compute_pixel_accuracy(pred, target):
    return (torch.argmax(pred, dim=1) == target).float().mean().cpu().numpy()


def evaluate_metrics(model, backbone, data_loader, device, num_classes=10, show_progress=True):
    model.eval()
    backbone.eval()
    loader = tqdm(data_loader, desc="Evaluating", leave=False, unit="batch") if show_progress else data_loader
    iou_scores, dice_scores, pixel_accuracies = [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.amp.autocast('cuda'):
                output = backbone.forward_features(imgs)["x_norm_patchtokens"]
                logits = model(output)
                outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
            labels = labels.squeeze(dim=1).long()
            iou_scores.append(compute_iou(outputs, labels, num_classes=num_classes))
            dice_scores.append(compute_dice(outputs, labels, num_classes=num_classes))
            pixel_accuracies.append(compute_pixel_accuracy(outputs, labels))
    model.train()
    backbone.train()
    return np.mean(iou_scores), np.mean(dice_scores), np.mean(pixel_accuracies)


# ============================================================================
# Plotting & Saving
# ============================================================================

def save_training_plots(history, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(12, 10))

    titles = ['Loss vs Epoch', 'IoU vs Epoch', 'Dice Score vs Epoch', 'Pixel Accuracy vs Epoch']
    keys_train = ['train_loss', 'train_iou', 'train_dice', 'train_pixel_acc']
    keys_val   = ['val_loss',   'val_iou',   'val_dice',   'val_pixel_acc']
    ylabels    = ['Loss', 'IoU', 'Dice Score', 'Pixel Accuracy']

    for i in range(4):
        plt.subplot(2, 2, i + 1)
        plt.plot(history[keys_train[i]], label='train')
        plt.plot(history[keys_val[i]],   label='val')
        plt.title(titles[i])
        plt.xlabel('Epoch')
        plt.ylabel(ylabels[i])
        plt.legend()
        plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'all_metrics_curves_v4.png'))
    plt.close()
    print(f"Saved training curves to '{output_dir}/all_metrics_curves_v4.png'")


def save_history_to_file(history, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, 'evaluation_metrics_v4.txt')
    with open(filepath, 'w') as f:
        f.write("ENHANCED TRAINING RESULTS V4\n")
        f.write("=" * 60 + "\n\n")
        f.write("Improvements: ViT-Base + 60 Epochs + Warmup LR + Unfrozen Backbone + Class Weights\n\n")

        f.write("Final Metrics:\n")
        for key, label in [
            ('train_loss', 'Final Train Loss'), ('val_loss', 'Final Val Loss'),
            ('train_iou',  'Final Train IoU'),  ('val_iou',  'Final Val IoU'),
            ('train_dice', 'Final Train Dice'), ('val_dice', 'Final Val Dice'),
            ('train_pixel_acc', 'Final Train Accuracy'), ('val_pixel_acc', 'Final Val Accuracy'),
        ]:
            f.write(f"  {label:<25} {history[key][-1]:.4f}\n")

        f.write("\n" + "=" * 60 + "\n\nBest Results:\n")
        f.write(f"  Best Val IoU:      {max(history['val_iou']):.4f} (Epoch {np.argmax(history['val_iou']) + 1})\n")
        f.write(f"  Best Val Dice:     {max(history['val_dice']):.4f} (Epoch {np.argmax(history['val_dice']) + 1})\n")
        f.write(f"  Best Val Accuracy: {max(history['val_pixel_acc']):.4f} (Epoch {np.argmax(history['val_pixel_acc']) + 1})\n")
        f.write(f"  Lowest Val Loss:   {min(history['val_loss']):.4f} (Epoch {np.argmin(history['val_loss']) + 1})\n")
        f.write("\n" + "=" * 60 + "\n\nPer-Epoch History:\n")
        f.write("-" * 100 + "\n")
        headers = ['Epoch', 'Train Loss', 'Val Loss', 'Train IoU', 'Val IoU',
                   'Train Dice', 'Val Dice', 'Train Acc', 'Val Acc']
        f.write("{:<8} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12} {:<12}\n".format(*headers))
        f.write("-" * 100 + "\n")
        for i in range(len(history['train_loss'])):
            f.write("{:<8} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f} {:<12.4f}\n".format(
                i + 1,
                history['train_loss'][i], history['val_loss'][i],
                history['train_iou'][i],  history['val_iou'][i],
                history['train_dice'][i], history['val_dice'][i],
                history['train_pixel_acc'][i], history['val_pixel_acc'][i]
            ))
    print(f"Saved evaluation metrics to {filepath}")


# ============================================================================
# Main
# ============================================================================

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Hyperparameters
    batch_size     = 2
    w              = int(((960 / 2) // 14) * 14)
    h              = int(((540 / 2) // 14) * 14)
    n_epochs       = 60           # IMPROVEMENT: 60 epochs (was 30)
    warmup_epochs  = 5            # NEW: LR warmup for first 5 epochs
    backbone_lr    = 5e-6         # Smaller LR for larger ViT-Base
    head_lr        = 5e-4
    grad_accum_steps = 2

    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(script_dir, 'train_stats_v4')
    os.makedirs(output_dir, exist_ok=True)

    data_dir = os.path.join(script_dir, '..', 'Offroad_Segmentation_Training_Dataset',
                            'Offroad_Segmentation_Training_Dataset', 'train')
    val_dir  = os.path.join(script_dir, '..', 'Offroad_Segmentation_Training_Dataset',
                            'Offroad_Segmentation_Training_Dataset', 'val')

    trainset     = EnhancedMaskDataset(data_dir=data_dir, is_train=True)
    train_loader = DataLoader(trainset, batch_size=batch_size, shuffle=True,
                              drop_last=True, num_workers=2, pin_memory=True)
    valset       = EnhancedMaskDataset(data_dir=val_dir, is_train=False)
    val_loader   = DataLoader(valset, batch_size=batch_size, shuffle=False,
                              num_workers=2, pin_memory=True)

    print(f"Training samples:   {len(trainset)}")
    print(f"Validation samples: {len(valset)}")

    # IMPROVEMENT: ViT-Base instead of ViT-Small
    print("Loading DINOv2 ViT-Base backbone (vitb14_reg)...")
    backbone_model = torch.hub.load(repo_or_dir="facebookresearch/dinov2", model="dinov2_vitb14_reg")
    backbone_model.train()
    backbone_model.to(device)
    print("ViT-Base loaded and UNFROZEN!")

    # Get embedding dim (ViT-Base = 768)
    backbone_model.eval()
    with torch.no_grad():
        imgs, _ = next(iter(val_loader))
        output = backbone_model.forward_features(imgs.to(device))["x_norm_patchtokens"]
    n_embedding = output.shape[2]
    backbone_model.train()
    print(f"Embedding dimension: {n_embedding}  (ViT-Small=384, ViT-Base=768)")

    # Segmentation head
    classifier = SegmentationHeadV4(
        in_channels=n_embedding, out_channels=n_classes,
        tokenW=w // 14, tokenH=h // 14
    ).to(device)

    # Class weights
    class_weights = torch.tensor(CLASS_WEIGHTS, dtype=torch.float32).to(device)

    # Optimizer with separate LRs
    optimizer = optim.AdamW([
        {'params': backbone_model.parameters(), 'lr': backbone_lr, 'weight_decay': 1e-4},
        {'params': classifier.parameters(),     'lr': head_lr,     'weight_decay': 1e-4},
    ])

    # Warmup then Cosine Annealing
    warmup_scheduler  = optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda e: (e + 1) / warmup_epochs
    )
    cosine_scheduler  = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=(n_epochs - warmup_epochs), eta_min=1e-7
    )

    scaler = torch.amp.GradScaler('cuda')

    history = {k: [] for k in ['train_loss', 'val_loss', 'train_iou', 'val_iou',
                                'train_dice', 'val_dice', 'train_pixel_acc', 'val_pixel_acc']}
    best_val_iou   = 0.0
    best_model_path = os.path.join(script_dir, "segmentation_head_v4_best.pth")

    print("\nStarting training v4...")
    print(f"  Backbone:       DINOv2 ViT-Base (vitb14_reg)")
    print(f"  Epochs:         {n_epochs}  (warmup: {warmup_epochs})")
    print(f"  Backbone LR:    {backbone_lr}")
    print(f"  Head LR:        {head_lr}")
    print(f"  Class weights:  enabled")
    print(f"  Grad accum:     {grad_accum_steps} steps")
    print("=" * 80)

    for epoch in tqdm(range(n_epochs), desc="Training", unit="epoch"):

        # ---- Train ----
        classifier.train()
        backbone_model.train()
        train_losses = []
        optimizer.zero_grad()

        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{n_epochs} [Train]", leave=False)
        for i, (imgs, labels) in enumerate(train_pbar):
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.amp.autocast('cuda'):
                output  = backbone_model.forward_features(imgs)["x_norm_patchtokens"]
                logits  = classifier(output)
                outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
                labels_sq = labels.squeeze(dim=1).long()
                loss = (F.cross_entropy(outputs, labels_sq, weight=class_weights) +
                        dice_loss(outputs, labels_sq)) / grad_accum_steps

            scaler.scale(loss).backward()
            if ((i + 1) % grad_accum_steps == 0) or (i + 1 == len(train_loader)):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            train_losses.append(loss.item() * grad_accum_steps)
            train_pbar.set_postfix(loss=f"{loss.item() * grad_accum_steps:.4f}")

        # Step LR scheduler
        if epoch < warmup_epochs:
            warmup_scheduler.step()
        else:
            cosine_scheduler.step()

        # ---- Validate ----
        classifier.eval()
        backbone_model.eval()
        val_losses = []

        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{n_epochs} [Val]", leave=False):
                imgs, labels = imgs.to(device), labels.to(device)
                with torch.amp.autocast('cuda'):
                    output  = backbone_model.forward_features(imgs)["x_norm_patchtokens"]
                    logits  = classifier(output)
                    outputs = F.interpolate(logits, size=imgs.shape[2:], mode="bilinear", align_corners=False)
                    labels_sq = labels.squeeze(dim=1).long()
                    loss = F.cross_entropy(outputs, labels_sq, weight=class_weights) + dice_loss(outputs, labels_sq)
                val_losses.append(loss.item())

        # ---- Metrics ----
        train_iou, train_dice, train_acc = evaluate_metrics(classifier, backbone_model, train_loader, device, n_classes)
        val_iou,   val_dice,   val_acc   = evaluate_metrics(classifier, backbone_model, val_loader,   device, n_classes)

        history['train_loss'].append(np.mean(train_losses))
        history['val_loss'].append(np.mean(val_losses))
        history['train_iou'].append(train_iou);   history['val_iou'].append(val_iou)
        history['train_dice'].append(train_dice); history['val_dice'].append(val_dice)
        history['train_pixel_acc'].append(train_acc); history['val_pixel_acc'].append(val_acc)

        # Save best model
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save({
                'epoch': epoch + 1,
                'classifier_state_dict': classifier.state_dict(),
                'backbone_state_dict':   backbone_model.state_dict(),
                'optimizer_state_dict':  optimizer.state_dict(),
                'val_iou': val_iou,
            }, best_model_path)
            tqdm.write(f"  ✓ Best model saved — Val IoU: {val_iou:.4f} (Epoch {epoch+1})")

        tqdm.write(f"Epoch {epoch+1:>3}/{n_epochs} | "
                   f"Loss {history['val_loss'][-1]:.4f} | "
                   f"IoU {val_iou:.4f} | "
                   f"Dice {val_dice:.4f} | "
                   f"Best IoU {best_val_iou:.4f}")

        # Checkpoint plots every 10 epochs
        if (epoch + 1) % 10 == 0:
            save_training_plots(history, output_dir)
            save_history_to_file(history, output_dir)

    # Final save
    save_training_plots(history, output_dir)
    save_history_to_file(history, output_dir)

    final_path = os.path.join(script_dir, "segmentation_head_v4_final.pth")
    torch.save({'classifier_state_dict': classifier.state_dict(),
                'backbone_state_dict':   backbone_model.state_dict()}, final_path)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE — V4")
    print("=" * 60)
    print(f"  Best Val IoU:       {best_val_iou:.4f}")
    print(f"  Final Val IoU:      {history['val_iou'][-1]:.4f}")
    print(f"  Final Val Dice:     {history['val_dice'][-1]:.4f}")
    print(f"  Final Val Accuracy: {history['val_pixel_acc'][-1]:.4f}")
    print(f"\n  V3 Val IoU was:     0.5135")
    print(f"  Improvement:        +{history['val_iou'][-1] - 0.5135:.4f}")


if __name__ == "__main__":
    main()
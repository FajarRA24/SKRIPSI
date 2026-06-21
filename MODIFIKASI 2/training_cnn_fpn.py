# train_val_no_kfold.py
import os
import random
from datetime import datetime
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

# ---------------------------
# KONFIGURASI
# ---------------------------
class CFG:
    # Direktori untuk TRAIN dan VALID (pisah)
    TRAIN_IMG_DIR = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\split dataset\train\images"
    TRAIN_MASK_DIR = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\split dataset\train\masks"
    VAL_IMG_DIR = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\split dataset\val\images"
    VAL_MASK_DIR = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\split dataset\val\masks"

    OUTPUT_DIR = "./output_model_CNN_FPN"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    IMG_SIZE = 512
    BATCH_SIZE = 8
    EPOCHS = 300
    LR = 3e-4

    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    USE_PATCHES = True
    PATCH_SIZE = 64
    PATCHES_PER_IMAGE = 128
    PATCH_POS_RATIO = 0.7

    DROPOUT_RATE = 0.3
    WEIGHT_DECAY = 1e-2
    EARLY_STOP_PATIENCE = 50
    MIN_PRED_SIZE = 50

    RANDOM_SEED = 42

# ---------------------------
# MODEL
# (tetap sama arsitektur Anda, FPN optional di konstruktor)
# ---------------------------
class SEBlock(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        mid = max(1, ch//r)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1),
            nn.Sigmoid()
        )
    def forward(self, x): return x * self.fc(x)

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop=0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch)
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        self.se = SEBlock(out_ch)
        self.drop = nn.Dropout2d(drop)
    def forward(self, x):
        y = self.conv(x) + self.skip(x)
        y = self.se(y)
        return self.drop(F.relu(y, inplace=True))

class PureCNNSeg(nn.Module):
    def __init__(self, channels=[32,64,128,256], drop=0.2, use_fpn=True, fpn_channels=128):
        super().__init__()
        self.use_fpn = bool(use_fpn)
        in_ch = 3
        self.encs = nn.ModuleList()
        self.pools = nn.ModuleList()
        for ch in channels:
            self.encs.append(ResidualBlock(in_ch, ch, drop))
            self.pools.append(nn.MaxPool2d(2))
            in_ch = ch
        self.bottleneck = ResidualBlock(in_ch, in_ch*2, drop)
        if self.use_fpn:
            self.laterals = nn.ModuleList([nn.Conv2d(ch, fpn_channels, 1) for ch in channels[::-1]])
            self.lateral_bottle = nn.Conv2d(in_ch*2, fpn_channels, 1)
            self.smooth_convs = nn.ModuleList([nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(fpn_channels), nn.ReLU(inplace=True)) for _ in channels])
            self.head = nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels//2, 3, padding=1, bias=False),
                nn.BatchNorm2d(fpn_channels//2), nn.ReLU(inplace=True),
                nn.Conv2d(fpn_channels//2, 1, 1)
            )
        else:
            in_ch_dec = in_ch*2
            self.up = nn.ModuleList()
            self.decs = nn.ModuleList()
            for ch in reversed(channels):
                self.up.append(nn.ConvTranspose2d(in_ch_dec, ch, 2, stride=2))
                self.decs.append(ResidualBlock(ch*2, ch, drop))
                in_ch_dec = ch
            self.out = nn.Conv2d(in_ch_dec, 1, 1)

    def forward(self, x):
        feats = []
        for enc, pool in zip(self.encs, self.pools):
            x = enc(x)
            feats.append(x)
            x = pool(x)
        x = self.bottleneck(x)
        if self.use_fpn:
            p = self.lateral_bottle(x)
            for lateral_conv, smooth_conv, feat in zip(self.laterals, self.smooth_convs, reversed(feats)):
                p = F.interpolate(p, size=feat.shape[2:], mode='bilinear', align_corners=False)
                p = p + lateral_conv(feat)
                p = smooth_conv(p)
            return self.head(p)
        else:
            for up, dec, feat in zip(self.up, self.decs, reversed(feats)):
                x = up(x)
                if x.shape[2:] != feat.shape[2:]:
                    x = F.interpolate(x, size=feat.shape[2:], mode='bilinear', align_corners=False)
                x = torch.cat([x, feat], dim=1)
                x = dec(x)
            return self.out(x)

def weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)

# ---------------------------
# LOSS & METRIK
# ---------------------------
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth
    def forward(self, preds, targets):
        preds = torch.sigmoid(preds)
        preds_flat = preds.contiguous().view(-1)
        targets_flat = targets.contiguous().view(-1)
        intersection = (preds_flat * targets_flat).sum()
        return 1. - (2. * intersection + self.smooth) / (preds_flat.sum() + targets_flat.sum() + self.smooth)

class ComboLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight, self.dice_weight = bce_weight, dice_weight
    def forward(self, preds, targets):
        return self.bce_weight * self.bce(preds, targets) + self.dice_weight * self.dice(preds, targets)

def get_transforms(img_size, mean, std):
    train_tf = A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.GridDropout(ratio=0.5, p=0.2),
        A.RandomBrightnessContrast(p=0.3),
        A.Normalize(mean=mean, std=std),
        ToTensorV2()
    ])
    val_tf = A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(mean=mean, std=std),
        ToTensorV2()
    ])
    return train_tf, val_tf

def get_all_files(img_dir):
    exts = ('.jpg', '.png', '.jpeg')
    return sorted([f for f in os.listdir(img_dir) if f.lower().endswith(exts)])

# ---------------------------
# DATASET (robust mencari mask dengan beberapa variasi nama)
# ---------------------------
def find_mask_path_for_base(base, mask_dir):
    candidates = [base + '.png', base + '_mask.png', base + '_masks.png', base + '.jpg', base + '.jpeg']
    for c in candidates:
        p = os.path.join(mask_dir, c)
        if os.path.exists(p):
            return p
    return None

class PCBDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transforms, files_list=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transforms = transforms
        if files_list is None:
            self.files = get_all_files(img_dir)
        else:
            self.files = files_list
    def __len__(self):
        return len(self.files)
    def __getitem__(self, idx):
        fname = self.files[idx]
        base = os.path.splitext(fname)[0]
        img_path = os.path.join(self.img_dir, fname)
        mask_path = find_mask_path_for_base(base, self.mask_dir)
        if mask_path is None:
            raise FileNotFoundError(f"Mask tidak ditemukan untuk {base} di {self.mask_dir}")
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = (np.array(Image.open(mask_path).convert("L")) > 128).astype(np.float32)
        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image, mask = augmented['image'], augmented['mask']
        return image, mask.unsqueeze(0)

class PatchDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transforms, patch_size, patches_per_img, pos_ratio, files_list=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transforms = transforms
        self.patch_size = patch_size
        self.ppi = patches_per_img
        self.pos_ratio = pos_ratio
        if files_list is None:
            self.files = get_all_files(img_dir)
        else:
            self.files = files_list
        self.images_data = []
        print("Pre-loading images & masks into memory (PatchDataset)...")
        for fname in tqdm(self.files):
            base = os.path.splitext(fname)[0]
            img_path = os.path.join(self.img_dir, fname)
            mask_path = find_mask_path_for_base(base, self.mask_dir)
            if mask_path is None:
                print(f"Warning: mask not found for {fname}, skipping.")
                continue
            image = np.array(Image.open(img_path).convert("RGB"))
            mask = (np.array(Image.open(mask_path).convert("L")) > 128).astype(np.uint8)
            resized = A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE)(image=image, mask=mask)
            self.images_data.append({'image': resized['image'], 'mask': resized['mask']})
    def __len__(self):
        return len(self.images_data) * self.ppi
    def __getitem__(self, idx):
        base_idx = idx // self.ppi
        data = self.images_data[base_idx]
        image, mask = data['image'], data['mask']
        H, W, _ = image.shape
        p = self.patch_size
        for _ in range(10):
            has_positive = mask.sum() > 0
            if has_positive and random.random() < self.pos_ratio:
                ys, xs = np.where(mask > 0)
                center_idx = random.randint(0, len(ys)-1)
                cy, cx = ys[center_idx], xs[center_idx]
            else:
                cy, cx = random.randint(p//2, H - p//2 -1), random.randint(p//2, W - p//2 -1)
            y1, x1 = cy - p//2, cx - p//2
            y2, x2 = y1 + p, x1 + p
            if y1 >= 0 and x1 >= 0 and y2 <= H and x2 <= W:
                break
        else:
            cy, cx = H//2, W//2
            y1, x1 = cy - p//2, cx - p//2
            y2, x2 = y1 + p, x1 + p
        img_patch = image[y1:y2, x1:x2]
        mask_patch = mask[y1:y2, x1:x2]
        if self.transforms:
            augmented = self.transforms(image=img_patch, mask=mask_patch)
            image, mask = augmented['image'], augmented['mask']
        return image, mask.unsqueeze(0).float()

# ---------------------------
# UTILITY METRIK & CLEANUP
# ---------------------------
def remove_small_objects(preds_np, min_size=10):
    cleaned_preds = np.zeros_like(preds_np)
    for i in range(preds_np.shape[0]):
        pred_single = preds_np[i]
        pred_2d = np.squeeze(pred_single)
        if pred_2d.dtype != np.uint8:
            pred_2d = pred_2d.astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred_2d, connectivity=8)
        clean2d = np.zeros_like(pred_2d, dtype=np.uint8)
        for j in range(1, num_labels):
            if stats[j, cv2.CC_STAT_AREA] >= min_size:
                clean2d[labels == j] = 1
        cleaned_preds[i, 0, :, :] = clean2d
    return cleaned_preds

def compute_image_metrics(preds_bin, masks_bin):
    B = preds_bin.shape[0]
    ious = []
    pas = []
    for i in range(B):
        p = preds_bin[i, 0].astype(np.uint8)
        m = masks_bin[i, 0].astype(np.uint8)
        intersection = int((p & m).sum())
        union = int((p | m).sum())
        total = p.size
        correct = int((p == m).sum())
        iou = 1.0 if union == 0 else (intersection + 1e-6) / (union + 1e-6)
        pa = correct / total
        ious.append(iou)
        pas.append(pa)
    return float(np.mean(ious)), float(np.mean(pas))

# ---------------------------
# TRAIN / VALIDATION FUNCTIONS
# ---------------------------
def train_one_epoch(loader, model, optimizer, loss_fn, device):
    model.train()
    loop = tqdm(loader, desc="Training")
    running_loss = 0.0
    for images, masks in loop:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = loss_fn(outputs, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        loop.set_postfix(loss=loss.item())
    return running_loss / len(loader)


def validate(loader, model, loss_fn, device):
    model.eval()
    val_loss = 0.0
    all_ious = []
    all_pas = []
    sum_dice = 0.0
    with torch.no_grad():
        for images, masks in tqdm(loader, desc="Validating"):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            val_loss += loss.item()
            preds_bool = torch.sigmoid(outputs) > 0.5
            preds_np = preds_bool.cpu().numpy().astype(np.uint8)
            cleaned = remove_small_objects(preds_np, min_size=CFG.MIN_PRED_SIZE)
            masks_np = masks.cpu().numpy().astype(np.uint8)
            miou, mpa = compute_image_metrics(cleaned, masks_np)
            all_ious.append(miou)
            all_pas.append(mpa)
            preds_cleaned = torch.from_numpy(cleaned).to(device)
            intersection = (preds_cleaned.bool() & masks.bool()).sum()
            dice_val = ((2. * intersection + 1e-6) / (preds_cleaned.sum() + masks.sum() + 1e-6)).item()
            sum_dice += dice_val
    mean_iou = float(np.mean(all_ious)) if len(all_ious)>0 else 0.0
    mean_pa = float(np.mean(all_pas)) if len(all_pas)>0 else 0.0
    mean_dice = sum_dice / len(loader) if len(loader)>0 else 0.0
    mean_loss = val_loss / len(loader) if len(loader)>0 else 0.0
    return mean_loss, mean_iou, mean_dice, mean_pa


def save_plot(history, outdir):
    os.makedirs(outdir, exist_ok=True)
    plt.figure(figsize=(12,5))
    plt.subplot(1,2,1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.legend(); plt.grid(True)
    plt.subplot(1,2,2)
    plt.plot(history['val_iou'], label='Val IoU'); plt.title('Val IoU'); plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'training_plot.png'))
    plt.close()


def save_history_excel(history, output_dir, filename='training_log.xlsx', **kwargs):
    if 'fname' in kwargs and (filename == 'training_log.xlsx' or kwargs.get('fname')):
        filename = kwargs.get('fname', filename)

    df = pd.DataFrame({
        'epoch': list(range(1, len(history.get('train_loss', []))+1)),
        'train_loss': history.get('train_loss', []),
        'val_loss': history.get('val_loss', []),
        'val_iou': history.get('val_iou', []),
        'val_dice': history.get('val_dice', []),
        'val_mpa': history.get('val_mpa', [None]*len(history.get('train_loss', [])))
    })
    out_path = os.path.join(output_dir, filename)
    csv_path = out_path.replace('.xlsx', '.csv')
    os.makedirs(output_dir, exist_ok=True)
    try:
        df.to_excel(out_path, index=False)
        print(f"Training log disimpan sebagai Excel: {out_path}")
    except Exception as e:
        print(f"Gagal menyimpan .xlsx: {e}. Menyimpan sebagai CSV: {csv_path}")
        try:
            df.to_csv(csv_path, index=False)
            print(f"Training log disimpan sebagai CSV: {csv_path}")
        except Exception as e2:
            print(f"Gagal menyimpan log juga sebagai CSV: {e2}")


def save_model_params_report(model, outdir):
    os.makedirs(outdir, exist_ok=True)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    txt = f"Generated: {datetime.now().isoformat()}\nTotal params: {total}\nTrainable params: {trainable}\n"
    with open(os.path.join(outdir, 'model_params.txt'), 'w') as f:
        f.write(txt)
    print(txt)

# ---------------------------
# SINGLE RUN (TRAIN + VAL)
# ---------------------------
def run_training(train_files, val_files, outdir):
    os.makedirs(outdir, exist_ok=True)
    print(f"\n=== Train {len(train_files)} | Val {len(val_files)} ===")

    if CFG.USE_PATCHES:
        train_trans = get_transforms(CFG.PATCH_SIZE, CFG.MEAN, CFG.STD)[0]
        train_ds = PatchDataset(CFG.TRAIN_IMG_DIR, CFG.TRAIN_MASK_DIR, transforms=train_trans,
                                patch_size=CFG.PATCH_SIZE, patches_per_img=CFG.PATCHES_PER_IMAGE,
                                pos_ratio=CFG.PATCH_POS_RATIO, files_list=train_files)
        val_trans = get_transforms(CFG.IMG_SIZE, CFG.MEAN, CFG.STD)[1]
        val_ds = PCBDataset(CFG.VAL_IMG_DIR, CFG.VAL_MASK_DIR, transforms=val_trans, files_list=val_files)
    else:
        train_tf, val_tf = get_transforms(CFG.IMG_SIZE, CFG.MEAN, CFG.STD)
        train_ds = PCBDataset(CFG.TRAIN_IMG_DIR, CFG.TRAIN_MASK_DIR, transforms=train_tf, files_list=train_files)
        val_ds = PCBDataset(CFG.VAL_IMG_DIR, CFG.VAL_MASK_DIR, transforms=val_tf, files_list=val_files)

    train_loader = DataLoader(train_ds, batch_size=CFG.BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=CFG.BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = PureCNNSeg(channels=[32,64,128,256], drop=CFG.DROPOUT_RATE, use_fpn=True).to(CFG.DEVICE)
    model.apply(weights_init)
    save_model_params_report(model, outdir)

    optimizer = AdamW(model.parameters(), lr=CFG.LR, weight_decay=CFG.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=CFG.EPOCHS, eta_min=1e-6)
    loss_fn = ComboLoss(bce_weight=0.3, dice_weight=0.7)

    history = {'train_loss': [], 'val_loss': [], 'val_iou': [], 'val_dice': [], 'val_mpa': []}
    best_val_iou = 0.0
    epochs_no_improve = 0

    for epoch in range(CFG.EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{CFG.EPOCHS} ---")
        train_loss = train_one_epoch(train_loader, model, optimizer, loss_fn, CFG.DEVICE)
        val_loss, val_iou, val_dice, val_mpa = validate(val_loader, model, loss_fn, CFG.DEVICE)
        print(f"TrainLoss={train_loss:.4f} | ValLoss={val_loss:.4f} | ValIoU={val_iou:.4f} | ValDice={val_dice:.4f} | mPA={val_mpa:.4f}")
        history['train_loss'].append(train_loss); history['val_loss'].append(val_loss); history['val_iou'].append(val_iou); history['val_dice'].append(val_dice); history['val_mpa'].append(val_mpa)
        scheduler.step()
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            save_path = os.path.join(outdir, f"best_model_epoch_{epoch+1}_iou_{val_iou:.4f}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Saved best model: {save_path}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        save_history_excel(history, outdir, filename=f"training_log.xlsx")
        if epochs_no_improve >= CFG.EARLY_STOP_PATIENCE:
            print(f"Early stopping at epoch {epoch+1}")
            break

    save_plot(history, outdir)
    save_history_excel(history, outdir, filename=f"training_log.xlsx")

    # return summary dictionary
    return {
        'best_val_iou': best_val_iou,
        'final_val_iou': history['val_iou'][-1] if len(history['val_iou'])>0 else None,
        'final_val_dice': history['val_dice'][-1] if len(history['val_dice'])>0 else None,
        'final_val_mpa': history['val_mpa'][-1] if len(history['val_mpa'])>0 else None
    }

# ---------------------------
# MAIN
# ---------------------------
def get_paired_files(img_dir, mask_dir):
    all_files = get_all_files(img_dir)
    paired = []
    skipped = 0
    for f in all_files:
        base = os.path.splitext(f)[0]
        if find_mask_path_for_base(base, mask_dir) is not None:
            paired.append(f)
        else:
            skipped += 1
    print(f"Found {len(paired)} paired images in {img_dir}. Skipped {skipped} images without mask.")
    return paired


def main():
    os.makedirs(CFG.OUTPUT_DIR, exist_ok=True)
    print("Device:", CFG.DEVICE)
    random.seed(CFG.RANDOM_SEED)
    np.random.seed(CFG.RANDOM_SEED)
    torch.manual_seed(CFG.RANDOM_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(CFG.RANDOM_SEED)

    train_paired = get_paired_files(CFG.TRAIN_IMG_DIR, CFG.TRAIN_MASK_DIR)
    val_paired = get_paired_files(CFG.VAL_IMG_DIR, CFG.VAL_MASK_DIR)

    if len(train_paired) == 0:
        raise RuntimeError("Tidak ada pasangan image-mask di direktori TRAIN.")
    if len(val_paired) == 0:
        raise RuntimeError("Tidak ada pasangan image-mask di direktori VALID (VAL_IMG_DIR/VAL_MASK_DIR).")

    summary = run_training(train_paired, val_paired, CFG.OUTPUT_DIR)

    # simpan summary singkat
    summary_df = pd.DataFrame([summary])
    summary_csv = os.path.join(CFG.OUTPUT_DIR, "training_summary.csv")
    summary_df.to_csv(summary_csv, index=False)
    print("Training summary saved to", summary_csv)
    print(summary_df)

if __name__ == "__main__":
    main()

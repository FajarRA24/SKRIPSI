import os
import random
import time
import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import cv2
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2

# ---------------------------
# BAGIAN 1: KONFIGURASI UTAMA
# ---------------------------
class CFG:
    # Sesuaikan path direktori data Anda di sini
    TRAIN_IMG_DIR = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\split dataset\train\images"
    TRAIN_MASK_DIR = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\split dataset\train\masks"
    VAL_IMG_DIR = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\split dataset\val\images"
    VAL_MASK_DIR = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\split dataset\val\masks"

    OUTPUT_DIR = "./output_model_mtl_regresi"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # dataset/augmentasi
    IMG_SIZE = 512

    BATCH_SIZE = 8
    EPOCHS = 300
    LR = 3e-4
    REGRESSION_WEIGHT = 0.2  # Diubah dari CLASSIFICATION_WEIGHT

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

    # Jika VAL folder tidak tersedia, gunakan rasio split (train : val)
    TRAIN_VAL_SPLIT = 0.8

    # random seed
    SEED = 42

# reproducibility
random.seed(CFG.SEED)
np.random.seed(CFG.SEED)
torch.manual_seed(CFG.SEED)

# ---------------------------
# BAGIAN 2: ARSITEKTUR MODEL
# ---------------------------
class SEBlock(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        mid = max(1, ch // r)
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

class PureCNNSeg_MTL(nn.Module):
    def __init__(self, channels=[32, 64, 128], drop=0.2):
        super().__init__()
        in_ch = 3
        self.encs, self.pools = nn.ModuleList(), nn.ModuleList()
        for ch in channels:
            self.encs.append(ResidualBlock(in_ch, ch, drop))
            self.pools.append(nn.MaxPool2d(2))
            in_ch = ch
        self.bottleneck = ResidualBlock(in_ch, in_ch * 2, drop)
        bottle_ch = in_ch * 2

        self.decoder1 = ResidualBlock(bottle_ch, channels[-1], drop)
        self.decoder2 = ResidualBlock(channels[-1], channels[-2], drop)
        self.decoder3 = ResidualBlock(channels[-2], channels[-3], drop)

        self.seg_head = nn.Sequential(
            nn.Conv2d(channels[0], max(8, channels[0]//2), 3, padding=1, bias=False),
            nn.BatchNorm2d(max(8, channels[0]//2)),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(8, channels[0]//2), 1, 1)
        )

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        # Modifikasi: Tambahkan Sigmoid di akhir untuk regresi rasio [0, 1]
        self.mlp_branch = nn.Sequential(
            nn.Linear(bottle_ch, 256), 
            nn.ReLU(inplace=True), 
            nn.Dropout(0.5), 
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        feats = []
        current_x = x
        for enc, pool in zip(self.encs, self.pools):
            current_x = enc(current_x)
            feats.append(current_x)
            current_x = pool(current_x)

        bottleneck_features = self.bottleneck(current_x)

        p = self.decoder1(bottleneck_features)
        p = F.interpolate(p, size=feats[-1].shape[2:], mode='bilinear', align_corners=False)
        p = p + feats[-1]

        p = self.decoder2(p)
        p = F.interpolate(p, size=feats[-2].shape[2:], mode='bilinear', align_corners=False)
        p = p + feats[-2]

        p = self.decoder3(p)
        p = F.interpolate(p, size=feats[-3].shape[2:], mode='bilinear', align_corners=False)
        p = p + feats[-3]

        mask_logits = self.seg_head(p)

        pooled_features = self.avgpool(bottleneck_features)
        pooled_features = torch.flatten(pooled_features, 1)
        ratio_logits = self.mlp_branch(pooled_features)

        return mask_logits, ratio_logits

def weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)

# ---------------------------
# BAGIAN 3: LOSS, METRIK, & DATASET
# ---------------------------
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6): super().__init__(); self.smooth = smooth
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

class PCBDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transforms=None, files=None):
        self.img_dir, self.mask_dir, self.transforms = img_dir, mask_dir, transforms
        if files is None:
            cand = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg','.png','.jpeg'))]
        else:
            cand = files
        self.files = []
        for f in cand:
            base = os.path.splitext(f)[0]
            img_path = os.path.join(img_dir, f)
            mask_path = os.path.join(mask_dir, base + '.png')
            if os.path.exists(img_path) and os.path.exists(mask_path):
                self.files.append(f)
            else:
                print(f"[PCBDataset] Melewati {f} karena gambar/mask tidak ditemukan.")
        if len(self.files) == 0:
            raise RuntimeError(f"[PCBDataset] Tidak ada file valid di {img_dir} dengan mask di {mask_dir}")

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        full_fname = self.files[idx]; base_fname = os.path.splitext(full_fname)[0]
        img_path = os.path.join(self.img_dir, full_fname)
        mask_path = os.path.join(self.mask_dir, base_fname + '.png')

        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"))
        mask = (mask > 128).astype(np.uint8)

        if self.transforms:
            augmented = self.transforms(image=image, mask=mask)
            image_t = augmented['image']
            mask_t = augmented['mask']
        else:
            image_t = torch.from_numpy(image.transpose(2,0,1)).float() / 255.0
            mask_t = torch.from_numpy(mask).unsqueeze(0).float()

        if isinstance(mask_t, np.ndarray):
            mask_t = torch.from_numpy(mask_t).unsqueeze(0).float()
        else:
            if mask_t.dim() == 2:
                mask_t = mask_t.unsqueeze(0).float()
            else:
                mask_t = mask_t.float()

        # Kalkulasi rasio cacat
        ratio_label = float(mask_t.sum() / (mask_t.shape[1] * mask_t.shape[2]))
        return image_t, mask_t, torch.tensor(ratio_label).float()

class PatchDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transforms, patch_size, patches_per_img, pos_ratio, files=None):
        self.img_dir, self.mask_dir, self.transforms, self.patch_size, self.ppi, self.pos_ratio = img_dir, mask_dir, transforms, patch_size, patches_per_img, pos_ratio
        if files is None:
            self.files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg','.png','.jpeg'))]
        else:
            self.files = files
        print("Pre-loading data ke memori... (PatchDataset)")
        self.images_data = []
        for full_fname in tqdm(self.files):
            base_fname = os.path.splitext(full_fname)[0]
            img_path = os.path.join(self.img_dir, full_fname)
            mask_path = os.path.join(self.mask_dir, base_fname + '.png')
            if not (os.path.exists(img_path) and os.path.exists(mask_path)):
                print(f"[PatchDataset] Melewati {full_fname} karena mask tidak ditemukan.")
                continue
            image = np.array(Image.open(img_path).convert("RGB"))
            mask = (np.array(Image.open(mask_path).convert("L")) > 128).astype(np.uint8)
            resized = A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE)(image=image, mask=mask)
            self.images_data.append({'image': resized['image'], 'mask': resized['mask']})
        if len(self.images_data) == 0:
            raise RuntimeError("[PatchDataset] Tidak ada data valid setelah preload. Periksa path gambar/mask.")

    def __len__(self): return len(self.images_data) * self.ppi

    def __getitem__(self, idx):
        base_idx = idx // self.ppi
        data = self.images_data[base_idx]
        image, mask = data['image'], data['mask'] 
        H, W, _ = image.shape; p = self.patch_size

        for _ in range(10):
            has_positive = mask.sum() > 0
            if has_positive and random.random() < self.pos_ratio:
                ys, xs = np.where(mask > 0); center_idx = random.randint(0, len(ys) - 1); cy, cx = ys[center_idx], xs[center_idx]
            else:
                cy, cx = random.randint(p//2, H - p//2 -1), random.randint(p//2, W - p//2 -1)
            y1, x1 = cy - p // 2, cx - p // 2; y2, x2 = y1 + p, x1 + p
            if y1 >= 0 and x1 >= 0 and y2 <= H and x2 <= W: break
        else:
            cy, cx = H//2, W//2; y1, x1 = cy - p // 2, cx - p // 2; y2, x2 = y1 + p, x1 + p

        img_patch = image[y1:y2, x1:x2]
        mask_patch = mask[y1:y2, x1:x2]

        if self.transforms:
            augmented = self.transforms(image=img_patch, mask=mask_patch)
            image_t = augmented['image']
            mask_t = augmented['mask']
        else:
            image_t = torch.from_numpy(img_patch.transpose(2,0,1)).float() / 255.0
            mask_t = torch.from_numpy(mask_patch).float()

        if isinstance(mask_t, np.ndarray):
            mask_t = torch.from_numpy(mask_t).unsqueeze(0).float()
        else:
            if mask_t.dim() == 2:
                mask_t = mask_t.unsqueeze(0).float()
            else:
                mask_t = mask_t.float()

        # Kalkulasi rasio cacat
        ratio_label = float(mask_t.sum() / (mask_t.shape[1] * mask_t.shape[2]))
        return image_t, mask_t, torch.tensor(ratio_label).float()

def remove_small_objects(preds_np, min_size=10):
    cleaned_preds = np.zeros_like(preds_np)
    for i in range(preds_np.shape[0]):
        pred_single_image = preds_np[i]; pred_2d = np.squeeze(pred_single_image)
        if pred_2d.dtype != np.uint8: pred_2d = pred_2d.astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred_2d, connectivity=8)
        cleaned_single_image_2d = np.zeros_like(pred_2d, dtype=np.uint8)
        for j in range(1, num_labels):
            if stats[j, cv2.CC_STAT_AREA] >= min_size:
                cleaned_single_image_2d[labels == j] = 1
        cleaned_preds[i, 0, :, :] = cleaned_single_image_2d
    return cleaned_preds

# ---------------------------
# BAGIAN 4: FUNGSI TRAINING & VALIDASI
# ---------------------------
def train_one_epoch_mtl(loader, model, optimizer, seg_loss_fn, reg_loss_fn, device):
    model.train(); loop = tqdm(loader, desc="Training MTL"); seg_loss_total, reg_loss_total = 0.0, 0.0
    for batch in loop:
        images, masks, ratio_labels = batch
        images = images.to(device).float()
        masks = masks.to(device).float()
        ratio_labels = ratio_labels.to(device).float()

        optimizer.zero_grad(set_to_none=True)
        mask_logits, ratio_preds = model(images)
        seg_loss = seg_loss_fn(mask_logits, masks)
        reg_loss = reg_loss_fn(ratio_preds.squeeze(), ratio_labels)
        
        total_loss = seg_loss + CFG.REGRESSION_WEIGHT * reg_loss
        total_loss.backward(); optimizer.step()

        seg_loss_total += seg_loss.item(); reg_loss_total += reg_loss.item()
        loop.set_postfix(seg_loss=seg_loss.item(), reg_loss=reg_loss.item())
    return seg_loss_total / len(loader), reg_loss_total / len(loader)

def compute_metrics_from_preds(pred_logits_list, mask_list, pred_ratios, true_ratios):
    # Regresi Metrik (MAE & RMSE)
    preds_arr = np.array(pred_ratios)
    labels_arr = np.array(true_ratios)
    mae = float(np.mean(np.abs(preds_arr - labels_arr)))
    rmse = float(np.sqrt(np.mean((preds_arr - labels_arr)**2)))

    # Segmentasi Metrik
    ious, dices = [], []
    for p, m in zip(pred_logits_list, mask_list):
        p_flat = p.reshape(-1)
        if p_flat.max() > 1.0 or p_flat.min() < 0.0:
            p_flat = 1 / (1 + np.exp(-p_flat))
        p_bin = (p_flat >= 0.5).astype(np.uint8)
        m_flat = m.reshape(-1).astype(np.uint8)

        inter = (p_bin & m_flat).sum()
        union = (p_bin | m_flat).sum()
        iou = (inter + 1e-6) / (union + 1e-6)
        dice = (2*inter + 1e-6) / (p_bin.sum() + m_flat.sum() + 1e-6)
        ious.append(iou); dices.append(dice)

    mean_iou = float(np.mean(ious)) if len(ious) > 0 else 0.0
    mean_dice = float(np.mean(dices)) if len(dices) > 0 else 0.0

    return mean_iou, mean_dice, mae, rmse

def validate(loader, model, seg_loss_fn, reg_loss_fn, device):
    model.eval()
    val_loss = 0.0
    pred_logits_list, mask_list = [], []
    pred_ratios, true_ratios = [], []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validating"):
            images, masks, ratio_labels = batch
            images = images.to(device).float()
            masks = masks.to(device).float()
            ratio_labels = ratio_labels.to(device).float()

            mask_logits, ratio_preds = model(images)
            s_loss = seg_loss_fn(mask_logits, masks)
            r_loss = reg_loss_fn(ratio_preds.squeeze(), ratio_labels)
            
            loss = s_loss + CFG.REGRESSION_WEIGHT * r_loss
            val_loss += loss.item()
            
            probs = torch.sigmoid(mask_logits).cpu().numpy()
            gt = masks.cpu().numpy()
            
            pred_ratios.extend(ratio_preds.squeeze().cpu().tolist() if ratio_preds.numel() > 1 else [ratio_preds.item()])
            true_ratios.extend(ratio_labels.cpu().tolist() if ratio_labels.numel() > 1 else [ratio_labels.item()])

            for i in range(probs.shape[0]):
                pred_logits_list.append(probs[i, 0, :, :])
                mask_list.append(gt[i, 0, :, :])
                
    mean_iou, mean_dice, mae, rmse = compute_metrics_from_preds(pred_logits_list, mask_list, pred_ratios, true_ratios)
    return val_loss / len(loader), mean_iou, mean_dice, mae, rmse

def save_plot(history, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].plot(history['train_seg_loss'], label='Train Seg Loss')
    axes[0].plot(history['val_loss'], label='Validation Total Loss')
    axes[0].plot(history['train_reg_loss'], label='Train Reg Loss (MAE)', linestyle='--')
    axes[0].set_title('Loss over Epochs'); axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend(); axes[0].grid(True)
    
    axes[1].plot(history.get('val_iou', []), label='Validation mIoU')
    axes[1].plot(history.get('val_rmse', []), label='Validation Reg RMSE')
    axes[1].set_title('Validation Metrics over Epochs'); axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Metric'); axes[1].legend(); axes[1].grid(True)
    plt.tight_layout()
    fname = 'training_plot.png'
    plt.savefig(os.path.join(output_dir, fname))
    print(f"Grafik training telah disimpan ke {os.path.join(output_dir, fname)}")

def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

# ---------------------------
# BAGIAN 5: SCRIPT UTAMA
# ---------------------------
if __name__ == '__main__':
    os.makedirs(CFG.OUTPUT_DIR, exist_ok=True)
    print(f"Device: {CFG.DEVICE}, Using Patches: {CFG.USE_PATCHES}, IMG_SIZE={CFG.IMG_SIZE}")

    all_files = sorted([f for f in os.listdir(CFG.TRAIN_IMG_DIR) if f.lower().endswith(('.jpg','.png','.jpeg'))])
    if len(all_files) == 0:
        raise RuntimeError(f"Tidak ditemukan file di {CFG.TRAIN_IMG_DIR}")

    def filter_files_with_masks(img_dir, mask_dir, files):
        res = []
        for f in files:
            base = os.path.splitext(f)[0]
            if os.path.exists(os.path.join(mask_dir, base + '.png')):
                res.append(f)
            else:
                print(f"Peringatan: Melewati {f} karena tidak ditemukan mask {base}.png di {mask_dir}")
        return res

    val_files = []
    use_val_dir = False
    if os.path.exists(CFG.VAL_IMG_DIR) and os.path.isdir(CFG.VAL_IMG_DIR):
        val_candidates = sorted([f for f in os.listdir(CFG.VAL_IMG_DIR) if f.lower().endswith(('.jpg','.png','.jpeg'))])
        if len(val_candidates) > 0:
            val_files = filter_files_with_masks(CFG.VAL_IMG_DIR, CFG.VAL_MASK_DIR, val_candidates)
            train_files = filter_files_with_masks(CFG.TRAIN_IMG_DIR, CFG.TRAIN_MASK_DIR, all_files)
            use_val_dir = True

    if len(val_files) == 0:
        all_files = filter_files_with_masks(CFG.TRAIN_IMG_DIR, CFG.TRAIN_MASK_DIR, all_files)
        random.shuffle(all_files)
        split_idx = int(len(all_files) * CFG.TRAIN_VAL_SPLIT)
        train_files = all_files[:split_idx]
        val_files = all_files[split_idx:]
        use_val_dir = False

    if len(train_files) == 0 or len(val_files) == 0:
        raise RuntimeError(f"Hasil pembagian train/val tidak valid. train={len(train_files)}, val={len(val_files)}")

    print(f"Jumlah train files: {len(train_files)}, val files: {len(val_files)} (use_val_dir={use_val_dir})")

    train_img_dir, train_mask_dir = CFG.TRAIN_IMG_DIR, CFG.TRAIN_MASK_DIR
    if use_val_dir:
        val_img_dir, val_mask_dir = CFG.VAL_IMG_DIR, CFG.VAL_MASK_DIR
    else:
        val_img_dir, val_mask_dir = CFG.TRAIN_IMG_DIR, CFG.TRAIN_MASK_DIR

    if CFG.USE_PATCHES:
        patch_transforms = get_transforms(CFG.PATCH_SIZE, CFG.MEAN, CFG.STD)[0]
        train_ds = PatchDataset(train_img_dir, train_mask_dir, transforms=patch_transforms,
                                patch_size=CFG.PATCH_SIZE, patches_per_img=CFG.PATCHES_PER_IMAGE, pos_ratio=CFG.PATCH_POS_RATIO,
                                files=train_files)
        val_transforms = get_transforms(CFG.IMG_SIZE, CFG.MEAN, CFG.STD)[1]
        val_ds = PCBDataset(val_img_dir, val_mask_dir, transforms=val_transforms, files=val_files)
    else:
        train_transforms, val_transforms = get_transforms(CFG.IMG_SIZE, CFG.MEAN, CFG.STD)
        train_ds = PCBDataset(train_img_dir, train_mask_dir, transforms=train_transforms, files=train_files)
        val_ds = PCBDataset(val_img_dir, val_mask_dir, transforms=val_transforms, files=val_files)

    train_loader = DataLoader(train_ds, batch_size=CFG.BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=CFG.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

    model = PureCNNSeg_MTL(channels=[32, 64, 128], drop=CFG.DROPOUT_RATE).to(CFG.DEVICE)
    model.apply(weights_init)
    total_params, trainable_params = count_parameters(model)
    print(f"Model parameters: total={total_params:,}, trainable={trainable_params:,}")
    with open(os.path.join(CFG.OUTPUT_DIR, f"model_params.txt"), 'w') as f:
        f.write(f"Total params: {total_params}\nTrainable params: {trainable_params}\nChannels: [32,64,128]\nPatch_size: {CFG.PATCH_SIZE}\nUse_patches: {CFG.USE_PATCHES}\nIMG_SIZE: {CFG.IMG_SIZE}\n")

    optimizer = AdamW(model.parameters(), lr=CFG.LR, weight_decay=CFG.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=CFG.EPOCHS, eta_min=1e-6)

    seg_loss_fn = ComboLoss(bce_weight=0.5, dice_weight=0.5)
    # Gunakan L1 Loss untuk mengoptimasi Mean Absolute Error (MAE) pada regresi rasio
    reg_loss_fn = nn.L1Loss()

    history = {'train_seg_loss': [], 'train_reg_loss': [], 'val_loss': [], 'val_iou': [], 'val_dice': [], 'val_mae': [], 'val_rmse': []}
    best_val_iou = 0.0
    epochs_no_improve = 0

    for epoch in range(CFG.EPOCHS):
        print(f"\n--- Epoch {epoch+1}/{CFG.EPOCHS} ---")
        train_seg_loss, train_reg_loss = train_one_epoch_mtl(train_loader, model, optimizer, seg_loss_fn, reg_loss_fn, CFG.DEVICE)
        val_loss, val_iou, val_dice, val_mae, val_rmse = validate(val_loader, model, seg_loss_fn, reg_loss_fn, CFG.DEVICE)
        scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        print(f"Results: TrainSegLoss={train_seg_loss:.4f} | TrainRegLoss={train_reg_loss:.4f} | ValLoss={val_loss:.4f} | ValIoU={val_iou:.4f} | ValMAE={val_mae:.4f} | ValRMSE={val_rmse:.4f} | LR={current_lr:.6f}")

        history['train_seg_loss'].append(train_seg_loss); history['train_reg_loss'].append(train_reg_loss)
        history['val_loss'].append(val_loss); history['val_iou'].append(val_iou); history['val_dice'].append(val_dice)
        history['val_mae'].append(val_mae); history['val_rmse'].append(val_rmse)

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            save_path = os.path.join(CFG.OUTPUT_DIR, f"best_model_epoch_{epoch+1}_iou_{val_iou:.4f}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"🎉 New best model (by IoU) saved to {save_path}")
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= CFG.EARLY_STOP_PATIENCE:
            print(f"Early stopping dipicu pada epoch {epoch+1}!")
            break

    df = pd.DataFrame(history)
    excel_path = os.path.join(CFG.OUTPUT_DIR, f"history.xlsx")
    df.to_excel(excel_path, index_label='epoch')
    print(f"History tersimpan ke {excel_path}")

    save_plot(history, CFG.OUTPUT_DIR)
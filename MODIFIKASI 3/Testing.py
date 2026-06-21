import os
import numpy as np
import pandas as pd
from PIL import Image
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch.nn as nn

# ---------------------------
# CONFIG - sesuaikan path & opsi
# ---------------------------
class CFG:
    TEST_IMG_DIR = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\split dataset\test\images"      
    TEST_MASK_DIR = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\split dataset\test\masks"       
    MODEL_PATH = r"./output_model_mtl_regresi/best_model.pth"  # <-- sesuaikan file model hasil train
    OUTPUT_DIR = "./outputs_test_mtl_regresi"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IMG_SIZE = 512
    BATCH_SIZE = 1
    NUM_WORKERS = 0
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)
    BINARY_THRESH = 0.5
    MIN_PRED_SIZE = 50
    IOU_THRESHOLDS = np.arange(0.5, 0.96, 0.05)
    SAVE_VISUALS = True
    SHOW_IMAGE = False

# ---------------------------
# Model class
# ---------------------------
class SEBlock(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        mid = max(1, ch // r)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, mid, 1), nn.ReLU(inplace=True),
            nn.Conv2d(mid, ch, 1), nn.Sigmoid()
        )
    def forward(self, x): return x * self.fc(x)

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, drop=0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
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
    def __init__(self, channels=[32, 64, 128], drop=0.2, fpn_channels=128):
        super().__init__()
        in_ch = 3
        self.encs, self.pools = nn.ModuleList(), nn.ModuleList()
        for ch in channels:
            self.encs.append(ResidualBlock(in_ch, ch, drop))
            self.pools.append(nn.MaxPool2d(2))
            in_ch = ch
        self.bottleneck = ResidualBlock(in_ch, in_ch*2, drop)
        self.laterals = nn.ModuleList([nn.Conv2d(ch, fpn_channels, 1) for ch in channels[::-1]])
        self.lateral_bottle = nn.Conv2d(in_ch*2, fpn_channels, 1)
        self.smooth_convs = nn.ModuleList([nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_channels), nn.ReLU(inplace=True)) for _ in channels])
        self.seg_head = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels//2, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn_channels//2), nn.ReLU(inplace=True),
            nn.Conv2d(fpn_channels//2, 1, 1)
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        # Diubah: Menggunakan aktivasi Sigmoid
        self.mlp_branch = nn.Sequential(
            nn.Linear(in_ch*2, 256), 
            nn.ReLU(inplace=True), 
            nn.Dropout(0.5), 
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        feats = []; current_x = x
        for enc, pool in zip(self.encs, self.pools):
            current_x = enc(current_x); feats.append(current_x); current_x = pool(current_x)
        bottleneck_features = self.bottleneck(current_x)
        p = self.lateral_bottle(bottleneck_features)
        for lateral_conv, smooth_conv, feat in zip(self.laterals, self.smooth_convs, reversed(feats)):
            p = F.interpolate(p, size=feat.shape[2:], mode='bilinear', align_corners=False)
            p = p + lateral_conv(feat)
            p = smooth_conv(p)
        mask_logits = self.seg_head(p)
        pooled = self.avgpool(bottleneck_features); pooled = pooled.view(pooled.size(0), -1)
        ratio_preds = self.mlp_branch(pooled)
        return mask_logits, ratio_preds

# ---------------------------
# Utilities
# ---------------------------
def get_all_files(img_dir):
    exts = ('.jpg', '.png', '.jpeg')
    return sorted([f for f in os.listdir(img_dir) if f.lower().endswith(exts)])

def find_mask_path_for_base(base, mask_dir):
    candidates = [base + '.png', base + '_mask.png', base + '_masks.png', base + '.jpg', base + '.jpeg']
    for c in candidates:
        p = os.path.join(mask_dir, c)
        if os.path.exists(p): return p
    return None

def get_val_transform(img_size, mean, std):
    return A.Compose([A.Resize(img_size, img_size), A.Normalize(mean=mean, std=std), ToTensorV2()])

class TestDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_size, mean, std):
        self.img_dir = img_dir; self.mask_dir = mask_dir
        self.files = get_all_files(img_dir)
        self.img_size = img_size
        self.transform = get_val_transform(img_size, mean, std)

    def __len__(self): return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]; base = os.path.splitext(fname)[0]
        img_path = os.path.join(self.img_dir, fname)
        mask_path = find_mask_path_for_base(base, self.mask_dir)
        pil_img = Image.open(img_path).convert("RGB")
        pil_mask = Image.open(mask_path).convert("L")
        pil_img = pil_img.resize((self.img_size, self.img_size), Image.BILINEAR)
        pil_mask = pil_mask.resize((self.img_size, self.img_size), Image.NEAREST)
        img_uint8 = np.array(pil_img).astype(np.uint8)
        mask_uint8 = (np.array(pil_mask) > 128).astype(np.uint8)

        augmented = self.transform(image=img_uint8, mask=mask_uint8)
        img_tensor = augmented['image']
        mask_tensor = augmented['mask'].unsqueeze(0).float()

        return {'fname': fname, 'img_uint8': img_uint8, 'mask_uint8': mask_uint8, 'img_tensor': img_tensor, 'mask_tensor': mask_tensor}

def remove_small_objects(preds_np, min_size=10):
    arr = preds_np
    if arr.ndim == 4: arr2 = arr
    elif arr.ndim == 3: arr2 = np.expand_dims(arr, 1)
    elif arr.ndim == 2: arr2 = np.expand_dims(np.expand_dims(arr, 0), 0)
    else: arr2 = arr
    B = arr2.shape[0]
    cleaned = np.zeros_like(arr2, dtype=np.uint8)
    for i in range(B):
        pred = arr2[i,0]
        pred_bin = (pred > 0).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred_bin, connectivity=8)
        out = np.zeros_like(pred_bin, dtype=np.uint8)
        for j in range(1, num_labels):
            if stats[j, cv2.CC_STAT_AREA] >= min_size:
                out[labels==j] = 1
        cleaned[i,0] = out
    if preds_np.ndim == 2: return cleaned[0,0]
    if preds_np.ndim == 3 and preds_np.shape[0] == B: return cleaned[:,0]
    return cleaned

def pixel_metrics(pred_mask, gt_mask, smooth=1e-6):
    if torch.is_tensor(pred_mask): pred_mask = pred_mask.cpu().numpy()
    if torch.is_tensor(gt_mask): gt_mask = gt_mask.cpu().numpy()
    p = pred_mask.astype(np.uint8); g = gt_mask.astype(np.uint8)
    TP = int(np.logical_and(p==1, g==1).sum())
    FP = int(np.logical_and(p==1, g==0).sum())
    FN = int(np.logical_and(p==0, g==1).sum())
    TN = int(np.logical_and(p==0, g==0).sum())
    precision = TP / (TP + FP + smooth)
    recall = TP / (TP + FN + smooth)
    dice = (2 * TP + smooth) / (2 * TP + FP + FN + smooth)
    iou = (TP + smooth) / (TP + FP + FN + smooth)
    return {'precision': precision, 'recall': recall, 'dice': dice, 'iou': iou, 'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN}

def extract_components(binary_mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, num_labels): comps.append((labels == i).astype(np.uint8))
    return comps

def compute_pairwise_iou_matrix(pred_comps, gt_comps):
    if len(pred_comps)==0 or len(gt_comps)==0: return np.zeros((len(pred_comps), len(gt_comps)))
    M = np.zeros((len(pred_comps), len(gt_comps)), dtype=float)
    for i,p in enumerate(pred_comps):
        p_bool = p.astype(bool); p_area = p_bool.sum()
        for j,g in enumerate(gt_comps):
            g_bool = g.astype(bool)
            inter = np.logical_and(p_bool, g_bool).sum()
            union = p_area + g_bool.sum() - inter
            M[i,j] = inter/union if union>0 else 0.0
    return M

def object_level_ap(pred_mask, gt_mask, iou_thresholds):
    pred_comps = extract_components(pred_mask)
    gt_comps = extract_components(gt_mask)
    pair_iou = compute_pairwise_iou_matrix(pred_comps, gt_comps)
    precisions = []
    for thr in iou_thresholds:
        matched_p, matched_g = set(), set()
        pred_idxs, gt_idxs = np.where(pair_iou >= thr)
        pairs = list(zip(pred_idxs.tolist(), gt_idxs.tolist(), pair_iou[pred_idxs, gt_idxs].tolist()))
        pairs_sorted = sorted(pairs, key=lambda x: x[2], reverse=True)
        TP = 0
        for pi,gi,iouv in pairs_sorted:
            if pi in matched_p or gi in matched_g: continue
            matched_p.add(pi); matched_g.add(gi); TP += 1
        FP = max(0, len(pred_comps) - TP)
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        precisions.append(precision)
    ap = float(np.mean(precisions)) if len(precisions)>0 else 0.0
    return ap, len(pred_comps), len(gt_comps)

def overlay_mask_on_image(img_uint8, mask, alpha=0.4):
    img = img_uint8.copy()
    color = np.array([255,0,0], dtype=np.uint8)
    overlay = np.zeros_like(img)
    overlay[mask==1] = color
    out = img.copy()
    cv2.addWeighted(overlay, alpha, out, 1-alpha, 0, out)
    return out

def save_visual(fname, outdir, img_uint8, gt_mask, pred_mask, overlay_img):
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(1,4, figsize=(16,6))
    axes[0].imshow(img_uint8); axes[0].set_title("Original"); axes[0].axis('off')
    axes[1].imshow(gt_mask, cmap='gray'); axes[1].set_title("GT Mask"); axes[1].axis('off')
    axes[2].imshow(pred_mask, cmap='gray'); axes[2].set_title("Pred Mask"); axes[2].axis('off')
    axes[3].imshow(overlay_img); axes[3].set_title("Overlay"); axes[3].axis('off')
    plt.tight_layout()
    outpath = os.path.join(outdir, f"{os.path.splitext(fname)[0]}_viz.png")
    plt.savefig(outpath, bbox_inches='tight')
    if CFG.SHOW_IMAGE: plt.show()
    plt.close(fig)
    return outpath

# ---------------------------
# MAIN test function
# ---------------------------
def evaluate_and_save():
    os.makedirs(CFG.OUTPUT_DIR, exist_ok=True)
    visuals_dir = os.path.join(CFG.OUTPUT_DIR, "test_visuals")
    dataset = TestDataset(CFG.TEST_IMG_DIR, CFG.TEST_MASK_DIR, CFG.IMG_SIZE, CFG.MEAN, CFG.STD)
    loader = DataLoader(dataset, batch_size=CFG.BATCH_SIZE, shuffle=False, num_workers=CFG.NUM_WORKERS)

    model = PureCNNSeg_MTL(channels=[32,64,128], drop=0.3, fpn_channels=128).to(CFG.DEVICE)
    if not os.path.exists(CFG.MODEL_PATH):
        print(f"Warning: Model tidak ditemukan di {CFG.MODEL_PATH}. Pastikan path sudah sesuai hasil training.")
        return
        
    state = torch.load(CFG.MODEL_PATH, map_location=CFG.DEVICE, weights_only=True)
    try:
        model.load_state_dict(state)
    except Exception:
        new_state = {k.replace('module.',''): v for k,v in state.items()}
        model.load_state_dict(new_state)
    model.eval()

    rows = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Testing"):
            fname = batch['fname']
            if isinstance(fname, (list,tuple)): fname = fname[0]

            img_uint8 = batch['img_uint8']
            if torch.is_tensor(img_uint8): img_uint8 = img_uint8.cpu().numpy()
            if isinstance(img_uint8, list): img_uint8 = np.array(img_uint8)
            if img_uint8.ndim == 4: img_uint8 = img_uint8[0]
            if img_uint8.dtype != np.uint8: img_uint8 = img_uint8.astype(np.uint8)

            mask_uint8 = batch['mask_uint8']
            if torch.is_tensor(mask_uint8): mask_uint8 = mask_uint8.cpu().numpy()
            if isinstance(mask_uint8, list): mask_uint8 = np.array(mask_uint8)
            
            if mask_uint8.ndim == 3 and mask_uint8.shape[0] == 1: mask_np = mask_uint8[0]
            elif mask_uint8.ndim == 3 and mask_uint8.shape[-1] in (1,3): mask_np = mask_uint8[...,0]
            elif mask_uint8.ndim == 4: mask_np = mask_uint8[0,0]
            elif mask_uint8.ndim == 2: mask_np = mask_uint8
            else: mask_np = np.squeeze(mask_uint8)
            
            mask_np = (mask_np > 0).astype(np.uint8)

            img_tensor = batch['img_tensor']
            if torch.is_tensor(img_tensor):
                if img_tensor.ndim == 3: img_tensor = img_tensor.unsqueeze(0)
            else:
                img_tensor = torch.from_numpy(img_tensor).float()
                if img_tensor.ndim == 3: img_tensor = img_tensor.unsqueeze(0)
            img_tensor = img_tensor.to(CFG.DEVICE)

            # Forward MTL
            mask_logits, ratio_pred_tensor = model(img_tensor)   
            probs = torch.sigmoid(mask_logits).cpu().numpy()  
            prob = probs[0,0]
            
            # Hitung Regresi (Rasio Cacat Aktual vs Prediksi)
            ratio_pred = float(ratio_pred_tensor.item())
            actual_ratio = float(mask_np.sum() / (mask_np.shape[0] * mask_np.shape[1]))
            mae = abs(ratio_pred - actual_ratio)

            pred_bin = (prob >= CFG.BINARY_THRESH).astype(np.uint8)
            pred_cleaned = remove_small_objects(pred_bin, min_size=CFG.MIN_PRED_SIZE)
            if pred_cleaned.ndim == 3 and pred_cleaned.shape[0] == 1: pred_cleaned = pred_cleaned[0]
            if pred_cleaned.shape != mask_np.shape:
                pred_cleaned = cv2.resize(pred_cleaned.astype(np.uint8), (mask_np.shape[1], mask_np.shape[0]), interpolation=cv2.INTER_NEAREST)

            pm = pixel_metrics(pred_cleaned, mask_np)
            ap_img, n_pred_objs, n_gt_objs = object_level_ap(pred_cleaned, mask_np, CFG.IOU_THRESHOLDS)

            rows.append({
                'filename': fname,
                'iou': pm['iou'],
                'dice': pm['dice'],
                'precision': pm['precision'],
                'recall': pm['recall'],
                'actual_ratio': actual_ratio,
                'pred_ratio': ratio_pred,
                'mae_ratio': mae,
                'rmse_ratio': mae, # untuk 1 gambar rmse = mae (akar kuadratnya nanti dikompilasi)
                'TP': pm['TP'],
                'FP': pm['FP'],
                'FN': pm['FN'],
                'TN': pm['TN'],
                'n_pred_objects': n_pred_objs,
                'n_gt_objects': n_gt_objs,
                'mAP_image': ap_img
            })

            if CFG.SAVE_VISUALS:
                overlay = overlay_mask_on_image(img_uint8, pred_cleaned)
                save_visual(fname, visuals_dir, img_uint8, mask_np, pred_cleaned, overlay)

    df = pd.DataFrame(rows)
    
    summary = {
        'mean_iou': df['iou'].mean() if not df.empty else float('nan'),
        'mean_dice': df['dice'].mean() if not df.empty else float('nan'),
        'mean_precision': df['precision'].mean() if not df.empty else float('nan'),
        'mean_recall': df['recall'].mean() if not df.empty else float('nan'),
        'mean_mAP_image': df['mAP_image'].mean() if not df.empty else float('nan'),
        'mean_mae_ratio': df['mae_ratio'].mean() if not df.empty else float('nan'),
        'mean_rmse_ratio': np.sqrt((df['mae_ratio']**2).mean()) if not df.empty else float('nan'),
        'total_images': len(df)
    }

    out_xlsx = os.path.join(CFG.OUTPUT_DIR, "test_metrics.xlsx")
    try:
        with pd.ExcelWriter(out_xlsx, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='per_image')
            pd.DataFrame([summary]).to_excel(writer, index=False, sheet_name='summary')
        print(f"Saved metrics to {out_xlsx}")
    except Exception as e:
        csv_path = out_xlsx.replace('.xlsx', '.csv')
        df.to_csv(csv_path, index=False)
        print(f"Failed to write xlsx ({e}), wrote csv to {csv_path}")

    print("\n=== Summary ===")
    for k,v in summary.items():
        print(f"{k}: {v:.6f}")

if __name__ == "__main__":
    evaluate_and_save()
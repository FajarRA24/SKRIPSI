# testing_no_fpn.py
import os
import time
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ---------------------------
# KONFIGURASI (sesuaikan)
# ---------------------------
class CFG:
    TEST_IMG_DIR = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\split dataset\test\images"
    TEST_MASK_DIR = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\split dataset\test\masks"
    MODEL_PATH = r"C:\Users\BRIN\Documents\FAJAR\PENELITIAN FAJAR\RETRAIN\output_model_CNN\best_model_epoch_93_iou_0.6982.pth"  # ubah sesuai model Anda
    OUTPUT_DIR = "./test_outputs"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IMG_SIZE = 512
    BINARY_THRESH = 0.5
    MIN_PRED_SIZE = 50       # untuk remove_small_objects
    IOU_THRESHOLDS = np.arange(0.5, 0.96, 0.05)
    SAVE_VISUALS = True
    SHOW_IMAGE = False       # True jika ingin plt.show() tiap gambar
    NUM_WORKERS = 0
    BATCH_SIZE = 1

# ---------------------------
# Helper: file listing & mask find
# ---------------------------
def get_all_files(img_dir):
    exts = ('.jpg', '.png', '.jpeg')
    return sorted([f for f in os.listdir(img_dir) if f.lower().endswith(exts)])

def find_mask_path_for_base(base, mask_dir):
    candidates = [base + '.png', base + '_mask.png', base + '_masks.png', base + '.jpg', base + '.jpeg']
    for c in candidates:
        p = os.path.join(mask_dir, c)
        if os.path.exists(p):
            return p
    return None

# ---------------------------
# Remove small objects
# ---------------------------
def remove_small_objects(preds_np, min_size=10):
    """preds_np: shape (B, H, W) or (B,1,H,W) or (H,W)"""
    arr = preds_np
    squeeze = False
    if arr.ndim == 2:
        arr = np.expand_dims(arr, 0)
        squeeze = True
    if arr.ndim == 3:  # (B,H,W) -> expand channel dim
        arr = np.expand_dims(arr, 1)
    B = arr.shape[0]
    cleaned = np.zeros_like(arr, dtype=np.uint8)
    for i in range(B):
        pred_single = arr[i, 0]
        if pred_single.dtype != np.uint8:
            pred2d = (pred_single > 0).astype(np.uint8)
        else:
            pred2d = pred_single
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred2d.astype(np.uint8), connectivity=8)
        clean2d = np.zeros_like(pred2d, dtype=np.uint8)
        for j in range(1, num_labels):
            if stats[j, cv2.CC_STAT_AREA] >= min_size:
                clean2d[labels == j] = 1
        cleaned[i, 0, :, :] = clean2d
    if squeeze:
        return cleaned[:, 0, :, :][0]
    if preds_np.ndim == 3:
        return cleaned[:, 0, :, :]
    return cleaned

# ---------------------------
# TestDataset
# ---------------------------
class TestDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_size=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.files = get_all_files(img_dir)
        self.img_size = img_size

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        base = os.path.splitext(fname)[0]
        img_path = os.path.join(self.img_dir, fname)
        mask_path = find_mask_path_for_base(base, self.mask_dir)
        if mask_path is None:
            raise FileNotFoundError(f"Mask tidak ditemukan untuk {base}")

        pil_img = Image.open(img_path).convert("RGB")
        pil_mask = Image.open(mask_path).convert("L")

        if self.img_size:
            pil_img = pil_img.resize((self.img_size, self.img_size), Image.BILINEAR)
            pil_mask = pil_mask.resize((self.img_size, self.img_size), Image.NEAREST)

        img_np_uint8 = np.array(pil_img).astype(np.uint8)
        mask_np_uint8 = (np.array(pil_mask) > 128).astype(np.uint8)

        # normalisasi sederhana (sama seperti contoh test Anda: 0..1)
        img_np = img_np_uint8.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(np.transpose(img_np, (2,0,1))).float()
        mask_tensor = torch.from_numpy(mask_np_uint8).unsqueeze(0).float()

        return {
            'fname': fname,
            'img_np_uint8': img_np_uint8,
            'mask_np_uint8': mask_np_uint8,
            'img_tensor': img_tensor,
            'mask_tensor': mask_tensor
        }

# ---------------------------
# Model (tanpa FPN, sama seperti file train_val_no_fpn.py)
# ---------------------------
import torch.nn as nn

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
    def __init__(self, channels=[32,64,128,256], drop=0.2):
        super().__init__()
        in_ch = 3
        self.encs = nn.ModuleList()
        self.pools = nn.ModuleList()
        for ch in channels:
            self.encs.append(ResidualBlock(in_ch, ch, drop))
            self.pools.append(nn.MaxPool2d(2))
            in_ch = ch
        self.bottleneck = ResidualBlock(in_ch, in_ch*2, drop)

        in_ch_dec = in_ch * 2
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
        for up, dec, feat in zip(self.up, self.decs, reversed(feats)):
            x = up(x)
            if x.shape[2:] != feat.shape[2:]:
                x = F.interpolate(x, size=feat.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, feat], dim=1)
            x = dec(x)
        return self.out(x)

# ---------------------------
# Pixel-level metrics
# ---------------------------
def pixel_metrics(pred_mask, gt_mask, smooth=1e-6):
    p = pred_mask.astype(np.uint8)
    g = gt_mask.astype(np.uint8)
    TP = int(np.logical_and(p==1, g==1).sum())
    FP = int(np.logical_and(p==1, g==0).sum())
    FN = int(np.logical_and(p==0, g==1).sum())
    TN = int(np.logical_and(p==0, g==0).sum())
    precision = TP / (TP + FP + smooth)
    recall = TP / (TP + FN + smooth)
    dice = (2 * TP + smooth) / (2 * TP + FP + FN + smooth)
    iou = (TP + smooth) / (TP + FP + FN + smooth)
    return {'precision': precision, 'recall': recall, 'dice': dice, 'iou': iou, 'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN}

# ---------------------------
# Object-level AP helpers
# ---------------------------
def extract_components(binary_mask):
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
    comps = []
    for i in range(1, num_labels):
        comp_mask = (labels == i).astype(np.uint8)
        comps.append(comp_mask)
    return comps

def compute_pairwise_iou_matrix(pred_comps, gt_comps):
    if len(pred_comps) == 0 or len(gt_comps) == 0:
        return np.zeros((len(pred_comps), len(gt_comps)))
    M = np.zeros((len(pred_comps), len(gt_comps)), dtype=float)
    for i, p in enumerate(pred_comps):
        p_bool = p.astype(bool)
        p_area = p_bool.sum()
        for j, g in enumerate(gt_comps):
            g_bool = g.astype(bool)
            inter = np.logical_and(p_bool, g_bool).sum()
            union = p_area + g_bool.sum() - inter
            iou = inter / union if union > 0 else 0.0
            M[i, j] = iou
    return M

def object_level_ap(pred_mask, gt_mask, iou_thresholds):
    pred_comps = extract_components(pred_mask)
    gt_comps = extract_components(gt_mask)
    pair_iou = compute_pairwise_iou_matrix(pred_comps, gt_comps)
    precisions = []
    for thr in iou_thresholds:
        matched_pred = set()
        matched_gt = set()
        pred_idxs, gt_idxs = np.where(pair_iou >= thr)
        pairs = list(zip(pred_idxs.tolist(), gt_idxs.tolist(), pair_iou[pred_idxs, gt_idxs].tolist()))
        pairs_sorted = sorted(pairs, key=lambda x: x[2], reverse=True)
        TP = 0
        for pi, gi, iouv in pairs_sorted:
            if pi in matched_pred or gi in matched_gt:
                continue
            matched_pred.add(pi); matched_gt.add(gi); TP += 1
        FP = max(0, len(pred_comps) - TP)
        FN = max(0, len(gt_comps) - TP)
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0.0
        precisions.append(precision)
    ap = float(np.mean(precisions)) if len(precisions) > 0 else 0.0
    return ap, len(pred_comps), len(gt_comps)

# ---------------------------
# Visual helpers
# ---------------------------
def overlay_mask_on_image(img_np_uint8, mask_np, alpha=0.4):
    img = img_np_uint8.copy()
    color = np.array([255, 0, 0], dtype=np.uint8)
    colored_mask = np.zeros_like(img)
    if mask_np.ndim == 2:
        colored_mask[mask_np==1] = color
    else:
        colored_mask[mask_np[...,0]==1] = color
    out = img.copy()
    cv2.addWeighted(colored_mask, alpha, out, 1 - alpha, 0, out)
    return out

def save_visual(fname, outdir, img_np_uint8, gt_mask, pred_mask, overlay_img):
    os.makedirs(outdir, exist_ok=True)
    fig, axes = plt.subplots(1,4, figsize=(16,6))
    axes[0].imshow(img_np_uint8); axes[0].set_title("Original"); axes[0].axis('off')
    axes[1].imshow(gt_mask, cmap='gray'); axes[1].set_title("GT Mask"); axes[1].axis('off')
    axes[2].imshow(pred_mask, cmap='gray'); axes[2].set_title("Pred Mask"); axes[2].axis('off')
    axes[3].imshow(overlay_img); axes[3].set_title("Overlay"); axes[3].axis('off')
    plt.tight_layout()
    save_path = os.path.join(outdir, f"{os.path.splitext(fname)[0]}_viz.png")
    plt.savefig(save_path, bbox_inches='tight')
    if CFG.SHOW_IMAGE:
        plt.show()
    plt.close(fig)
    return save_path

# ---------------------------
# Main evaluate()
# ---------------------------
def evaluate():
    os.makedirs(CFG.OUTPUT_DIR, exist_ok=True)
    visuals_dir = os.path.join(CFG.OUTPUT_DIR, "visuals")
    df_rows = []

    dataset = TestDataset(CFG.TEST_IMG_DIR, CFG.TEST_MASK_DIR, img_size=CFG.IMG_SIZE)
    loader = DataLoader(dataset, batch_size=CFG.BATCH_SIZE, shuffle=False,
                        num_workers=CFG.NUM_WORKERS, pin_memory=(CFG.DEVICE.startswith('cuda')))

    model = PureCNNSeg(channels=[32,64,128,256], drop=0.2).to(CFG.DEVICE)
    if not os.path.exists(CFG.MODEL_PATH):
        raise FileNotFoundError(f"Model path not found: {CFG.MODEL_PATH}")
    state = torch.load(CFG.MODEL_PATH, map_location=CFG.DEVICE)
    try:
        model.load_state_dict(state)
    except Exception:
        from collections import OrderedDict
        new_state = OrderedDict()
        for k,v in state.items():
            name = k.replace('module.', '') if k.startswith('module.') else k
            new_state[name] = v
        model.load_state_dict(new_state, strict=False)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: total={total_params:,}, trainable={trainable_params:,}")

    total_images = 0
    start_time = time.time()

    with torch.no_grad():
        for batch in tqdm(loader, desc="Testing"):
            fnames = batch['fname']
            img_val = batch['img_np_uint8']
            mask_val = batch['mask_np_uint8']
            img_tensor = batch['img_tensor']
            mask_tensor = batch['mask_tensor']

            B = img_tensor.shape[0]
            img_tensor = img_tensor.to(CFG.DEVICE)

            outputs = model(img_tensor)
            probs = torch.sigmoid(outputs).cpu().numpy()  # shape (B,1,H,W)

            # normalize img & mask arrays for numpy processing
            if isinstance(img_val, list):
                img_val_np = np.stack(img_val, axis=0)
            else:
                img_val_np = np.array(img_val)
            if isinstance(mask_val, list):
                mask_val_np = np.stack(mask_val, axis=0)
            else:
                mask_val_np = np.array(mask_val)

            for i in range(B):
                fname = fnames[i] if isinstance(fnames, (list, tuple)) else fnames
                img_np_uint8 = img_val_np[i]
                m = mask_val_np[i]
                if m.ndim == 3:
                    gt_np = m[0]
                else:
                    gt_np = m
                gt_np = (gt_np > 0).astype(np.uint8)

                prob_i = probs[i, 0]
                pred_bin = (prob_i >= CFG.BINARY_THRESH).astype(np.uint8)
                pred_cleaned = remove_small_objects(pred_bin, min_size=CFG.MIN_PRED_SIZE)
                # ensure shapes match
                if pred_cleaned.shape != gt_np.shape:
                    pred_cleaned = cv2.resize(pred_cleaned.astype(np.uint8), (gt_np.shape[1], gt_np.shape[0]), interpolation=cv2.INTER_NEAREST)

                pm = pixel_metrics(pred_cleaned, gt_np)
                # compute mPA per image (mean per-class accuracy)
                eps = 1e-6
                acc_fg = pm['TP'] / (pm['TP'] + pm['FN'] + eps)      # foreground accuracy
                acc_bg = pm['TN'] / (pm['TN'] + pm['FP'] + eps)      # background accuracy
                mPA_image = 0.5 * (acc_fg + acc_bg)
                # pixel accuracy overall
                pixel_acc = (pm['TP'] + pm['TN']) / (pm['TP'] + pm['TN'] + pm['FP'] + pm['FN'] + eps)

                # object-level AP (optional)
                ap, n_pred_objs, n_gt_objs = object_level_ap(pred_cleaned, gt_np, CFG.IOU_THRESHOLDS)

                row = {
                    'filename': fname,
                    'iou': pm['iou'],
                    'dice': pm['dice'],
                    'precision': pm['precision'],
                    'recall': pm['recall'],
                    'TP': pm['TP'],
                    'FP': pm['FP'],
                    'FN': pm['FN'],
                    'TN': pm['TN'],
                    'n_pred_objects': n_pred_objs,
                    'n_gt_objects': n_gt_objs,
                    'object_AP_image': ap,
                    'pixel_accuracy': pixel_acc,
                    'mPA_image': mPA_image
                }
                df_rows.append(row)
                total_images += 1

                overlay_img = overlay_mask_on_image(img_np_uint8, pred_cleaned)
                if CFG.SAVE_VISUALS:
                    save_visual(fname, visuals_dir, img_np_uint8, gt_np, pred_cleaned, overlay_img)

    elapsed = time.time() - start_time
    fps = total_images / elapsed if elapsed > 0 else 0.0

    # save metrics
    df = pd.DataFrame(df_rows)
    if df.empty:
        print("Tidak ada data dievaluasi.")
        return
    summary = {
        'mean_iou': float(df['iou'].mean()),
        'mean_dice': float(df['dice'].mean()),
        'mean_precision': float(df['precision'].mean()),
        'mean_recall': float(df['recall'].mean()),
        'mean_mPA': float(df['mPA_image'].mean()),
        'mean_pixel_accuracy': float(df['pixel_accuracy'].mean()),
        'mean_object_AP': float(df['object_AP_image'].mean()),
        'total_images': int(len(df)),
        'inference_seconds': float(elapsed),
        'FPS': float(fps),
        'total_params': int(total_params),
        'trainable_params': int(trainable_params)
    }
    out_xlsx = os.path.join(CFG.OUTPUT_DIR, "test_metrics.xlsx")
    try:
        with pd.ExcelWriter(out_xlsx, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='per_image')
            pd.DataFrame([summary]).to_excel(writer, index=False, sheet_name='summary')
        print(f"Metrics saved to {out_xlsx}")
    except Exception as e:
        csv_path = out_xlsx.replace('.xlsx', '.csv')
        df.to_csv(csv_path, index=False)
        pd.DataFrame([summary]).to_csv(csv_path.replace('.csv','_summary.csv'), index=False)
        print(f"Gagal simpan xlsx ({e}). Menyimpan csv ke {csv_path}")

    print("=== Summary ===")
    for k, v in summary.items():
        print(f"{k}: {v}")

if __name__ == "__main__":
    evaluate()

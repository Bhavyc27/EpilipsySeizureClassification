import os
import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from scipy import ndimage
from tensorflow.keras.models import load_model
from tensorflow.keras import backend as K

# =========================================================
# PATHS
# =========================================================

MODEL_PATH = "/Users/bhavychawla/unet_ez_real.keras"
TEST_DIR   = "/Users/bhavychawla/unet_data/val/image"
MASK_DIR   = "/Users/bhavychawla/unet_data/val/mask"
SAVE_DIR   = "/Users/bhavychawla/unet_predictions"

os.makedirs(SAVE_DIR, exist_ok=True)

IMG_SIZE           = 256
THRESHOLD          = 0.5
MIN_COMPONENT_SIZE = 50
GRID_SIZE          = 5   # how many samples per grid image

# =========================================================
# METRICS
# =========================================================

smooth = 1e-4

def dice_coef(y_true, y_pred):
    y_truef = K.flatten(y_true)
    y_predf = K.flatten(y_pred)
    intersection = K.sum(y_truef * y_predf)
    return (2.0 * intersection + smooth) / (K.sum(y_truef) + K.sum(y_predf) + smooth)

def iou(y_true, y_pred):
    intersection = K.sum(y_true * y_pred)
    union = K.sum(y_true) + K.sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)

def bce_dice_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    return bce + (1 - dice_coef(y_true, y_pred))

# =========================================================
# CLEANUP
# =========================================================

def remove_small_components(mask):
    labeled, num = ndimage.label(mask)
    cleaned = np.zeros_like(mask)
    for i in range(1, num + 1):
        comp = labeled == i
        if comp.sum() >= MIN_COMPONENT_SIZE:
            cleaned[comp] = 1
    return cleaned

# =========================================================
# LOAD MODEL
# =========================================================

print("=" * 60)
print("LOADING MODEL")
print("=" * 60)

model = load_model(
    MODEL_PATH,
    custom_objects={
        "dice_coef":     dice_coef,
        "iou":           iou,
        "bce_dice_loss": bce_dice_loss
    },
    compile=False
)
print(f"Model loaded: {MODEL_PATH}\n")

# =========================================================
# COLLECT ALL NON-EMPTY MASKS
# =========================================================

print("=" * 60)
print("SCANNING FOR NON-EMPTY MASKS")
print("=" * 60)

all_image_files = sorted(glob.glob(os.path.join(TEST_DIR, "*.npy")))
print(f"Total slices found: {len(all_image_files)}")

test_images = []
for img_path in all_image_files:
    fname     = os.path.basename(img_path)
    mask_path = os.path.join(MASK_DIR, fname)
    if os.path.exists(mask_path):
        gt = np.load(mask_path)
        if gt.max() > 0:
            test_images.append((img_path, mask_path))
            # ── NO break here — collect ALL non-empty ──

print(f"Non-empty samples found: {len(test_images)}\n")

if len(test_images) == 0:
    raise RuntimeError("No non-empty masks found. Check MASK_DIR and filenames.")

# =========================================================
# PREDICT + VISUALIZE IN BATCHES OF GRID_SIZE
# =========================================================

print("=" * 60)
print("RUNNING PREDICTIONS")
print("=" * 60)

all_dice = []

# split into chunks of GRID_SIZE
chunks = [
    test_images[i : i + GRID_SIZE]
    for i in range(0, len(test_images), GRID_SIZE)
]

for chunk_idx, chunk in enumerate(chunks):

    n = len(chunk)
    fig, axes = plt.subplots(n, 3, figsize=(12, n * 4))
    fig.suptitle(
        f"U-Net  |  Input — Ground Truth — Predicted  "
        f"(batch {chunk_idx + 1}/{len(chunks)})",
        fontsize=14, fontweight="bold"
    )

    if n == 1:
        axes = axes[np.newaxis, :]

    for idx, (img_path, mask_path) in enumerate(chunk):

        fname = os.path.basename(img_path)

        # ── Load image ────────────────────────────────────
        img = np.load(img_path)

        if img.ndim == 3:
            img = img[..., 0]

        if img.max() > 1.0:
            img = img.astype(np.float32) / img.max()
        else:
            img = img.astype(np.float32)

        img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img_2ch     = np.stack([img_resized] * 2, axis=-1)  # (256, 256, 2)

        # ── Load mask ─────────────────────────────────────
        gt_mask = np.load(mask_path)

        if gt_mask.ndim == 3:
            gt_mask = gt_mask[..., 0]

        gt_mask = cv2.resize(gt_mask.astype(np.float32), (IMG_SIZE, IMG_SIZE))
        gt_mask = (gt_mask > 0.5).astype(np.uint8)

        # ── Predict ───────────────────────────────────────
        pred      = model.predict(img_2ch[np.newaxis], verbose=0)[0, :, :, 0]
        pred_mask = (pred > THRESHOLD).astype(np.uint8)

        kernel    = np.ones((3, 3), np.uint8)
        pred_mask = cv2.morphologyEx(pred_mask, cv2.MORPH_OPEN,  kernel)
        pred_mask = cv2.morphologyEx(pred_mask, cv2.MORPH_CLOSE, kernel)
        pred_mask = remove_small_components(pred_mask)

        # ── Dice ──────────────────────────────────────────
        intersection = (gt_mask * pred_mask).sum()
        dice = (2 * intersection + smooth) / (gt_mask.sum() + pred_mask.sum() + smooth)
        all_dice.append(dice)

        global_idx = chunk_idx * GRID_SIZE + idx + 1
        print(f"[{global_idx}/{len(test_images)}]  {fname}  →  Dice: {dice:.4f}")

        # ── Plot ──────────────────────────────────────────
        axes[idx, 0].imshow(img_resized, cmap="gray")
        axes[idx, 0].set_title(f"Input\n{fname}", fontsize=9)
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(gt_mask, cmap="gray")
        axes[idx, 1].set_title("Ground Truth", fontsize=9)
        axes[idx, 1].axis("off")

        axes[idx, 2].imshow(pred_mask, cmap="gray")
        axes[idx, 2].set_title(f"Predicted\nDice: {dice:.4f}", fontsize=9)
        axes[idx, 2].axis("off")

        # ── Save individual prediction ─────────────────────
        np.save(os.path.join(SAVE_DIR, fname.replace(".npy", "_pred.npy")), pred_mask)
        cv2.imwrite(os.path.join(SAVE_DIR, fname.replace(".npy", "_pred.png")), pred_mask * 255)

    # ── Save grid for this batch ───────────────────────────
    plt.tight_layout()
    grid_path = os.path.join(SAVE_DIR, f"gt_vs_pred_grid_batch{chunk_idx + 1:03d}.png")
    plt.savefig(grid_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → Grid saved: {grid_path}")

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 60)
print("DONE")
print("=" * 60)
print(f"Total slices predicted : {len(all_dice)}")
print(f"Mean Dice              : {np.mean(all_dice):.4f}")
print(f"Std Dice               : {np.std(all_dice):.4f}")
print(f"Min Dice               : {np.min(all_dice):.4f}")
print(f"Max Dice               : {np.max(all_dice):.4f}")
print(f"Predictions saved to   : {SAVE_DIR}")
print("=" * 60)
# =========================================================
# unet_train.py
# 2-CHANNEL VERSION  (reads .npy files, Input shape [H,W,2])
# =========================================================

import os
import glob
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import backend as K
from tensorflow.keras.models import Model

from tensorflow.keras.layers import (
    Input,
    Conv2D,
    MaxPooling2D,
    Conv2DTranspose,
    concatenate,
    BatchNormalization,
    Activation
)

from tensorflow.keras.optimizers import Adam

from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau
)

# =========================================================
# COLORS
# =========================================================

RED   = "\033[91m"
GREEN = "\033[92m"
CYAN  = "\033[96m"
BOLD  = "\033[1m"
RESET = "\033[0m"

def print_error(msg):
    print(f"{RED}{BOLD}ERROR: {msg}{RESET}", flush=True)

def print_success(msg):
    print(f"{GREEN}{msg}{RESET}", flush=True)

def print_info(msg):
    print(f"{CYAN}{msg}{RESET}", flush=True)

def print_warning(msg):
    print(f"{BOLD}WARNING: {msg}{RESET}", flush=True)

# =========================================================
# SETTINGS
# =========================================================

IMG_SIZE      = 256
BATCH_SIZE    = 4
EPOCHS        = 40
LEARNING_RATE = 1e-4

TRAIN_DIR  = "/Users/bhavychawla/unet_data/train"
VAL_DIR    = "/Users/bhavychawla/unet_data/val"
MODEL_PATH = "/Users/bhavychawla/unet_ez_real.keras"

# =========================================================
# REPRODUCIBILITY
# =========================================================

tf.keras.utils.set_random_seed(42)

# =========================================================
# METRICS & LOSS
# =========================================================

smooth = 1.0

def _to_bhw(t):
    """Squeeze [B,H,W,1] -> [B,H,W]; leave [B,H,W] unchanged."""
    if t.shape.rank == 4 and t.shape[-1] == 1:
        t = tf.squeeze(t, axis=-1)
    return t

def _pixel_bce(y_true, y_pred):
    """
    Per-pixel BCE -> shape [B, H, W], no spatial reduction.
    Uses numerically stable sigmoid_cross_entropy_with_logits.
    """
    eps    = 1e-7
    y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
    logits = tf.math.log(y_pred) - tf.math.log(1.0 - y_pred)
    return tf.nn.sigmoid_cross_entropy_with_logits(
        labels=tf.cast(y_true, tf.float32),
        logits=logits
    )   # [B, H, W]

def dice_coef(y_true, y_pred):
    y_true       = _to_bhw(y_true)
    y_pred       = _to_bhw(y_pred)
    y_truef      = K.flatten(y_true)
    y_predf      = K.flatten(y_pred)
    intersection = K.sum(y_truef * y_predf)
    return (2.0 * intersection + smooth) / (
        K.sum(y_truef) + K.sum(y_predf) + smooth
    )

def iou(y_true, y_pred):
    y_true       = _to_bhw(y_true)
    y_pred       = _to_bhw(y_pred)
    intersection = K.sum(y_true * y_pred)
    union        = K.sum(y_true) + K.sum(y_pred) - intersection
    return (intersection + smooth) / (union + smooth)

def bce_dice_loss(y_true, y_pred):
    y_true = _to_bhw(y_true)
    y_pred = _to_bhw(y_pred)
    bce    = tf.reduce_mean(_pixel_bce(y_true, y_pred))
    return bce + (1.0 - dice_coef(y_true, y_pred))

# =========================================================
# VERIFY DATASET
# Looks for paired .npy files in image/ and mask/ folders
# =========================================================

def verify_dataset(base_dir):
    image_dir = os.path.join(base_dir, "image")
    mask_dir  = os.path.join(base_dir, "mask")

    image_files = sorted(glob.glob(os.path.join(image_dir, "*.npy")))
    mask_files  = sorted(glob.glob(os.path.join(mask_dir,  "*.npy")))

    image_map = {os.path.basename(f): f for f in image_files}
    mask_map  = {os.path.basename(f): f for f in mask_files}

    common         = sorted(set(image_map.keys()) & set(mask_map.keys()))
    missing_masks  = sorted(set(image_map.keys()) - set(mask_map.keys()))
    missing_images = sorted(set(mask_map.keys())  - set(image_map.keys()))

    print("\n" + "=" * 60)
    print_info(f"VERIFYING: {base_dir}")
    print("=" * 60)
    print(f"Images found : {len(image_files)}")
    print(f"Masks found  : {len(mask_files)}")
    print_success(f"Valid pairs  : {len(common)}")

    if missing_masks:
        print_error(f"Missing masks  : {len(missing_masks)}")
        for x in missing_masks[:10]:
            print_error(f"  {x}")

    if missing_images:
        print_error(f"Missing images : {len(missing_images)}")
        for x in missing_images[:10]:
            print_error(f"  {x}")

    return common   # list of filenames (stems only, e.g. "sub-1_axial_z042.npy")

# =========================================================
# DATASET CHECK
# =========================================================

train_files = verify_dataset(TRAIN_DIR)
val_files   = verify_dataset(VAL_DIR)

train_count = len(train_files)
val_count   = len(val_files)

if train_count == 0:
    raise RuntimeError("No valid training pairs found")

if val_count == 0:
    raise RuntimeError("No valid validation pairs found")

# =========================================================
# CLASS WEIGHT ESTIMATION
# Samples up to sample_n masks to estimate how rare
# lesion pixels are, then returns an inverse-frequency weight
# =========================================================

def estimate_pos_weight(file_list, mask_dir, sample_n=200):
    sampled  = file_list[:sample_n]
    pos_frac = []

    for fname in sampled:
        path = os.path.join(mask_dir, fname)
        m    = np.load(path).astype(np.float32)   # [H, W], values 0 or 1
        pos_frac.append(float(m.mean()))

    mean_pos = float(np.mean(pos_frac)) if pos_frac else 0.5

    if mean_pos <= 0 or mean_pos >= 1:
        print_warning(
            f"Unexpected mean positive fraction ({mean_pos:.4f}). "
            "Defaulting to class_weight = 1.0."
        )
        return 1.0

    weight = (1.0 - mean_pos) / mean_pos
    print_info(
        f"Mean positive-pixel fraction : {mean_pos:.4f}\n"
        f"Positive class weight        : {weight:.2f}"
    )
    return weight

pos_weight = estimate_pos_weight(
    train_files,
    os.path.join(TRAIN_DIR, "mask")
)

# =========================================================
# WEIGHTED LOSS
# =========================================================

def weighted_bce_dice_loss(y_true, y_pred):
    """
    Per-pixel weighted BCE + Dice.
    Lesion pixels are upweighted by pos_weight to counter
    the severe class imbalance (~1% lesion pixels).
    """
    y_true     = _to_bhw(y_true)
    y_pred     = _to_bhw(y_pred)
    pixel_bce  = _pixel_bce(y_true, y_pred)              # [B, H, W]
    weight_map = y_true * (pos_weight - 1.0) + 1.0       # [B, H, W]
    bce        = tf.reduce_mean(weight_map * pixel_bce)   # scalar
    return bce + (1.0 - dice_coef(y_true, y_pred))

# =========================================================
# tf.data PIPELINE
#
# load_pair:
#   reads two .npy files and returns
#     img  : float32 [H, W, 2]   (T1 channel 0, FLAIR channel 1)
#     mask : float32 [H, W]      (0.0 or 1.0)
#
# Masks are kept as [H,W] (no trailing channel dim) so the
# loss functions receive consistent shapes without squeezing.
# =========================================================

AUTOTUNE = tf.data.AUTOTUNE

def _load_npy_float(path):
    # Image loader — returns float32 (already stored as float32)
    return np.load(path.decode("utf-8")).astype(np.float32)

def _load_npy_mask(path):
    # Mask loader — stored as uint8, cast to float32 before returning
    # so tf.numpy_function dtype contract is satisfied
    return np.load(path.decode("utf-8")).astype(np.float32)

def load_pair(fname, image_dir, mask_dir):
    img_path  = tf.strings.join([image_dir,  "/", fname])
    mask_path = tf.strings.join([mask_dir,   "/", fname])

    # Load image — shape [H, W, 2], float32, already in [0,1]
    img = tf.numpy_function(_load_npy_float, [img_path],  tf.float32)
    img.set_shape([IMG_SIZE, IMG_SIZE, 2])

    # Load mask — shape [H, W], uint8 cast to float32 inside loader
    mask = tf.numpy_function(_load_npy_mask, [mask_path], tf.float32)
    mask.set_shape([IMG_SIZE, IMG_SIZE])

    # Ensure mask is binary float
    mask = tf.cast(mask > 0.5, tf.float32)

    return img, mask   # [H,W,2], [H,W]

def augment(img, mask):
    """
    Apply identical random spatial augmentation to image and mask.

    Strategy: concatenate img [H,W,2] and mask [H,W,1] into a
    single [H,W,3] tensor, apply spatial transforms, then split.
    Photometric augmentation is applied to img channels only.
    """
    mask_3   = tf.expand_dims(mask, axis=-1)          # [H, W, 1]
    combined = tf.concat([img, mask_3], axis=-1)      # [H, W, 3]

    # Random horizontal flip
    combined = tf.image.random_flip_left_right(combined)

    # Random crop + resize (~90% zoom)
    shape    = tf.shape(combined)
    crop_h   = tf.cast(tf.cast(shape[0], tf.float32) * 0.9, tf.int32)
    crop_w   = tf.cast(tf.cast(shape[1], tf.float32) * 0.9, tf.int32)
    combined = tf.image.random_crop(combined, [crop_h, crop_w, 3])
    combined = tf.image.resize(combined, [IMG_SIZE, IMG_SIZE])

    img  = combined[:, :, :2]   # [H, W, 2]  — T1 and FLAIR
    mask = combined[:, :, 2]    # [H, W]

    # Photometric augmentation on each MRI channel independently
    # random_brightness / random_contrast expect [..., channels] ≥ 1
    # so we process channel-by-channel to avoid cross-channel coupling
    t1_ch    = tf.expand_dims(img[:, :, 0], axis=-1)   # [H, W, 1]
    flair_ch = tf.expand_dims(img[:, :, 1], axis=-1)   # [H, W, 1]

    t1_ch    = tf.image.random_brightness(t1_ch,    0.1)
    t1_ch    = tf.image.random_contrast(t1_ch,    0.9, 1.1)
    flair_ch = tf.image.random_brightness(flair_ch, 0.1)
    flair_ch = tf.image.random_contrast(flair_ch, 0.9, 1.1)

    img  = tf.concat([t1_ch, flair_ch], axis=-1)        # [H, W, 2]
    img  = tf.clip_by_value(img, 0.0, 1.0)

    # Re-binarize mask after resize interpolation artefacts
    mask = tf.cast(mask > 0.5, tf.float32)

    return img, mask   # [H,W,2], [H,W]


def build_dataset(file_list, image_dir, mask_dir, augment_data, batch_size):
    ds = tf.data.Dataset.from_tensor_slices(file_list)
    ds = ds.map(
        lambda f: load_pair(f, image_dir, mask_dir),
        num_parallel_calls=AUTOTUNE
    )

    if augment_data:
        ds = ds.map(augment, num_parallel_calls=AUTOTUNE)
        ds = ds.shuffle(buffer_size=min(len(file_list), 500), seed=42)

    ds = ds.batch(batch_size).prefetch(AUTOTUNE)
    return ds

# =========================================================
# BUILD DATASETS
# =========================================================

print("\n" + "=" * 60)
print_info("BUILDING tf.data DATASETS")
print("=" * 60)

train_ds = build_dataset(
    train_files,
    os.path.join(TRAIN_DIR, "image"),
    os.path.join(TRAIN_DIR, "mask"),
    augment_data=True,
    batch_size=BATCH_SIZE
)

val_ds = build_dataset(
    val_files,
    os.path.join(VAL_DIR, "image"),
    os.path.join(VAL_DIR, "mask"),
    augment_data=False,
    batch_size=BATCH_SIZE
)

# =========================================================
# MODEL
# Only change from the original: Input shape is (256,256,2)
# instead of (256,256,3).  Everything else is identical.
# =========================================================

def conv_block(x, filters):
    x = Conv2D(filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = Conv2D(filters, 3, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    return x

def unet(input_size=(256, 256, 2)):   # ← 2 channels: T1 + FLAIR
    inputs = Input(input_size)

    c1 = conv_block(inputs, 32);  p1 = MaxPooling2D()(c1)
    c2 = conv_block(p1,     64);  p2 = MaxPooling2D()(c2)
    c3 = conv_block(p2,    128);  p3 = MaxPooling2D()(c3)
    c4 = conv_block(p3,    256);  p4 = MaxPooling2D()(c4)

    bn = conv_block(p4, 512)

    u5 = Conv2DTranspose(256, 2, strides=2, padding="same")(bn)
    u5 = concatenate([u5, c4]); c5 = conv_block(u5, 256)

    u6 = Conv2DTranspose(128, 2, strides=2, padding="same")(c5)
    u6 = concatenate([u6, c3]); c6 = conv_block(u6, 128)

    u7 = Conv2DTranspose(64, 2, strides=2, padding="same")(c6)
    u7 = concatenate([u7, c2]); c7 = conv_block(u7, 64)

    u8 = Conv2DTranspose(32, 2, strides=2, padding="same")(c7)
    u8 = concatenate([u8, c1]); c8 = conv_block(u8, 32)

    outputs = Conv2D(1, 1, activation="sigmoid")(c8)

    return Model(inputs, outputs)

# =========================================================
# BUILD + COMPILE
# =========================================================

print("\n" + "=" * 60)
print_info("BUILDING MODEL")
print("=" * 60)

model = unet()

model.compile(
    optimizer=Adam(LEARNING_RATE),
    loss=weighted_bce_dice_loss,
    metrics=[dice_coef, iou]
)

model.summary()

# =========================================================
# CALLBACKS
# =========================================================

callbacks = [
    ModelCheckpoint(
        MODEL_PATH,
        save_best_only=True,
        monitor="val_loss",
        mode="min",
        verbose=1
    ),
    EarlyStopping(
        patience=10,
        monitor="val_loss",
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    ),
]

# =========================================================
# TRAIN
# =========================================================

print("\n" + "=" * 60)
print_info("TRAINING")
print("=" * 60)
print(f"Train pairs : {train_count}")
print(f"Val pairs   : {val_count}")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# =========================================================
# PLOTS
# =========================================================

print("\n" + "=" * 60)
print_info("SAVING PLOTS")
print("=" * 60)

h = history.history

plt.figure(figsize=(8, 6))
plt.plot(h["loss"],     label="Train")
plt.plot(h["val_loss"], label="Val")
plt.legend(); plt.title("Loss")
plt.savefig("loss.png", dpi=150); plt.close()

plt.figure(figsize=(8, 6))
plt.plot(h["dice_coef"],     label="Train")
plt.plot(h["val_dice_coef"], label="Val")
plt.legend(); plt.title("Dice")
plt.savefig("dice.png", dpi=150); plt.close()

plt.figure(figsize=(8, 6))
plt.plot(h["iou"],     label="Train")
plt.plot(h["val_iou"], label="Val")
plt.legend(); plt.title("IoU")
plt.savefig("iou.png", dpi=150); plt.close()

print_success("Saved loss.png")
print_success("Saved dice.png")
print_success("Saved iou.png")

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 60)
print_info("TRAINING COMPLETE")
print("=" * 60)
print_success(f"Model saved -> {MODEL_PATH}")
print(f"Train pairs used : {train_count}")
print(f"Val pairs used   : {val_count}")
print(f"Pos class weight : {pos_weight:.2f}")
print("=" * 60)
# =========================================================
# unet_predict.py
# FINAL STABLE VERSION
# =========================================================

import os
import glob
import traceback

import cv2
import nibabel as nib
import numpy as np
import tensorflow as tf

from scipy import ndimage

from tensorflow.keras.models import load_model
from tensorflow.keras import backend as K

# =========================================================
# COLORS
# =========================================================

RED = "\033[91m"
GREEN = "\033[92m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

def print_error(msg):
    print(f"{RED}{BOLD}ERROR: {msg}{RESET}", flush=True)

def print_success(msg):
    print(f"{GREEN}{msg}{RESET}", flush=True)

def print_info(msg):
    print(f"{CYAN}{msg}{RESET}", flush=True)

# =========================================================
# PATHS
# =========================================================

MODEL_PATH = "/Users/bhavychawla/unet_ez_real.keras"

TEST_DIR = "/Users/bhavychawla/unet_data/val/image"

SAVE_DIR = "/Users/bhavychawla/unet_predictions"

DATASET_DIR = "/Users/bhavychawla/Downloads/ds005602"

os.makedirs(SAVE_DIR, exist_ok=True)

# =========================================================
# SETTINGS
# =========================================================

IMG_SIZE = 256

THRESHOLD = 0.5

MIN_COMPONENT_SIZE = 50

# =========================================================
# METRICS
# =========================================================

smooth = 1e-4

def dice_coef(y_true, y_pred):

    y_truef = K.flatten(y_true)
    y_predf = K.flatten(y_pred)

    intersection = K.sum(y_truef * y_predf)

    return (

        2.0 * intersection + smooth

    ) / (

        K.sum(y_truef)
        + K.sum(y_predf)
        + smooth
    )

def iou(y_true, y_pred):

    intersection = K.sum(y_true * y_pred)

    union = (

        K.sum(y_true)
        + K.sum(y_pred)
        - intersection
    )

    return (

        intersection + smooth

    ) / (

        union + smooth
    )

def bce_dice_loss(y_true, y_pred):

    bce = tf.keras.losses.binary_crossentropy(
        y_true,
        y_pred
    )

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

print("\n" + "=" * 60)
print_info("LOADING MODEL")
print("=" * 60)

if not os.path.exists(MODEL_PATH):

    print_error(
        f"Model not found:\n{MODEL_PATH}"
    )

    raise FileNotFoundError(MODEL_PATH)

model = load_model(

    MODEL_PATH,

    custom_objects={

        "dice_coef": dice_coef,
        "iou": iou,
        "bce_dice_loss": bce_dice_loss
    },

    compile=False
)

print_success("Model loaded successfully.")

# =========================================================
# TEST IMAGES
# =========================================================

test_images = sorted(
    glob.glob(
        os.path.join(TEST_DIR, "*.png")
    )
)

print("\n" + "=" * 60)
print_info("TEST DATA")
print("=" * 60)

print(f"Found test slices: {len(test_images)}")

if len(test_images) == 0:

    print_error(
        "No PNG files found."
    )

    raise RuntimeError("No test images")

# =========================================================
# PREDICTION LOOP
# =========================================================

processed = 0
skipped = 0
failed = []

print("\n" + "=" * 60)
print_info("RUNNING PREDICTIONS")
print("=" * 60)

for i, img_path in enumerate(test_images):

    try:

        fname = os.path.basename(img_path)

        img = cv2.imread(img_path)

        if img is None:

            print_error(
                f"Skipping unreadable image: {fname}"
            )

            skipped += 1

            continue

        # =================================================
        # RESIZE + NORMALIZE
        # =================================================

        img = cv2.resize(

            img,

            (IMG_SIZE, IMG_SIZE)
        )

        img_f = (
            img.astype(np.float32) / 255.0
        )

        # =================================================
        # PREDICT
        # =================================================

        pred = model.predict(

            img_f[np.newaxis],

            verbose=0

        )[0, :, :, 0]

        pred_mask = (

            pred > THRESHOLD

        ).astype(np.uint8)

        # =================================================
        # MORPHOLOGY
        # =================================================

        kernel = np.ones((3, 3), np.uint8)

        pred_mask = cv2.morphologyEx(

            pred_mask,

            cv2.MORPH_OPEN,

            kernel
        )

        pred_mask = cv2.morphologyEx(

            pred_mask,

            cv2.MORPH_CLOSE,

            kernel
        )

        # =================================================
        # REMOVE SMALL COMPONENTS
        # =================================================

        pred_mask = remove_small_components(
            pred_mask
        )

        # =================================================
        # SAVE
        # =================================================

        save_path = os.path.join(

            SAVE_DIR,

            fname.replace(
                ".png",
                "_pred.png"
            )
        )

        cv2.imwrite(

            save_path,

            pred_mask * 255
        )

        processed += 1

        # =================================================
        # PROGRESS
        # =================================================

        if (i + 1) % 100 == 0:

            print_info(

                f"Processed "
                f"{i+1}/{len(test_images)}"
            )

    except Exception as e:

        print_error(
            f"Failed on {fname}: {e}"
        )

        traceback.print_exc()

        failed.append(
            (fname, str(e))
        )

# =========================================================
# SUMMARY
# =========================================================

print("\n" + "=" * 60)
print_info("PREDICTION COMPLETE")
print("=" * 60)

print_success(f"Processed : {processed}")

print_info(f"Skipped    : {skipped}")

if len(failed) > 0:

    print_error(
        f"Failed     : {len(failed)}"
    )

    for fname, reason in failed:

        print_error(
            f"{fname} → {reason}"
        )

print("\nSaved predictions:")
print(SAVE_DIR)

print("=" * 60)
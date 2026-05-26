# =========================================================
# slice_extractor.py
# 2-CHANNEL VERSION  (T1 + FLAIR stored as .npy)
# =========================================================

import os
import glob
import shutil
import traceback

import nibabel as nib
import numpy as np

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
# CONFIG
# =========================================================

DATASET_DIR = "/Users/bhavychawla/Downloads/ds005602"

OUTPUT_DIR = "/Users/bhavychawla/unet_data"

VAL_PERCENT = 0.15

IMG_SIZE = 256

MIN_BRAIN_PERCENT = 0.05

# =========================================================
# REMOVE OLD OUTPUT
# =========================================================

if os.path.exists(OUTPUT_DIR):
    print_info(f"\nRemoving old folder:\n{OUTPUT_DIR}")
    shutil.rmtree(OUTPUT_DIR)

# =========================================================
# CREATE FOLDERS
# image/ stores .npy files of shape [H, W, 2]  (float32, 0-1)
# mask/  stores .npy files of shape [H, W]     (uint8,   0 or 1)
# =========================================================

for split in ["train", "val"]:
    os.makedirs(os.path.join(OUTPUT_DIR, split, "image"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, split, "mask"),  exist_ok=True)

print_success("\nCreated fresh output folders.")

# =========================================================
# HELPERS
# =========================================================

def strip_sub_prefix(subject_id):
    """Return the part after the first 'sub-' prefix."""
    if "-" in subject_id:
        return subject_id.split("-", 1)[1]
    return subject_id


def norm_slice(s):
    """Min-max normalise a 2-D array to [0, 1] float32."""
    s  = s.astype(np.float32)
    s  = s - s.min()
    mx = s.max()
    if mx > 0:
        s = s / mx
    return s


def resize_slice(arr, size):
    """
    Resize a 2-D float32 array to (size, size) using bilinear
    interpolation, without importing cv2.
    Uses numpy zoom so there is no extra dependency.
    """
    from scipy.ndimage import zoom
    zy = size / arr.shape[0]
    zx = size / arr.shape[1]
    return zoom(arr, (zy, zx), order=1).astype(np.float32)


def resize_mask(arr, size):
    """Resize a binary mask with nearest-neighbour interpolation."""
    from scipy.ndimage import zoom
    zy = size / arr.shape[0]
    zx = size / arr.shape[1]
    resized = zoom(arr.astype(np.float32), (zy, zx), order=0)
    return (resized > 0.5).astype(np.uint8)

# =========================================================
# SAVE SINGLE SLICE
# =========================================================

def save_slice(t1_sl, flair_sl, mask_sl, fname_stem, img_dir, mask_dir):
    """
    Save one slice pair as .npy files.

    image : float32 [H, W, 2]  — channel 0 = T1, channel 1 = FLAIR
    mask  : uint8   [H, W]     — 0 / 1
    """
    t1_r    = resize_slice(norm_slice(t1_sl),    IMG_SIZE)
    flair_r = resize_slice(norm_slice(flair_sl), IMG_SIZE)

    img = np.stack([t1_r, flair_r], axis=-1)          # [H, W, 2]

    mask_r = resize_mask(mask_sl, IMG_SIZE)            # [H, W]

    np.save(os.path.join(img_dir,  fname_stem + ".npy"), img)
    np.save(os.path.join(mask_dir, fname_stem + ".npy"), mask_r)

# =========================================================
# SLICE EXTRACTION
# =========================================================

def volume_to_slices(t1, flair, mask, subject_id, split, output_dir,
                     min_brain=0.05):

    img_dir  = os.path.join(output_dir, split, "image")
    mask_dir = os.path.join(output_dir, split, "mask")

    saved           = 0
    mask_pos_saved  = 0

    axes_cfg = [
        ("axial",    lambda z: (t1[:, :, z],   flair[:, :, z],   mask[:, :, z]),   t1.shape[2], "axial_z{:03d}"),
        ("coronal",  lambda y: (t1[:, y, :],   flair[:, y, :],   mask[:, y, :]),   t1.shape[1], "coronal_y{:03d}"),
        ("sagittal", lambda x: (t1[x, :, :],   flair[x, :, :],   mask[x, :, :]),   t1.shape[0], "sagittal_x{:03d}"),
    ]

    for label, slicer, n, fmt in axes_cfg:
        for i in range(n):
            t1_sl, flair_sl, mask_sl = slicer(i)

            has_mask = mask_sl.any()
            brain_ok = (t1_sl > 0).mean() >= min_brain

            if not (brain_ok or has_mask):
                continue

            fname_stem = f"{subject_id}_{fmt.format(i)}"
            save_slice(t1_sl, flair_sl, mask_sl, fname_stem, img_dir, mask_dir)

            saved += 1
            if has_mask:
                mask_pos_saved += 1

    return saved, mask_pos_saved

# =========================================================
# FIND SUBJECTS
# =========================================================

all_subjects = sorted(glob.glob(os.path.join(DATASET_DIR, "sub-*")))

subject_pairs = []
skipped       = []

print("\n" + "=" * 60)
print_info(f"Scanning {len(all_subjects)} subjects")
print("=" * 60)

for subject_path in all_subjects:

    subject_id = "UNKNOWN"

    try:
        subject_id = os.path.basename(subject_path)
        mask_id    = strip_sub_prefix(subject_id)

        prep_dir   = os.path.join(subject_path, "preprocessed")

        t1_path    = os.path.join(prep_dir, f"{subject_id}_T1w_preprocessed.nii.gz")
        flair_path = os.path.join(prep_dir, f"{subject_id}_FLAIR_preprocessed.nii.gz")
        mask_path  = os.path.join(prep_dir, "masks", f"{mask_id}_mask_in_T1preproc.nii.gz")

        missing = []
        if not os.path.exists(t1_path):    missing.append("T1")
        if not os.path.exists(flair_path): missing.append("FLAIR")
        if not os.path.exists(mask_path):  missing.append("MASK")

        if missing:
            print_error(f"Skipping {subject_id} (missing: {', '.join(missing)})")
            skipped.append(subject_id)
            continue

        # Try to parse numeric suffix for sorting.
        # If subject ID suffix is not a pure integer (e.g. sub-01a),
        # fall back to alphabetic sort key so the subject is NOT
        # silently dropped — it still gets processed.
        raw_suffix = subject_id.split("-", 1)[1]
        try:
            num = int(raw_suffix)
        except ValueError:
            print_warning(
                f"{subject_id}: non-numeric suffix '{raw_suffix}' — "
                "using hash for sort order. Subject will still be processed."
            )
            num = hash(raw_suffix)

        subject_pairs.append((num, subject_path))
        print_success(f"Valid: {subject_id}")

    except Exception as e:
        print_error(f"Skipping {subject_id}: {e}")
        skipped.append(subject_id)

# =========================================================
# SUMMARY
# =========================================================

print("\n" + "=" * 60)
print_info("VALID SUBJECT SUMMARY")
print("=" * 60)
print(f"Valid subjects   : {len(subject_pairs)}")
print(f"Skipped subjects : {len(skipped)}")

if len(subject_pairs) == 0:
    raise RuntimeError("No valid subjects found. Check paths and preprocessing outputs.")

# =========================================================
# SORT + SPLIT
#
# Set VAL_SUBJECTS explicitly to pin specific subjects to
# validation — makes the split stable and intentional.
# Leave empty to fall back to automatic last-N behaviour.
#
# Example: VAL_SUBJECTS = {"sub-109", "sub-108"}
# =========================================================

VAL_SUBJECTS = set()   # <-- fill in to override automatic split

subject_pairs.sort(key=lambda x: x[0])

if VAL_SUBJECTS:
    val_subjects = VAL_SUBJECTS
    print_info(f"Using explicit VAL_SUBJECTS: {sorted(val_subjects)}")
else:
    val_n = max(1, int(len(subject_pairs) * VAL_PERCENT))
    val_subjects = set(
        os.path.basename(s) for _, s in subject_pairs[-val_n:]
    )
    print_warning(
        f"Auto val split: always picks the same {val_n} highest-numbered "
        "subject(s). Set VAL_SUBJECTS explicitly for an intentional split."
    )

val_n = len(val_subjects)

print("\n" + "=" * 60)
print_info("DATA SPLIT")
print("=" * 60)
print(f"Validation subjects : {val_n}")
print(f"Training subjects   : {len(subject_pairs) - val_n}")

# =========================================================
# PROCESS
# =========================================================

train_total        = 0
val_total          = 0
failed             = []
zero_mask_subjects = []

print("\n" + "=" * 60)
print_info("STARTING EXTRACTION")
print("=" * 60)

for _, subject_path in subject_pairs:

    subject_id = "UNKNOWN"

    try:
        subject_id = os.path.basename(subject_path)
        mask_id    = strip_sub_prefix(subject_id)

        prep_dir   = os.path.join(subject_path, "preprocessed")

        t1_path    = os.path.join(prep_dir, f"{subject_id}_T1w_preprocessed.nii.gz")
        flair_path = os.path.join(prep_dir, f"{subject_id}_FLAIR_preprocessed.nii.gz")
        mask_path  = os.path.join(prep_dir, "masks", f"{mask_id}_mask_in_T1preproc.nii.gz")

        print("\n" + "-" * 50)
        print_info(f"Loading {subject_id}")

        t1    = nib.load(t1_path).get_fdata().astype(np.float32)
        flair = nib.load(flair_path).get_fdata().astype(np.float32)
        mask  = nib.load(mask_path).get_fdata().astype(np.uint8)

        # =====================================================
        # SHAPE CHECK
        # =====================================================

        if not (t1.shape == flair.shape == mask.shape):
            raise RuntimeError(
                f"Shape mismatch:\n"
                f"T1    : {t1.shape}\n"
                f"FLAIR : {flair.shape}\n"
                f"MASK  : {mask.shape}"
            )

        if mask.sum() == 0:
            print_warning(
                f"{subject_id}: mask volume is entirely empty. "
                "Slices will be saved but contain no lesion labels."
            )

        split = "val" if subject_id in val_subjects else "train"

        n_slices, n_mask_slices = volume_to_slices(
            t1, flair, mask,
            subject_id, split, OUTPUT_DIR,
            min_brain=MIN_BRAIN_PERCENT
        )

        if n_mask_slices == 0:
            print_warning(
                f"{subject_id}: 0 mask-positive slices saved. "
                "This subject adds no lesion signal to the dataset."
            )
            zero_mask_subjects.append(subject_id)

        print_success(
            f"{subject_id} ({split}) "
            f"→ {n_slices} slices "
            f"({n_mask_slices} with mask)"
        )

        if split == "train":
            train_total += n_slices
        else:
            val_total += n_slices

    except Exception as e:
        print_error(f"Failed on {subject_id}: {e}")
        traceback.print_exc()
        failed.append(subject_id)

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 60)
print_info("SLICE EXTRACTION COMPLETE")
print("=" * 60)
print(f"Train slices : {train_total}")
print(f"Val slices   : {val_total}")
print(f"Failed cases : {len(failed)}")

if failed:
    print_error("Failed subjects:")
    for f in failed:
        print_error(f"  {f}")

if zero_mask_subjects:
    print_warning(
        f"\n{len(zero_mask_subjects)} subject(s) had zero mask-positive slices:"
    )
    for s in zero_mask_subjects:
        print_warning(f"  {s}")

print("=" * 60 + "\n")
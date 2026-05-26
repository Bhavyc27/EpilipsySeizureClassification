# =========================================================
# verify_masks_and_modalities.py
# =========================================================
# PURPOSE
# ---------------------------------------------------------
# 1. Display mask overlays on T1 and FLAIR
# 2. Check voxel size consistency
# 3. Check image dimensions consistency
# 4. Save QC preview images
# 5. Print detailed mismatch reports
# =========================================================

import os
import glob

import nibabel as nib
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# =========================================================
# CONFIG
# =========================================================

DATASET_DIR = "/Users/bhavychawla/Downloads/ds005602"

SAVE_DIR = "/Users/bhavychawla/mask_qc"

os.makedirs(SAVE_DIR, exist_ok=True)

# =========================================================
# COLORS
# =========================================================

RED = "\033[91m"
GREEN = "\033[92m"
CYAN = "\033[96m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
RESET = "\033[0m"

def print_error(msg):
    print(f"{RED}{BOLD}{msg}{RESET}")

def print_success(msg):
    print(f"{GREEN}{msg}{RESET}")

def print_info(msg):
    print(f"{CYAN}{msg}{RESET}")

def print_warn(msg):
    print(f"{YELLOW}{msg}{RESET}")

# =========================================================
# NORMALIZATION
# =========================================================

def normalize(img):

    img = img.astype(np.float32)

    if np.any(img > 0):

        p2, p98 = np.percentile(
            img[img > 0],
            [2, 98]
        )

        img = np.clip(
            (img - p2) / (p98 - p2 + 1e-8),
            0,
            1
        )

    return img

# =========================================================
# QC PREVIEW
# =========================================================

def save_overlay_preview(
    bg,
    mask,
    out_path,
    title
):

    coords = np.array(np.where(mask > 0))

    if coords.shape[1] == 0:

        print_warn(
            f"Empty mask -> {title}"
        )

        return

    cx, cy, cz = coords.mean(axis=1).astype(int)

    bg = normalize(bg)

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(15, 10)
    )

    views = [

        (
            "Axial",
            bg[:, :, cz].T,
            mask[:, :, cz].T
        ),

        (
            "Coronal",
            bg[:, cy, :].T,
            mask[:, cy, :].T
        ),

        (
            "Sagittal",
            bg[cx, :, :].T,
            mask[cx, :, :].T
        ),
    ]

    # =====================================================
    # IMAGE ONLY
    # =====================================================

    for i, (name, bg_sl, _) in enumerate(views):

        axes[0, i].imshow(
            bg_sl,
            cmap="gray",
            origin="lower"
        )

        axes[0, i].set_title(
            f"{name} MRI"
        )

        axes[0, i].axis("off")

    # =====================================================
    # OVERLAY
    # =====================================================

    for i, (name, bg_sl, mask_sl) in enumerate(views):

        axes[1, i].imshow(
            bg_sl,
            cmap="gray",
            origin="lower"
        )

        axes[1, i].imshow(
            mask_sl,
            cmap="Reds",
            alpha=0.5,
            origin="lower"
        )

        axes[1, i].set_title(
            f"{name} Overlay"
        )

        axes[1, i].axis("off")

    fig.suptitle(title)

    plt.tight_layout()

    fig.savefig(
        out_path,
        dpi=150
    )

    plt.close(fig)

# =========================================================
# CHECKS
# =========================================================

def voxel_size(img):

    return tuple(
        round(v, 3)
        for v in img.header.get_zooms()[:3]
    )

def dimensions(img):

    return img.shape[:3]

# =========================================================
# SUBJECTS
# =========================================================

subjects = sorted(

    glob.glob(
        os.path.join(DATASET_DIR, "sub-*")
    )
)

print("\n" + "=" * 70)

print_info(
    f"Found {len(subjects)} subjects"
)

print("=" * 70)

# =========================================================
# PROCESS
# =========================================================

checked = 0
skipped = 0

for subject_path in subjects:

    subject_id = os.path.basename(subject_path)

    print("\n" + "=" * 70)
    print_info(f"SUBJECT: {subject_id}")
    print("=" * 70)

    prep_dir = os.path.join(
        subject_path,
        "preprocessed"
    )

    mask_dir = os.path.join(
        prep_dir,
        "masks"
    )

    t1_path = os.path.join(
        prep_dir,
        f"{subject_id}_T1w_preprocessed.nii.gz"
    )

    flair_path = os.path.join(
        prep_dir,
        f"{subject_id}_FLAIR_preprocessed.nii.gz"
    )

    mask_t1_path = os.path.join(
        mask_dir,
        f"{subject_id.replace('sub-', '')}_mask_in_T1preproc.nii.gz"
    )

    mask_flair_path = os.path.join(
        mask_dir,
        f"{subject_id.replace('sub-', '')}_mask_in_FLAIR.nii.gz"
    )

    # =====================================================
    # CHECK REQUIRED FILES
    # =====================================================

    missing = []

    if not os.path.exists(t1_path):
        missing.append("T1")

    if not os.path.exists(mask_t1_path):
        missing.append("T1_MASK")

    if len(missing) > 0:

        print_warn(
            f"Skipping -> missing: "
            f"{', '.join(missing)}"
        )

        skipped += 1

        continue

    # =====================================================
    # LOAD T1 + MASK
    # =====================================================

    t1_img = nib.load(t1_path)

    t1_data = t1_img.get_fdata()

    mask_t1_img = nib.load(mask_t1_path)

    mask_t1_data = (
        mask_t1_img.get_fdata() > 0
    ).astype(np.uint8)

    # =====================================================
    # T1 CHECKS
    # =====================================================

    t1_vox = voxel_size(t1_img)

    mask_t1_vox = voxel_size(mask_t1_img)

    t1_dim = dimensions(t1_img)

    mask_t1_dim = dimensions(mask_t1_img)

    print_info("\nT1 CHECK")

    print(f"T1 voxel size       : {t1_vox}")
    print(f"Mask voxel size     : {mask_t1_vox}")

    print(f"T1 dimensions       : {t1_dim}")
    print(f"Mask dimensions     : {mask_t1_dim}")

    if t1_vox == mask_t1_vox:

        print_success(
            "Voxel size MATCH"
        )

    else:

        print_error(
            "Voxel size MISMATCH"
        )

    if t1_dim == mask_t1_dim:

        print_success(
            "Dimensions MATCH"
        )

    else:

        print_error(
            "Dimensions MISMATCH"
        )

    # =====================================================
    # SAVE T1 QC
    # =====================================================

    save_overlay_preview(

        t1_data,

        mask_t1_data,

        os.path.join(
            SAVE_DIR,
            f"{subject_id}_T1_QC.png"
        ),

        f"{subject_id} T1"
    )

    print_success(
        "Saved T1 QC preview"
    )

    # =====================================================
    # OPTIONAL FLAIR
    # =====================================================

    if (
        os.path.exists(flair_path)
        and os.path.exists(mask_flair_path)
    ):

        flair_img = nib.load(flair_path)

        flair_data = flair_img.get_fdata()

        mask_flair_img = nib.load(
            mask_flair_path
        )

        mask_flair_data = (
            mask_flair_img.get_fdata() > 0
        ).astype(np.uint8)

        flair_vox = voxel_size(
            flair_img
        )

        mask_flair_vox = voxel_size(
            mask_flair_img
        )

        flair_dim = dimensions(
            flair_img
        )

        mask_flair_dim = dimensions(
            mask_flair_img
        )

        print_info("\nFLAIR CHECK")

        print(
            f"FLAIR voxel size    : "
            f"{flair_vox}"
        )

        print(
            f"Mask voxel size     : "
            f"{mask_flair_vox}"
        )

        print(
            f"FLAIR dimensions    : "
            f"{flair_dim}"
        )

        print(
            f"Mask dimensions     : "
            f"{mask_flair_dim}"
        )

        if flair_vox == mask_flair_vox:

            print_success(
                "Voxel size MATCH"
            )

        else:

            print_error(
                "Voxel size MISMATCH"
            )

        if flair_dim == mask_flair_dim:

            print_success(
                "Dimensions MATCH"
            )

        else:

            print_error(
                "Dimensions MISMATCH"
            )

        # =================================================
        # SAVE FLAIR QC
        # =================================================

        save_overlay_preview(

            flair_data,

            mask_flair_data,

            os.path.join(
                SAVE_DIR,
                f"{subject_id}_FLAIR_QC.png"
            ),

            f"{subject_id} FLAIR"
        )

        print_success(
            "Saved FLAIR QC preview"
        )

    else:

        print_warn(
            "\nFLAIR or FLAIR mask missing"
        )

    checked += 1

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 70)

print_info("QC COMPLETE")

print("=" * 70)

print_success(
    f"Checked subjects : {checked}"
)

print_warn(
    f"Skipped subjects : {skipped}"
)

print_success(
    f"QC images saved in:\n{SAVE_DIR}"
)

print("=" * 70)
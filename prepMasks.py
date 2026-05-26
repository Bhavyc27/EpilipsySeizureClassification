# =========================================================
# prepMasks.py
# FINAL ROBUST VERSION
# =========================================================

import os
import glob
import csv

import nibabel as nib
import numpy as np
import ants

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy import ndimage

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

def print_warning(msg):
    print(f"{BOLD}WARNING: {msg}{RESET}", flush=True)

# =========================================================
# CONFIG
# =========================================================

MASKS_DIR = "/Users/bhavychawla/Downloads/masks"

DATASET_DIR = "/Users/bhavychawla/Downloads/ds005602"

AAL3_NII = (
    "/Users/bhavychawla/atlases/"
    "AAL3/AAL3v1_1mm.nii.gz"
)

AAL3_TXT = (
    "/Users/bhavychawla/atlases/"
    "AAL3/AAL3v1_1mm.nii.txt"
)

MNI_TEMPLATE = (
    "/Users/bhavychawla/atlases/"
    "MNI152_T1_1mm_brain.nii.gz"
)

# =========================================================
# UTILITIES
# =========================================================

def binarize_mask(data):
    return (data > 0).astype(np.uint8)

# =========================================================

def largest_connected_component(mask):
    labeled, n = ndimage.label(mask)

    if n == 0:
        return mask

    sizes = ndimage.sum(mask, labeled, range(1, n + 1))
    largest = np.argmax(sizes) + 1

    return (labeled == largest).astype(np.uint8)

# =========================================================

def compute_mask_stats(mask_data, affine):
    coords = np.array(np.where(mask_data > 0))

    if coords.shape[1] == 0:
        return None

    voxel_dims = np.sqrt(np.sum(affine[:3, :3] ** 2, axis=0))
    voxel_vol = np.prod(voxel_dims)
    voxel_count = int(mask_data.sum())
    volume_mm3 = voxel_count * voxel_vol
    centroid_vox = coords.mean(axis=1)
    centroid_world = affine[:3, :3] @ centroid_vox + affine[:3, 3]

    hemisphere = "Left" if centroid_world[0] < 0 else "Right"

    return {
        "voxels": voxel_count,
        "volume_cm3": round(volume_mm3 / 1000.0, 3),
        "hemisphere": hemisphere,
    }

# =========================================================

def print_stats(stats, title):
    if stats is None:
        return

    print_info(f"\n=== {title} ===")
    print(f"Voxels      : {stats['voxels']}")
    print(f"Volume cm3  : {stats['volume_cm3']}")
    print(f"Hemisphere  : {stats['hemisphere']}")

# =========================================================

def print_voxel_size(name, nib_img):
    vox = nib_img.header.get_zooms()[:3]
    print_info(
        f"{name} voxel size: "
        f"{vox[0]:.3f} x {vox[1]:.3f} x {vox[2]:.3f} mm"
    )

# =========================================================

def save_preview(mask, bg, out_path, title):
    coords = np.array(np.where(mask > 0))

    if coords.shape[1] == 0:
        return

    cx, cy, cz = coords.mean(axis=1).astype(int)

    bg = bg.astype(np.float32)

    if np.any(bg > 0):
        p2, p98 = np.percentile(bg[bg > 0], [2, 98])
        bg = np.clip((bg - p2) / (p98 - p2 + 1e-8), 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    slices = [
        ("Axial",    bg[:, :, cz].T, mask[:, :, cz].T),
        ("Coronal",  bg[:, cy, :].T, mask[:, cy, :].T),
        ("Sagittal", bg[cx, :, :].T, mask[cx, :, :].T),
    ]

    for ax, (label, bg_sl, mask_sl) in zip(axes, slices):
        ax.imshow(bg_sl, cmap="gray", origin="lower")
        ax.imshow(mask_sl, cmap="Reds", alpha=0.5, origin="lower")
        ax.set_title(label)
        ax.axis("off")

    fig.suptitle(title)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

# =========================================================
# LOAD AAL3 LABELS
# FIX: standard AAL .txt has index as FIRST column, not last
# =========================================================

def load_aal3_labels(path):
    labels = {}

    if not os.path.exists(path):
        print_error(f"AAL3 TXT missing:\n{path}")
        return labels

    with open(path, "r") as f:
        for line in f:
            parts = line.strip().split()

            if len(parts) < 2:
                continue

            try:
                # Standard AAL3 format: <index> <name> [optional extra cols]
                # Index is the FIRST column
                idx = int(parts[0])
                name = " ".join(parts[1:])
                labels[idx] = name
            except ValueError:
                # Header line or malformed — skip silently
                pass

    return labels

# =========================================================

atlas_labels = load_aal3_labels(AAL3_TXT)

print_success(f"AAL3 atlas loaded: {len(atlas_labels)} regions")

# =========================================================
# SUBJECTS
# =========================================================

orig_masks = sorted(
    glob.glob(os.path.join(MASKS_DIR, "*", "*_MaskInOrig.nii.gz"))
)

print("\n" + "=" * 60)
print_info(f"Found {len(orig_masks)} subject mask(s)")
print("=" * 60)

summary_rows = []
failed = []

# =========================================================
# MAIN LOOP
# =========================================================

for orig_mask_path in orig_masks:

    subject_id = "UNKNOWN"

    try:

        fname    = os.path.basename(orig_mask_path)
        mask_id  = fname.replace("_MaskInOrig.nii.gz", "")
        subject_id = f"sub-{mask_id}"

        print("\n" + "=" * 60)
        print(f"Subject : {subject_id}")
        print("=" * 60)

        # =====================================================
        # DIRECTORIES
        # =====================================================

        preproc_dir  = os.path.join(DATASET_DIR, subject_id, "preprocessed")
        mask_out_dir = os.path.join(preproc_dir, "masks")
        os.makedirs(mask_out_dir, exist_ok=True)

        # =====================================================
        # FILE PATHS
        # =====================================================

        t1_path = os.path.join(
            preproc_dir,
            f"{subject_id}_T1w_preprocessed.nii.gz"
        )

        flair_path = os.path.join(
            preproc_dir,
            f"{subject_id}_FLAIR_preprocessed.nii.gz"
        )

        raw_mask_path = os.path.join(
            MASKS_DIR,
            mask_id,
            f"{mask_id}_MaskInRawData.nii.gz"
        )

        # =====================================================
        # CHECK FILES
        # =====================================================

        missing = []

        if not os.path.exists(t1_path):
            missing.append("T1")

        if not os.path.exists(raw_mask_path):
            missing.append("RAW_MASK")

        if len(missing) > 0:
            print_info(f"Skipping {subject_id}")
            print_info(f"Missing: {', '.join(missing)}")
            continue

        flair_exists = os.path.exists(flair_path)

        if not flair_exists:
            print_info("FLAIR missing -> FLAIR alignment skipped")

        # =====================================================
        # LOAD RAW MASK
        # =====================================================

        print("\n[1/6] Loading raw mask")

        raw_img  = nib.load(raw_mask_path)
        print_voxel_size("Raw mask", raw_img)

        raw_data  = raw_img.get_fdata()
        raw_clean = largest_connected_component(binarize_mask(raw_data))

        if raw_clean.sum() == 0:
            print_info("Empty raw mask -> skipping")
            continue

        stats = compute_mask_stats(raw_clean, raw_img.affine)
        print_stats(stats, "Raw Mask")

        # =====================================================
        # LOAD T1
        # =====================================================

        print("\n[2/6] Loading T1")

        t1_nib = nib.load(t1_path)
        print_voxel_size("T1", t1_nib)

        t1_ants = ants.image_read(t1_path)

        # =====================================================
        # ALIGN MASK -> T1
        # =====================================================

        print("\n[3/6] Resampling mask -> T1")

        raw_mask_ants = ants.image_read(raw_mask_path)

        mask_t1 = ants.resample_image_to_target(
            raw_mask_ants,
            t1_ants,
            interp_type="nearestNeighbor"
        )

        mask_t1_data = (mask_t1.numpy() > 0).astype(np.uint8)

        print("Resampled mask voxels:", int(mask_t1_data.sum()))

        if mask_t1_data.sum() == 0:
            print_info("Mask empty after resampling -> skipping")
            continue

        # =====================================================
        # SAVE T1 MASK
        # =====================================================

        mask_t1_path = os.path.join(
            mask_out_dir,
            f"{mask_id}_mask_in_T1preproc.nii.gz"
        )

        ants.image_write(mask_t1, mask_t1_path)
        print_success(f"Saved -> {os.path.basename(mask_t1_path)}")

        mask_t1_nib = nib.load(mask_t1_path)
        print_voxel_size("T1 mask", mask_t1_nib)

        # =====================================================
        # SAVE T1 QC
        # =====================================================

        save_preview(
            mask_t1_data,
            t1_nib.get_fdata(),
            os.path.join(mask_out_dir, f"{mask_id}_mask_T1_preview.png"),
            f"{subject_id} T1"
        )

        # =====================================================
        # REGISTER T1 -> MNI
        # FIX: use SyN (deformable) instead of Rigid for
        #      proper MNI normalization of lesion masks
        # =====================================================

        print("\n[4/6] Registering T1 -> MNI (SyN)")

        mni_ants = ants.image_read(MNI_TEMPLATE)

        registration_failed = False

        try:
            reg = ants.registration(
                fixed=mni_ants,
                moving=t1_ants,
                type_of_transform="SyN",
                verbose=False
            )
            transform_list = reg["fwdtransforms"]
            print_success("SyN registration complete.")

        except Exception as e:
            # FIX: Explicitly warn — do NOT silently use identity
            print_warning(
                f"SyN registration failed: {e}\n"
                "  Falling back to Affine. "
                "MNI mask may be less accurate — inspect QC image."
            )
            registration_failed = True

            try:
                reg = ants.registration(
                    fixed=mni_ants,
                    moving=t1_ants,
                    type_of_transform="Affine",
                    verbose=False
                )
                transform_list = reg["fwdtransforms"]
                print_warning("Affine fallback succeeded.")

            except Exception as e2:
                print_error(
                    f"Affine fallback also failed: {e2}\n"
                    "  Skipping MNI step for this subject entirely."
                )
                transform_list = None

        # =====================================================
        # APPLY TO MASK
        # =====================================================

        if transform_list is not None:

            print("\n[5/6] Applying MNI transform")

            mask_mni = ants.apply_transforms(
                fixed=mni_ants,
                moving=mask_t1,
                transformlist=transform_list,
                interpolator="nearestNeighbor"
            )

            mask_mni_data = (mask_mni.numpy() > 0).astype(np.uint8)

            print("MNI mask voxels:", int(mask_mni_data.sum()))

            if mask_mni_data.sum() == 0:
                print_warning(
                    "MNI mask is empty after transform — "
                    "registration may have failed silently. "
                    "Check QC image."
                )

            mask_mni_path = os.path.join(
                mask_out_dir,
                f"{mask_id}_mask_in_MNI.nii.gz"
            )

            # Tag filename if we fell back from SyN
            if registration_failed:
                mask_mni_path = mask_mni_path.replace(
                    "_mask_in_MNI.nii.gz",
                    "_mask_in_MNI_affine_fallback.nii.gz"
                )

            ants.image_write(mask_mni, mask_mni_path)
            print_success(f"Saved -> {os.path.basename(mask_mni_path)}")

            save_preview(
                mask_mni_data,
                mni_ants.numpy(),
                os.path.join(mask_out_dir, f"{mask_id}_mask_MNI_preview.png"),
                f"{subject_id} MNI"
            )

        else:
            print_warning(
                f"[5/6] Skipped MNI transform for {subject_id} "
                "(all registration attempts failed)."
            )

        # =====================================================
        # OPTIONAL FLAIR
        # =====================================================

        if flair_exists:

            print("\n[6/6] Resampling mask -> FLAIR")

            flair_nib = nib.load(flair_path)
            print_voxel_size("FLAIR", flair_nib)

            flair_ants = ants.image_read(flair_path)

            mask_flair = ants.resample_image_to_target(
                mask_t1,
                flair_ants,
                interp_type="nearestNeighbor"
            )

            flair_data = (mask_flair.numpy() > 0).astype(np.uint8)
            print("FLAIR mask voxels:", int(flair_data.sum()))

            if flair_data.sum() > 0:
                flair_out = os.path.join(
                    mask_out_dir,
                    f"{mask_id}_mask_in_FLAIR.nii.gz"
                )

                ants.image_write(mask_flair, flair_out)
                print_success(f"Saved -> {os.path.basename(flair_out)}")

            else:
                print_warning(
                    "FLAIR mask is empty after resampling — skipping save."
                )

        # =====================================================
        # SUMMARY
        # =====================================================

        summary_rows.append({
            "subject_id":  subject_id,
            "voxels":      stats["voxels"],
            "volume_cm3":  stats["volume_cm3"],
            "hemisphere":  stats["hemisphere"],
        })

        print_success(f"\n✓ Done: {subject_id}")

    except Exception as e:
        print_info(f"Skipping {subject_id}")
        print_info(f"Reason: {e}")
        failed.append((subject_id, str(e)))

# =========================================================
# SAVE CSV
# =========================================================

if len(summary_rows) > 0:

    csv_path = os.path.join(DATASET_DIR, "resection_mask_summary.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    print_success(f"\nSummary CSV -> {csv_path}")

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 60)
print_info("PROCESSING COMPLETE")
print("=" * 60)
print(f"Total subjects : {len(orig_masks)}")
print_success(f"Succeeded      : {len(orig_masks) - len(failed)}")
print_info(f"Skipped/Failed : {len(failed)}")

if len(failed) > 0:
    print("\nSkipped subjects:")
    for sid, reason in failed:
        print_info(f"{sid} -> {reason}")

print("=" * 60)
import os
import glob
import shutil
import subprocess
import sys

import nibabel as nib
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — saves PNG, no display needed
import matplotlib.pyplot as plt
import ants

# =========================================================
# ANSI COLOR CODES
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

# =========================================================
# CONFIGURATION
# =========================================================

dataset_dir     = "/Users/bhavychawla/Downloads/ds005602"
FREESURFER_HOME = "/Applications/freesurfer"
SUBJECTS_DIR    = "/Users/bhavychawla/freesurfer_subjects"

os.makedirs(SUBJECTS_DIR, exist_ok=True)

# =========================================================
# CHECKPOINT HELPERS
# =========================================================

def checkpoint_path(output_dir, step_name):
    return os.path.join(output_dir, f".done_{step_name}")

def is_done(output_dir, step_name):
    return os.path.exists(checkpoint_path(output_dir, step_name))

def mark_done(output_dir, step_name):
    open(checkpoint_path(output_dir, step_name), "w").close()

def is_fully_preprocessed(output_dir, subject_id):
    t1_final    = os.path.join(output_dir, f"{subject_id}_T1w_preprocessed.nii.gz")
    flair_final = os.path.join(output_dir, f"{subject_id}_FLAIR_preprocessed.nii.gz")
    return os.path.exists(t1_final) and os.path.exists(flair_final)

# =========================================================
# SUBPROCESS HELPER — live output + log file for errors
# =========================================================

def run_command(cmd, log_path):
    """
    Run a shell command via bash.
    - Streams stdout/stderr live to the terminal so you can see progress.
    - Also writes everything to log_path for post-mortem inspection.
    - Raises RuntimeError if the command exits non-zero.
    """
    with open(log_path, "w") as log_fh:
        process = subprocess.Popen(
            cmd,
            shell=True,
            executable="/bin/bash",
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,   # merge stderr into stdout
            text=True,
            bufsize=1                   # line-buffered
        )

        for line in process.stdout:
            sys.stdout.write(line)      # live terminal output
            sys.stdout.flush()
            log_fh.write(line)          # also write to log

        process.wait()

    if process.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {process.returncode}). "
            f"Full log: {log_path}"
        )

# =========================================================
# Z-SCORE NORMALIZATION
# =========================================================

def zscore_normalize(input_path, output_path):
    img  = nib.load(input_path)
    data = img.get_fdata()
    mask = data > 0

    if np.sum(mask) == 0:
        raise ValueError("Brain mask is empty — no non-zero voxels found.")

    mean = data[mask].mean()
    std  = data[mask].std()
    if std == 0:
        std = 1

    normalized       = np.zeros_like(data)
    normalized[mask] = (data[mask] - mean) / std

    nib.save(nib.Nifti1Image(normalized, img.affine, img.header), output_path)
    return normalized

# =========================================================
# FLAIR SKULL STRIPPING via ANTs registration to T1 mask
# =========================================================

def strip_flair(flair_path, t1_brain_path, output_dir, subject_id):
    """
    Co-register FLAIR to skull-stripped T1, then apply the T1 brain mask
    to strip the FLAIR skull in the same step.

    Returns:
        flair_brain_path  — skull-stripped FLAIR in T1 space (NIfTI)
        flair_reg_path    — FLAIR registered to T1 (before masking, for QC)
    """
    flair_brain_path = os.path.join(output_dir, f"{subject_id}_FLAIR_brain.nii.gz")
    flair_reg_path   = os.path.join(output_dir, f"{subject_id}_FLAIR_reg2T1.nii.gz")

    # Load images as ANTs objects
    fixed  = ants.image_read(t1_brain_path)   # T1 brain (skull-stripped)
    moving = ants.image_read(flair_path)       # raw FLAIR

    # Rigid registration: FLAIR → T1 space
    print("    Registering FLAIR → T1 (rigid)...")
    reg = ants.registration(
        fixed   = fixed,
        moving  = moving,
        type_of_transform = "Rigid",
    )

    # Warped FLAIR is already in T1 voxel space
    flair_warped = reg["warpedmovout"]
    ants.image_write(flair_warped, flair_reg_path)

    # Build a binary brain mask from the skull-stripped T1 (non-zero voxels)
    t1_data  = fixed.numpy()
    mask_arr = (t1_data > 0).astype(np.float32)
    t1_mask  = ants.from_numpy(
        mask_arr,
        origin    = fixed.origin,
        spacing   = fixed.spacing,
        direction = fixed.direction,
    )

    # Apply mask to registered FLAIR
    flair_brain_ants = ants.mask_image(flair_warped, t1_mask)
    ants.image_write(flair_brain_ants, flair_brain_path)

    return flair_brain_path, flair_reg_path

# =========================================================
# FIND SUBJECTS
# =========================================================

subjects = sorted(glob.glob(os.path.join(dataset_dir, "sub-*")))

print(f"\n{'='*51}")
print_info(f"Found {len(subjects)} subjects")
print(f"{'='*51}")

failed_subjects = []

# =========================================================
# PROCESS SUBJECTS
# =========================================================

for subject_path in subjects:

    subject_id = os.path.basename(subject_path)
    output_dir = os.path.join(subject_path, "preprocessed")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*51}")
    print(f"Processing {subject_id}")
    print(f"{'='*51}", flush=True)

    # ----------------------------------------------------------
    # CHECKPOINT: skip fully preprocessed subjects entirely
    # ----------------------------------------------------------
    if is_fully_preprocessed(output_dir, subject_id):
        print_success(f"[SKIP] {subject_id} already fully preprocessed.")
        continue

    # ----------------------------------------------------------
    # VALIDATE INPUT FILES
    # ----------------------------------------------------------
    anat_dir = os.path.join(subject_path, "anat")

    if not os.path.exists(anat_dir):
        print_error(f"No anat/ folder found for {subject_id}. Skipping.")
        failed_subjects.append((subject_id, "Missing anat/ folder"))
        continue

    t1_files    = sorted(glob.glob(os.path.join(anat_dir, "*T1w.nii.gz")))
    flair_files = sorted(glob.glob(os.path.join(anat_dir, "*FLAIR.nii.gz")))

    if not t1_files:
        print_error(f"No T1w file found for {subject_id}. Skipping.")
        failed_subjects.append((subject_id, "Missing T1w file"))
        continue

    if not flair_files:
        print_error(f"No FLAIR file found for {subject_id}. Skipping.")
        failed_subjects.append((subject_id, "Missing FLAIR file"))
        continue

    t1_path    = t1_files[0]
    flair_path = flair_files[0]

    print(f"\nT1 File    : {os.path.basename(t1_path)}")
    print(f"FLAIR File : {os.path.basename(flair_path)}", flush=True)

    try:

        # =================================================
        # STEP 1 — LOAD MRI
        # =================================================

        if not is_done(output_dir, "load"):
            print("\n[1/9] Loading MRI scans...")

            t1_img    = nib.load(t1_path)
            flair_img = nib.load(flair_path)

            print("  T1 Shape    :", t1_img.get_fdata().shape)
            print("  FLAIR Shape :", flair_img.get_fdata().shape)

            mark_done(output_dir, "load")
            print_success("  Step 1 done.")
        else:
            print("[1/9] Load — already done, skipping.")

        # =================================================
        # STEP 2 — FREESURFER SKULL STRIPPING (T1)
        # =================================================

        fs_subject_dir    = os.path.join(SUBJECTS_DIR, subject_id)
        fs_brainmask_path = os.path.join(fs_subject_dir, "mri", "brainmask.mgz")

        if not is_done(output_dir, "freesurfer"):
            print("\n[2/9] Running FreeSurfer Skull Stripping (T1)...")
            print("      (live output shown below — this takes ~8 min per subject)")

            # Remove stale partial FreeSurfer folder
            if os.path.exists(fs_subject_dir):
                print("  Removing existing (incomplete) FreeSurfer folder...")
                shutil.rmtree(fs_subject_dir)

            fs_log = os.path.join(output_dir, f"{subject_id}_freesurfer.log")

            recon_cmd = (
                f'export FREESURFER_HOME="{FREESURFER_HOME}" && '
                f'export SUBJECTS_DIR="{SUBJECTS_DIR}" && '
                f'source "$FREESURFER_HOME/SetUpFreeSurfer.sh" && '
                f'recon-all -subject {subject_id} -i "{t1_path}" -autorecon1'
            )

            run_command(recon_cmd, fs_log)

            if not os.path.exists(fs_brainmask_path):
                raise FileNotFoundError(
                    f"brainmask.mgz missing at {fs_brainmask_path} after "
                    f"recon-all. Check log: {fs_log}"
                )

            mark_done(output_dir, "freesurfer")
            print_success("  Step 2 done.")
        else:
            print("[2/9] FreeSurfer — already done, skipping.")

            if not os.path.exists(fs_brainmask_path):
                raise FileNotFoundError(
                    f"Checkpoint says FreeSurfer is done but brainmask.mgz "
                    f"is missing at {fs_brainmask_path}. "
                    "Delete .done_freesurfer and rerun."
                )

        # =================================================
        # STEP 3 — CONVERT brainmask.mgz → NIfTI (T1)
        # =================================================

        t1_brain_path = os.path.join(
            output_dir, f"{subject_id}_T1w_brain.nii.gz"
        )

        if not is_done(output_dir, "convert"):
            print("\n[3/9] Converting T1 brainmask.mgz → NIfTI...")

            conv_log = os.path.join(output_dir, f"{subject_id}_convert.log")
            conv_cmd = (
                f'export FREESURFER_HOME="{FREESURFER_HOME}" && '
                f'export SUBJECTS_DIR="{SUBJECTS_DIR}" && '
                f'source "$FREESURFER_HOME/SetUpFreeSurfer.sh" && '
                f'mri_convert "{fs_brainmask_path}" "{t1_brain_path}"'
            )

            run_command(conv_cmd, conv_log)

            if not os.path.exists(t1_brain_path):
                raise FileNotFoundError(
                    f"Expected {t1_brain_path} after mri_convert. "
                    f"Check log: {conv_log}"
                )

            mark_done(output_dir, "convert")
            print_success("  Step 3 done.")
        else:
            print("[3/9] Convert — already done, skipping.")

        # =================================================
        # STEP 4 — N4 BIAS FIELD CORRECTION (T1)
        # =================================================

        t1_n4_path = os.path.join(output_dir, f"{subject_id}_T1w_n4.nii.gz")

        if not is_done(output_dir, "n4_t1"):
            print("\n[4/9] Running N4 Bias Field Correction (T1)...")

            if not os.path.exists(t1_brain_path):
                raise FileNotFoundError(
                    f"N4 input missing: {t1_brain_path}. "
                    "Delete .done_convert and rerun."
                )

            t1_brain = ants.image_read(t1_brain_path)
            t1_n4    = ants.n4_bias_field_correction(t1_brain)
            ants.image_write(t1_n4, t1_n4_path)

            if not os.path.exists(t1_n4_path):
                raise FileNotFoundError(
                    f"N4 output missing at {t1_n4_path} after correction."
                )

            mark_done(output_dir, "n4_t1")
            print_success("  Step 4 done.")
        else:
            print("[4/9] N4 Bias Correction (T1) — already done, skipping.")

        # =================================================
        # STEP 5 — Z-SCORE NORMALIZATION (T1)
        # =================================================

        t1_final_path = os.path.join(
            output_dir, f"{subject_id}_T1w_preprocessed.nii.gz"
        )

        if not is_done(output_dir, "normalize_t1"):
            print("\n[5/9] Running Z-score Normalization (T1)...")

            if not os.path.exists(t1_n4_path):
                raise FileNotFoundError(
                    f"Normalization input missing: {t1_n4_path}. "
                    "Delete .done_n4_t1 and rerun."
                )

            t1_normalized = zscore_normalize(t1_n4_path, t1_final_path)

            mark_done(output_dir, "normalize_t1")
            print_success("  Step 5 done.")
        else:
            print("[5/9] Normalization (T1) — already done, skipping.")
            t1_normalized = nib.load(t1_final_path).get_fdata()

        # =================================================
        # STEP 6 — FLAIR SKULL STRIPPING (register to T1)
        # =================================================

        flair_brain_path = os.path.join(
            output_dir, f"{subject_id}_FLAIR_brain.nii.gz"
        )

        if not is_done(output_dir, "flair_strip"):
            print("\n[6/9] Skull-stripping FLAIR (registering to T1 brain)...")

            if not os.path.exists(t1_brain_path):
                raise FileNotFoundError(
                    f"T1 brain required for FLAIR registration: {t1_brain_path}. "
                    "Delete .done_convert and rerun."
                )

            flair_brain_path, _ = strip_flair(
                flair_path, t1_brain_path, output_dir, subject_id
            )

            if not os.path.exists(flair_brain_path):
                raise FileNotFoundError(
                    f"FLAIR brain output missing at {flair_brain_path}."
                )

            mark_done(output_dir, "flair_strip")
            print_success("  Step 6 done.")
        else:
            print("[6/9] FLAIR skull stripping — already done, skipping.")

        # =================================================
        # STEP 7 — N4 BIAS FIELD CORRECTION (FLAIR)
        # =================================================

        flair_n4_path = os.path.join(
            output_dir, f"{subject_id}_FLAIR_n4.nii.gz"
        )

        if not is_done(output_dir, "n4_flair"):
            print("\n[7/9] Running N4 Bias Field Correction (FLAIR)...")

            if not os.path.exists(flair_brain_path):
                raise FileNotFoundError(
                    f"N4 input missing: {flair_brain_path}. "
                    "Delete .done_flair_strip and rerun."
                )

            flair_brain_ants = ants.image_read(flair_brain_path)
            flair_n4         = ants.n4_bias_field_correction(flair_brain_ants)
            ants.image_write(flair_n4, flair_n4_path)

            if not os.path.exists(flair_n4_path):
                raise FileNotFoundError(
                    f"FLAIR N4 output missing at {flair_n4_path}."
                )

            mark_done(output_dir, "n4_flair")
            print_success("  Step 7 done.")
        else:
            print("[7/9] N4 Bias Correction (FLAIR) — already done, skipping.")

        # =================================================
        # STEP 8 — Z-SCORE NORMALIZATION (FLAIR)
        # =================================================

        flair_final_path = os.path.join(
            output_dir, f"{subject_id}_FLAIR_preprocessed.nii.gz"
        )

        if not is_done(output_dir, "normalize_flair"):
            print("\n[8/9] Running Z-score Normalization (FLAIR)...")

            if not os.path.exists(flair_n4_path):
                raise FileNotFoundError(
                    f"Normalization input missing: {flair_n4_path}. "
                    "Delete .done_n4_flair and rerun."
                )

            flair_normalized = zscore_normalize(flair_n4_path, flair_final_path)

            mark_done(output_dir, "normalize_flair")
            print_success("  Step 8 done.")
        else:
            print("[8/9] Normalization (FLAIR) — already done, skipping.")
            flair_normalized = nib.load(flair_final_path).get_fdata()

        # =================================================
        # STEP 9 — SAVE PREVIEW PNGs (T1 + FLAIR side-by-side)
        # =================================================

        print("\n[9/9] Saving preview slices...")

        slice_idx    = t1_normalized.shape[2] // 2
        preview_path = os.path.join(output_dir, f"{subject_id}_preview.png")

        # Align FLAIR slice index (may differ in z-dim after registration)
        flair_slice_idx = flair_normalized.shape[2] // 2

        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        axes[0].imshow(t1_normalized[:, :, slice_idx].T, cmap="gray", origin="lower")
        axes[0].set_title(f"{subject_id} — T1 (preprocessed)")
        axes[0].axis("off")

        axes[1].imshow(flair_normalized[:, :, flair_slice_idx].T, cmap="gray", origin="lower")
        axes[1].set_title(f"{subject_id} — FLAIR (preprocessed)")
        axes[1].axis("off")

        fig.tight_layout()
        fig.savefig(preview_path, dpi=100)
        plt.close(fig)

        print_success(f"  Preview saved: {preview_path}")
        print_success(f"\nFinished processing {subject_id}")
        print_info(f"  Outputs:")
        print_info(f"    T1   → {os.path.basename(t1_final_path)}")
        print_info(f"    FLAIR → {os.path.basename(flair_final_path)}")

    except Exception as e:
        print_error(f"Failed on {subject_id}: {e}")
        failed_subjects.append((subject_id, str(e)))
        continue

# =========================================================
# SUMMARY
# =========================================================

print(f"\n{'='*51}")
print_info("PREPROCESSING COMPLETE")
print(f"{'='*51}")
print(f"Total subjects : {len(subjects)}")
print_success(f"Succeeded      : {len(subjects) - len(failed_subjects)}")

if failed_subjects:
    print_error(f"Failed         : {len(failed_subjects)}")
    print(f"{RED}{'─'*51}{RESET}")
    for sid, reason in failed_subjects:
        print_error(f"  {sid}: {reason}")
else:
    print_success("All subjects preprocessed successfully.")

print(f"{'='*51}\n")
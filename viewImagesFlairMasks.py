# =========================================================
# view_mri_nosave.py
# PURE DISPLAY ONLY (NO SAVING)
# =========================================================

import os
import sys
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

# =========================================================
# CONFIG (EDIT THIS)
# =========================================================

subject_id  = "sub-220"   # folders are named sub-1, sub-2 ... not sub-001
DATASET_DIR = "/Users/bhavychawla/Downloads/ds005602"

# =========================================================
# PATHS
# FIX: use split("-", 1)[1] instead of replace("sub-", "")
# =========================================================

prep_dir = os.path.join(DATASET_DIR, subject_id, "preprocessed")
mask_id  = subject_id.split("-", 1)[1]

t1_path    = os.path.join(prep_dir, f"{subject_id}_T1w_preprocessed.nii.gz")
flair_path = os.path.join(prep_dir, f"{subject_id}_FLAIR_preprocessed.nii.gz")
mask_path  = os.path.join(prep_dir, "masks", f"{mask_id}_mask_in_T1preproc.nii.gz")

# =========================================================
# VALIDATE + LOAD
# FIX: check files exist and report clearly before crashing
# =========================================================

missing = []
if not os.path.exists(t1_path):    missing.append(f"T1   : {t1_path}")
if not os.path.exists(mask_path):  missing.append(f"MASK : {mask_path}")

if missing:
    print("ERROR — required file(s) not found:")
    for m in missing:
        print(f"  {m}")
    sys.exit(1)

print(f"Loading {subject_id} ...")

t1   = nib.load(t1_path).get_fdata().astype(np.float32)
mask = (nib.load(mask_path).get_fdata() > 0).astype(np.uint8)

flair = None
if os.path.exists(flair_path):
    flair = nib.load(flair_path).get_fdata().astype(np.float32)
else:
    print(f"INFO — FLAIR not found, skipping: {flair_path}")

print("Done.")

# =========================================================
# STATE
# =========================================================

axis = 2
idx  = t1.shape[axis] // 2

# =========================================================
# HELPERS
# =========================================================

def slice_vol(vol, ax, i):
    if ax == 0: return vol[i, :, :]
    if ax == 1: return vol[:, i, :]
    return vol[:, :, i]

def n_slices():
    return t1.shape[axis]

AXIS_NAMES = {0: "Sagittal (X)", 1: "Coronal (Y)", 2: "Axial (Z)"}

# =========================================================
# RENDER
# =========================================================

def render():
    plt.clf()

    t1_sl   = slice_vol(t1,   axis, idx)
    mask_sl = slice_vol(mask, axis, idx)

    n_cols = 3 if flair is not None else 2

    # --- T1 ---
    ax1 = plt.subplot(1, n_cols, 1)
    ax1.imshow(t1_sl.T, cmap="gray", origin="lower")
    ax1.set_title("T1")
    ax1.axis("off")

    col = 2

    # --- FLAIR ---
    if flair is not None:
        flair_sl = slice_vol(flair, axis, idx)
        ax2 = plt.subplot(1, n_cols, col)
        ax2.imshow(flair_sl.T, cmap="gray", origin="lower")
        ax2.set_title("FLAIR")
        ax2.axis("off")
        col += 1

    # --- MASK OVERLAY ---
    ax3 = plt.subplot(1, n_cols, col)
    ax3.imshow(t1_sl.T, cmap="gray", origin="lower")
    if mask_sl.any():
        ax3.imshow(
            np.ma.masked_where(mask_sl.T == 0, mask_sl.T),
            cmap="Reds", alpha=0.5, origin="lower",
            vmin=0, vmax=1
        )
    ax3.set_title("Mask Overlay")
    ax3.axis("off")

    plt.suptitle(
        f"{subject_id}  |  {AXIS_NAMES[axis]}  |  "
        f"slice {idx}/{n_slices()-1}\n"
        f"[Q/E] prev/next slice    [A/D] change axis",
        fontsize=9
    )

    # FIX: use fig.canvas.draw_idle() so the figure actually
    # repaints after a keypress on all matplotlib backends
    fig.canvas.draw_idle()

# =========================================================
# KEYBOARD CONTROLS
# =========================================================

def on_key(event):
    global axis, idx

    if event.key in ("q", "left"):
        idx = max(0, idx - 1)

    elif event.key in ("e", "right"):
        idx = min(n_slices() - 1, idx + 1)

    elif event.key in ("a", "up"):
        axis = (axis - 1) % 3
        idx  = t1.shape[axis] // 2

    elif event.key in ("d", "down"):
        axis = (axis + 1) % 3
        idx  = t1.shape[axis] // 2

    render()

# =========================================================
# RUN
# =========================================================

fig = plt.figure(figsize=(14, 5))
fig.canvas.mpl_connect("key_press_event", on_key)

render()
plt.tight_layout()
plt.show()
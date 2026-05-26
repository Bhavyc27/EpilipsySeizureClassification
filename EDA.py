# =========================================================
# eda.py
# EXPLORATORY DATA ANALYSIS
# unet_data train/val split  —  .npy version
# =========================================================

import os
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

# =========================================================
# CONFIG
# =========================================================

OUTPUT_DIR = "/Users/bhavychawla/unet_data"
EDA_OUT    = "/Users/bhavychawla/eda_outputs"
os.makedirs(EDA_OUT, exist_ok=True)

SPLITS = ["train", "val"]

# =========================================================
# COLORS
# =========================================================

CYAN  = "\033[96m"
GREEN = "\033[92m"
RED   = "\033[91m"
BOLD  = "\033[1m"
RESET = "\033[0m"

def print_info(msg):    print(f"{CYAN}{msg}{RESET}", flush=True)
def print_success(msg): print(f"{GREEN}{msg}{RESET}", flush=True)
def print_error(msg):   print(f"{RED}{BOLD}{msg}{RESET}", flush=True)
def print_warning(msg): print(f"{BOLD}WARNING: {msg}{RESET}", flush=True)

def section(title):
    print(f"\n{'='*60}")
    print_info(title)
    print(f"{'='*60}")

# =========================================================
# HELPERS
# =========================================================

def subject_from_fname(fname):
    """sub-1_axial_z042.npy  ->  sub-1"""
    return fname.split("_")[0]

def orientation_from_fname(fname):
    for o in ("axial", "coronal", "sagittal"):
        if o in fname:
            return o
    return "unknown"

def safe_pct(num, denom):
    return (100.0 * num / denom) if denom > 0 else float("nan")

# =========================================================
# COLLECT DATA
# =========================================================

section("COLLECTING SLICE DATA")

stats = {}

for split in SPLITS:
    image_dir = os.path.join(OUTPUT_DIR, split, "image")
    mask_dir  = os.path.join(OUTPUT_DIR, split, "mask")

    image_files = sorted(glob.glob(os.path.join(image_dir, "*.npy")))
    mask_files  = sorted(glob.glob(os.path.join(mask_dir,  "*.npy")))

    image_names = {os.path.basename(f) for f in image_files}
    mask_names  = {os.path.basename(f) for f in mask_files}
    paired      = sorted(image_names & mask_names)

    print_info(f"\n{split.upper()}")
    print(f"  Images : {len(image_files)}")
    print(f"  Masks  : {len(mask_files)}")
    print(f"  Paired : {len(paired)}")

    if len(image_files) != len(mask_files):
        print_error(f"  WARNING: image/mask count mismatch in {split}!")

    if len(paired) == 0:
        print_error(
            f"  No paired .npy files found in {split}.\n"
            f"  Check that slice_extractor.py has been run and\n"
            f"  output is at: {image_dir}"
        )
        stats[split] = None
        continue

    subjects      = []
    orientations  = []
    pos_fractions = []
    has_lesion    = []
    t1_means      = []
    flair_means   = []

    for fname in paired:
        img_path  = os.path.join(image_dir, fname)
        mask_path = os.path.join(mask_dir,  fname)

        # img  : float32 [H, W, 2]  — ch0=T1, ch1=FLAIR
        # mask : float32 [H, W]     — 0.0 or 1.0
        img  = np.load(img_path)
        mask = np.load(mask_path)

        pos_count = int((mask > 0.5).sum())
        frac      = pos_count / mask.size

        subjects.append(subject_from_fname(fname))
        orientations.append(orientation_from_fname(fname))
        pos_fractions.append(frac)
        has_lesion.append(pos_count > 0)
        t1_means.append(float(img[:, :, 0].mean()))
        flair_means.append(float(img[:, :, 1].mean()))

    stats[split] = {
        "paired":        paired,
        "subjects":      subjects,
        "orientations":  orientations,
        "pos_fractions": np.array(pos_fractions),
        "has_lesion":    np.array(has_lesion, dtype=bool),
        "t1_means":      np.array(t1_means),
        "flair_means":   np.array(flair_means),
        "image_dir":     image_dir,
        "mask_dir":      mask_dir,
    }

# =========================================================
# PRINT SUMMARY
# =========================================================

section("SUMMARY")

for split in SPLITS:
    s = stats[split]

    if s is None:
        print_error(f"\n{split.upper()}: no data — skipping summary.")
        continue

    n        = len(s["paired"])
    n_lesion = int(s["has_lesion"].sum())
    n_none   = n - n_lesion

    subj_counts   = defaultdict(int)
    subj_lesion   = defaultdict(int)
    orient_counts = defaultdict(int)

    for i, subj in enumerate(s["subjects"]):
        subj_counts[subj] += 1
        if s["has_lesion"][i]:
            subj_lesion[subj] += 1

    for o in s["orientations"]:
        orient_counts[o] += 1

    print(f"\n{'─'*60}")
    print_success(f"  {split.upper()}")
    print(f"{'─'*60}")
    print(f"  Total slices          : {n}")
    print(f"  Unique subjects       : {len(subj_counts)}")
    print(f"  Slices with lesion    : {n_lesion}  ({safe_pct(n_lesion, n):.1f}%)")
    print(f"  Slices without lesion : {n_none}  ({safe_pct(n_none, n):.1f}%)")

    print(f"\n  Orientation breakdown :")
    for o in ("axial", "coronal", "sagittal"):
        c = orient_counts.get(o, 0)
        print(f"    {o:<12} : {c}  ({safe_pct(c, n):.1f}%)")

    lesion_fracs = s["pos_fractions"][s["has_lesion"]]
    print(f"\n  Positive pixel stats (lesion slices only):")
    if len(lesion_fracs) > 0:
        print(f"    Mean fraction  : {lesion_fracs.mean():.4f}  ({100*lesion_fracs.mean():.2f}%)")
        print(f"    Median fraction: {np.median(lesion_fracs):.4f}  ({100*np.median(lesion_fracs):.2f}%)")
        print(f"    Max fraction   : {lesion_fracs.max():.4f}  ({100*lesion_fracs.max():.2f}%)")
        print(f"    Min fraction   : {lesion_fracs.min():.4f}  ({100*lesion_fracs.min():.2f}%)")
    else:
        print_warning("    No lesion slices found.")

    print(f"\n  Channel intensity stats (mean across slices):")
    print(f"    T1    mean : {s['t1_means'].mean():.4f}")
    print(f"    FLAIR mean : {s['flair_means'].mean():.4f}")

    print(f"\n  Slices per subject:")
    try:
        sorted_subjs = sorted(subj_counts.keys(), key=lambda x: int(x.split("-")[1]))
    except ValueError:
        sorted_subjs = sorted(subj_counts.keys())

    for subj in sorted_subjs:
        cnt    = subj_counts[subj]
        l_cnt  = subj_lesion[subj]
        print(f"    {subj:<12} : {cnt:4d} total  |  {l_cnt:4d} with lesion")

# =========================================================
# PLOTS — only for splits that have data
# =========================================================

section("SAVING PLOTS")

valid_splits = [s for s in SPLITS if stats[s] is not None]

if not valid_splits:
    print_error("No valid splits to plot. Exiting.")
    raise SystemExit(1)

# ----------------------------------------------------------
# 1. Total slices per split
# ----------------------------------------------------------

fig, ax = plt.subplots(figsize=(6, 4))
counts = [len(stats[s]["paired"]) for s in valid_splits]
bars   = ax.bar(valid_splits, counts, color=["steelblue", "coral"][:len(valid_splits)])
for bar, c in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
            str(c), ha="center", fontsize=11)
ax.set_title("Total Slices per Split")
ax.set_ylabel("Slice count")
plt.tight_layout()
plt.savefig(os.path.join(EDA_OUT, "01_slices_per_split.png"), dpi=150)
plt.close()
print_success("Saved 01_slices_per_split.png")

# ----------------------------------------------------------
# 2. Lesion vs no-lesion pie charts
# ----------------------------------------------------------

fig, axes = plt.subplots(1, len(valid_splits), figsize=(5*len(valid_splits), 4))
if len(valid_splits) == 1:
    axes = [axes]
for ax, split in zip(axes, valid_splits):
    s     = stats[split]
    n_les = int(s["has_lesion"].sum())
    n_no  = len(s["paired"]) - n_les
    ax.pie(
        [n_les, n_no],
        labels=[f"With lesion\n{n_les}", f"No lesion\n{n_no}"],
        colors=["tomato", "lightsteelblue"],
        autopct="%1.1f%%",
        startangle=90
    )
    ax.set_title(split.upper())
fig.suptitle("Lesion vs No-Lesion Slices")
plt.tight_layout()
plt.savefig(os.path.join(EDA_OUT, "02_lesion_balance.png"), dpi=150)
plt.close()
print_success("Saved 02_lesion_balance.png")

# ----------------------------------------------------------
# 3. Positive pixel fraction distribution
# ----------------------------------------------------------

fig, axes = plt.subplots(1, len(valid_splits), figsize=(6*len(valid_splits), 4))
if len(valid_splits) == 1:
    axes = [axes]
for ax, split in zip(axes, valid_splits):
    s    = stats[split]
    data = s["pos_fractions"][s["has_lesion"]] * 100
    if len(data) == 0:
        ax.set_title(f"{split.upper()} — no lesion slices")
        continue
    ax.hist(data, bins=50, color="tomato", edgecolor="white")
    ax.axvline(data.mean(), color="black", linestyle="--",
               label=f"Mean {data.mean():.2f}%")
    ax.set_title(f"{split.upper()} — Lesion pixel % per slice")
    ax.set_xlabel("% of pixels that are lesion")
    ax.set_ylabel("Slice count")
    ax.legend()
fig.suptitle("Positive Pixel Fraction (lesion slices only)")
plt.tight_layout()
plt.savefig(os.path.join(EDA_OUT, "03_pos_pixel_fraction.png"), dpi=150)
plt.close()
print_success("Saved 03_pos_pixel_fraction.png")

# ----------------------------------------------------------
# 4. Slices per subject (train)
# ----------------------------------------------------------

if stats.get("train") is not None:
    s = stats["train"]
    subj_counts = defaultdict(int)
    subj_lesion = defaultdict(int)
    for i, subj in enumerate(s["subjects"]):
        subj_counts[subj] += 1
        if s["has_lesion"][i]:
            subj_lesion[subj] += 1

    try:
        sorted_subjs = sorted(subj_counts.keys(), key=lambda x: int(x.split("-")[1]))
    except ValueError:
        sorted_subjs = sorted(subj_counts.keys())

    totals  = [subj_counts[s2] for s2 in sorted_subjs]
    lesions = [subj_lesion[s2] for s2 in sorted_subjs]

    fig, ax = plt.subplots(figsize=(max(8, len(sorted_subjs)*0.8), 5))
    x = np.arange(len(sorted_subjs))
    ax.bar(x, totals,  label="Total slices", color="steelblue", alpha=0.8)
    ax.bar(x, lesions, label="Lesion slices", color="tomato",   alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_subjs, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Slice count")
    ax.set_title("Train — Slices per Subject")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUT, "04_slices_per_subject_train.png"), dpi=150)
    plt.close()
    print_success("Saved 04_slices_per_subject_train.png")

# ----------------------------------------------------------
# 5. Orientation breakdown
# ----------------------------------------------------------

fig, axes = plt.subplots(1, len(valid_splits), figsize=(5*len(valid_splits), 4))
if len(valid_splits) == 1:
    axes = [axes]
for ax, split in zip(axes, valid_splits):
    s = stats[split]
    orient_counts = defaultdict(int)
    for o in s["orientations"]:
        orient_counts[o] += 1
    labels = ["axial", "coronal", "sagittal"]
    vals   = [orient_counts.get(l, 0) for l in labels]
    ax.bar(labels, vals, color=["steelblue", "mediumseagreen", "coral"])
    for i, v in enumerate(vals):
        ax.text(i, v + 5, str(v), ha="center", fontsize=10)
    ax.set_title(f"{split.upper()} — Orientation")
    ax.set_ylabel("Slice count")
fig.suptitle("Slices per Orientation")
plt.tight_layout()
plt.savefig(os.path.join(EDA_OUT, "05_orientation_breakdown.png"), dpi=150)
plt.close()
print_success("Saved 05_orientation_breakdown.png")

# ----------------------------------------------------------
# 6. T1 vs FLAIR intensity distribution (train)
# ----------------------------------------------------------

if stats.get("train") is not None:
    s = stats["train"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].hist(s["t1_means"],    bins=50, color="steelblue",    edgecolor="white")
    axes[0].set_title("Train — T1 channel mean intensity per slice")
    axes[0].set_xlabel("Mean value (0-1)")
    axes[0].set_ylabel("Slice count")

    axes[1].hist(s["flair_means"], bins=50, color="mediumseagreen", edgecolor="white")
    axes[1].set_title("Train — FLAIR channel mean intensity per slice")
    axes[1].set_xlabel("Mean value (0-1)")
    axes[1].set_ylabel("Slice count")

    fig.suptitle("Channel Intensity Distributions")
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUT, "06_intensity_distribution.png"), dpi=150)
    plt.close()
    print_success("Saved 06_intensity_distribution.png")

# ----------------------------------------------------------
# 7. Sample grid — lesion slices
# Shows T1 channel, FLAIR channel, and mask side by side
# ----------------------------------------------------------

def sample_grid(split, n=16):
    s         = stats[split]
    lesion_idx = [i for i, h in enumerate(s["has_lesion"]) if h]

    if not lesion_idx:
        print_warning(f"No lesion slices in {split} — skipping sample grid.")
        return

    chosen = np.random.choice(lesion_idx, size=min(n, len(lesion_idx)), replace=False)
    cols   = 4
    rows   = (len(chosen) + cols - 1) // cols

    # 3 panels per slice: T1 | FLAIR | mask
    fig, axes = plt.subplots(rows, cols * 3, figsize=(cols * 6, rows * 2.5))
    axes = axes.flatten()

    for j, idx in enumerate(chosen):
        fname     = s["paired"][idx]
        img       = np.load(os.path.join(s["image_dir"], fname))   # [H,W,2]
        mask      = np.load(os.path.join(s["mask_dir"],  fname))   # [H,W]

        t1_ch    = img[:, :, 0]
        flair_ch = img[:, :, 1]

        ax_t1    = axes[j * 3]
        ax_flair = axes[j * 3 + 1]
        ax_mask  = axes[j * 3 + 2]

        ax_t1.imshow(t1_ch,    cmap="gray", vmin=0, vmax=1)
        ax_t1.set_title(f"T1\n{fname[:18]}", fontsize=5)
        ax_t1.axis("off")

        ax_flair.imshow(flair_ch, cmap="gray", vmin=0, vmax=1)
        ax_flair.set_title("FLAIR", fontsize=5)
        ax_flair.axis("off")

        ax_mask.imshow(mask, cmap="Reds", vmin=0, vmax=1)
        ax_mask.set_title("mask", fontsize=5)
        ax_mask.axis("off")

    for k in range(len(chosen) * 3, len(axes)):
        axes[k].axis("off")

    fig.suptitle(f"{split.upper()} — Sample lesion slices (T1 | FLAIR | mask)", fontsize=9)
    plt.tight_layout()
    out = os.path.join(EDA_OUT, f"07_sample_grid_{split}.png")
    plt.savefig(out, dpi=120)
    plt.close()
    print_success(f"Saved 07_sample_grid_{split}.png")

np.random.seed(42)
for split in valid_splits:
    sample_grid(split, n=16)

# =========================================================
# DONE
# =========================================================

section("EDA COMPLETE")
print_success(f"All outputs saved to: {EDA_OUT}")
print(f"{'='*60}\n")
#!/usr/bin/env python3
import os
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# -----------------------
# Config
# -----------------------
YEARS = [
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2020.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2021.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2022.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2023.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2024.nc',
]
NC_2024 = YEARS[-1]

idx_train_path = '/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_cold.npy'      # global multi-year indices
tgt_train_path = '/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd.npy'   # (N,2): [mean_BT, std_BT]

OUT_PNG = '/p/scratch/exaww/chatterjee1/algoearth/plots/random30_cold_q10_2024.png'

# Visualization settings (good for slides)
ROWS, COLS = 5, 6                # 5x6 = 30
K = ROWS * COLS
CMAP = 'Greys_r'                 # darker = colder (intuitive for IR BT)
VMIN, VMAX = 200.0, 300.0        # fixed range in Kelvin for fair visual comparison
RANDOM_SEED = 42

# -----------------------
# Helpers
# -----------------------
def compute_offset_2024(year_paths):
    """Return (offset_2024, n_2024) in the concatenated multi-year sample space."""
    offset = 0
    for p in year_paths[:-1]:
        with xr.open_dataset(p, engine="netcdf4", mask_and_scale=False) as ds:
            offset += int(ds.sizes["sample"])
    with xr.open_dataset(year_paths[-1], engine="netcdf4", mask_and_scale=False) as ds:
        n_24 = int(ds.sizes["sample"])
    return offset, n_24

# -----------------------
# Load indices & map to 2024 local
# -----------------------
dc_idx_2024 = np.load(idx_train_path)   # q10 cold subset indices (global)
tgt_2024    = np.load(tgt_train_path)   # (N,2), aligned with dc_idx_2024

offset_2024, n_24 = compute_offset_2024(YEARS)
mask_2024 = (dc_idx_2024 >= offset_2024) & (dc_idx_2024 < offset_2024 + n_24)

if not np.all(mask_2024):
    # Filter to those that really lie in 2024 (should already be true, but safe)
    dc_idx_2024 = dc_idx_2024[mask_2024]
    tgt_2024    = tgt_2024[mask_2024]

local_pos = (dc_idx_2024 - offset_2024).astype(int)  # positions inside 2024 file

# -----------------------
# Pick random K samples (reproducible)
# -----------------------
rng = np.random.default_rng(RANDOM_SEED)
if len(local_pos) < K:
    raise ValueError(f"Need at least {K} samples, but got {len(local_pos)}.")
sel_idx = rng.choice(len(local_pos), size=K, replace=False)
sel_local = local_pos[sel_idx]
sel_targets = tgt_2024[sel_idx]  # (K,2) [mean_BT, std_BT]

with xr.open_dataset(NC_2024, engine="netcdf4", mask_and_scale=False) as ds:
    imgs = ds["sample_data"].astype("float32")

    # Create figure with an extra row reserved for the colorbar
    fig = plt.figure(figsize=(COLS*1.4, ROWS*1.4 + 0.6))
    gs = gridspec.GridSpec(ROWS+1, COLS, height_ratios=[1]*ROWS + [0.08])

    im_ref = None
    n = 0
    for r in range(ROWS):
        for c in range(COLS):
            ax = fig.add_subplot(gs[r, c])
            arr = imgs.isel(sample=int(sel_local[n])).values
            im = ax.imshow(arr, vmin=VMIN, vmax=VMAX, cmap=CMAP)
            ax.axis("off")

            # annotation (optional)
            m, s = sel_targets[n]
            ax.text(0.02, 0.98, f"{m:.0f}/{s:.1f}K", color="white", fontsize=6,
                    transform=ax.transAxes, va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", ec="none", alpha=0.35))

            if im_ref is None:
                im_ref = im
            n += 1

    # --- Dedicated colorbar axis (bottom entire row) ---
    cax = fig.add_subplot(gs[ROWS, :])
    cbar = fig.colorbar(im_ref, cax=cax, orientation="horizontal")
    cbar.set_label("Brightness Temperature (K)")

    fig.suptitle("Random 30 Cold-Cloud Patches (q10 set, 2024)", y=0.995, fontsize=10)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")
    plt.close()

print(f"Saved plot → {OUT_PNG}")

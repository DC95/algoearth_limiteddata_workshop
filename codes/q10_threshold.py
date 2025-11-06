import xarray as xr
import numpy as np
import matplotlib.pyplot as plt

NC_2024 = "/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2024.nc"
OUT_PNG = "/p/scratch/exaww/chatterjee1/algoearth/plots/q10_threshold_bt_mean_distribution.png"

print("Loading data...")
ds = xr.open_dataset(NC_2024, engine="netcdf4", mask_and_scale=False)

# (sample, y, x)
arr = ds["sample_data"].astype("float32")

# compute mean brightness temperature of each crop
bt_means = arr.mean(dim=("y", "x")).values  # shape (N,)

# compute q10 threshold
q10_thresh = np.percentile(bt_means, 10)

print(f"q10 threshold (coldest 10% mean BT) = {q10_thresh:.2f} K")

# ---- Plot ----
plt.figure(figsize=(7,4))
plt.hist(bt_means, bins=60)             # histogram (default color, consistent with no-color rule)
plt.axvline(q10_thresh)                 # vertical cutoff line
plt.xlabel("Brightness Temperature Mean (K)")
plt.ylabel("Number of Patches")
plt.title("Mean Brightness Temperature Distribution (2024)\nwith 10th Percentile Cold-Cloud Threshold")
plt.tight_layout()
plt.savefig(OUT_PNG, dpi=300)
plt.close()

print(f"Saved figure → {OUT_PNG}")

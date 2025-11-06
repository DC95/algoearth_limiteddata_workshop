#!/usr/bin/env python3
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# Paths
# --------------------------------------------------
YEARS = [
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2020.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2021.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2022.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2023.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2024.nc',
]

NC_2024 = YEARS[-1]
IDX = '/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_cold.npy'
TGT = '/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd.npy'

# --- add near-domain paths ---
CP20_IDX = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_cold_cp20.npy"
CP20_TGT = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd_cp20.npy"
REPORT_JSON = "/p/scratch/exaww/chatterjee1/algoearth/plots/baseline1_rf_report.json"

# Optional: where to persist the disjoint cp20 set for reproducibility
CP20_IDX_EXCL = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_meanstd_cp20_excl_q10.npy"
CP20_TGT_EXCL = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd_cp20_excl_q10.npy"

# --------------------------------------------------
# Load data
# --------------------------------------------------
dc_idx_2024 = np.load(IDX)
tgt_2024 = np.load(TGT)      # shape (N,2) → (mean_BT, std_BT)

# --------------------------------------------------
# Helper: get time axis for grouped split
# --------------------------------------------------
def get_multiyear_times(year_paths):
    times = []
    for p in year_paths:
        with xr.open_dataset(p, engine="netcdf4", mask_and_scale=False) as ds:
            t = pd.to_datetime(ds["time"].values)
            times.append(t)
    return pd.to_datetime(np.concatenate(times, axis=0))

def make_day_grouped_splits(dc_indices, all_times):
    dc_times = pd.to_datetime(all_times[dc_indices])
    dc_days  = pd.to_datetime(dc_times.normalize().values)
    df = pd.DataFrame({"sample": dc_indices, "day": dc_days.values})

    unique_days = np.array(sorted(df["day"].unique()))
    n = len(unique_days)

    cut1 = int(round(0.70 * n))
    cut2 = int(round(0.85 * n))

    train_days = set(unique_days[:cut1])
    val_days   = set(unique_days[cut1:cut2])
    test_days  = set(unique_days[cut2:])

    # ✅ reference the *column* "sample", not .sample()
    train = df.loc[df.day.isin(train_days), "sample"].to_numpy()
    val   = df.loc[df.day.isin(val_days),   "sample"].to_numpy()
    test  = df.loc[df.day.isin(test_days),  "sample"].to_numpy()

    train.sort(); val.sort(); test.sort()

    return train, val, test

# --------------------------------------------------
# Helpers for cp20 mapping & metrics
# --------------------------------------------------
def compute_offset_2024(year_paths):
    """Return (offset_2024, n_24) where offset is the global start index of 2024 in the multi-year space."""
    offset = 0
    for p in year_paths[:-1]:  # everything before 2024
        with xr.open_dataset(p, engine="netcdf4", mask_and_scale=False) as ds:
            offset += int(ds.sizes["sample"])
    with xr.open_dataset(year_paths[-1], engine="netcdf4", mask_and_scale=False) as ds:
        n_24 = int(ds.sizes["sample"])
    return offset, n_24

def compute_mae_mse_json(y_true, y_pred):
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    mae_per = mean_absolute_error(y_true, y_pred, multioutput="raw_values")
    mse_per = mean_squared_error(y_true, y_pred, multioutput="raw_values")
    return {
        "mae_meanBT": float(mae_per[0]),
        "mae_stdBT":  float(mae_per[1]),
        "mae_avg":    float(np.mean(mae_per)),
        "mse_meanBT": float(mse_per[0]),
        "mse_stdBT":  float(mse_per[1]),
        "mse_avg":    float(np.mean(mse_per)),
    }


all_times = get_multiyear_times(YEARS)
train_idx, val_idx, test_idx = make_day_grouped_splits(dc_idx_2024, all_times)

# map global indices → row positions in tgt_2024
pos = {int(g): i for i,g in enumerate(dc_idx_2024)}
train_pos = np.array([pos[i] for i in train_idx])
val_pos   = np.array([pos[i] for i in val_idx])
test_pos  = np.array([pos[i] for i in test_idx])

# --------------------------------------------------
# Compute summary features from the patch
# --------------------------------------------------
def extract_features(nc_file, positions):
    with xr.open_dataset(nc_file, engine="netcdf4", mask_and_scale=False) as ds:
        imgs = ds["sample_data"].astype("float32")  # (sample,y,x)
        feats = []
        for pos in positions:
            arr = imgs.isel(sample=pos).values
            f = [
                np.quantile(arr, 0.10),
                np.quantile(arr, 0.25),
                np.quantile(arr, 0.50),
                np.quantile(arr, 0.75),
                np.quantile(arr, 0.90),
            ]
            feats.append(f)
        return np.array(feats, dtype=np.float32)

X_train = extract_features(NC_2024, train_pos)
X_val   = extract_features(NC_2024, val_pos)
X_test  = extract_features(NC_2024, test_pos)

y_train = tgt_2024[train_pos]
y_val   = tgt_2024[val_pos]
y_test  = tgt_2024[test_pos]

# --------------------------------------------------
# Train RF model (multi-output regression)
# --------------------------------------------------
rf = RandomForestRegressor(
    n_estimators=500,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train, y_train)

# --------------------------------------------------
# Evaluate on q10 val/test (preds + json-ready metrics)
# --------------------------------------------------
pred_val  = rf.predict(X_val)
pred_test = rf.predict(X_test)
metrics_val  = compute_mae_mse_json(y_val,  pred_val)
metrics_test = compute_mae_mse_json(y_test, pred_test)

print("\n========== Baseline-1 (Random Forest) ==========")
print(f"[VAL ] MAE(mean,std)=({metrics_val['mae_meanBT']:.4f}, {metrics_val['mae_stdBT']:.4f}),  "
      f"MSE(mean,std)=({metrics_val['mse_meanBT']:.4f}, {metrics_val['mse_stdBT']:.4f})")
print(f"[TEST] MAE(mean,std)=({metrics_test['mae_meanBT']:.4f}, {metrics_test['mae_stdBT']:.4f}),  "
      f"MSE(mean,std)=({metrics_test['mse_meanBT']:.4f}, {metrics_test['mse_stdBT']:.4f})")

# --------------------------------------------------
# Near-domain (cp20) evaluation — disjoint from q10
# --------------------------------------------------
cp20_idx_all = np.load(CP20_IDX)   # (~1857,)
cp20_tgt_all = np.load(CP20_TGT)   # (N_cp20, 2)

# Exclude any overlap with the q10 subset (dc_idx_2024)
keep_mask   = ~np.isin(cp20_idx_all, dc_idx_2024)
num_overlap = int((~keep_mask).sum())
cp20_idx    = cp20_idx_all[keep_mask]
cp20_tgt    = cp20_tgt_all[keep_mask]

# Map cp20 global indices -> 2024 local positions
offset_2024, n_24 = compute_offset_2024(YEARS)
in_2024 = (cp20_idx >= offset_2024) & (cp20_idx < offset_2024 + n_24)
# (cp20 files are “2024 cold cp20”, so this should all be True; we still guard)
cp20_idx = cp20_idx[in_2024]
cp20_tgt = cp20_tgt[in_2024]
cp20_pos_local = (cp20_idx - offset_2024).astype(int)

# Extract the SAME features as training (from the 2024 NC file)
X_cp20 = extract_features(NC_2024, cp20_pos_local)
y_cp20 = cp20_tgt

pred_cp20 = rf.predict(X_cp20)
metrics_cp20 = compute_mae_mse_json(y_cp20, pred_cp20)

print(f"\n[NEAR-DOMAIN cp20] total_raw={len(cp20_idx_all)} | overlap_with_q10={num_overlap} | "
      f"kept_in_2024={len(cp20_idx)}")
print(f"[CP20] MAE(mean,std)=({metrics_cp20['mae_meanBT']:.4f}, {metrics_cp20['mae_stdBT']:.4f}),  "
      f"MSE(mean,std)=({metrics_cp20['mse_meanBT']:.4f}, {metrics_cp20['mse_stdBT']:.4f})")

# --------------------------------------------------
# JSON report (merged style, parallel to Baseline-0)
# --------------------------------------------------
out = {
    "model": "baseline1_random_forest",
    "feature_spec": ["mean", "std", "q10", "q50", "q90"],

    "splits_info_q10": {
        # (optional) you can add day counts if you computed them earlier
        # e.g., "train_days": info['train_days'], ...
    },

    "counts_q10": {
        "total_rows": int(len(dc_idx_2024)),
        "train_rows": int(len(train_pos)),
        "val_rows":   int(len(val_pos)),
        "test_rows":  int(len(test_pos)),
    },

    "metrics_q10": {
        "val":  metrics_val,
        "test": metrics_test,
    },

    "near_domain_cp20": {
        "counts": {
            "total_raw": int(len(cp20_idx_all)),
            "overlap_with_q10": int(num_overlap),
            "kept_disjoint_in_2024": int(len(cp20_idx)),
        },
        "metrics": metrics_cp20
    }
}

import json, os
with open(REPORT_JSON, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved RF report to {os.path.abspath(REPORT_JSON)}")

#!/usr/bin/env python3
import os
import json
import numpy as np
import pandas as pd
import xarray as xr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# Paths
# --------------------------------------------------
NC_2024 = '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2024.nc'

IDX = '/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_cold.npy'
TGT = '/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd.npy'

CP20_IDX = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_cold_cp20.npy"
CP20_TGT = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd_cp20.npy"

REPORT_JSON = "/p/scratch/exaww/chatterjee1/algoearth/plots/baseline1_rf_report.json"

# --------------------------------------------------
# Load global indices & convert to local 2024 indices
# --------------------------------------------------
dc_idx_global = np.load(IDX)
tgt_2024 = np.load(TGT)     # (N,2)

with xr.open_dataset(NC_2024, engine="netcdf4", mask_and_scale=False) as ds:
    time_2024 = pd.to_datetime(ds["time"].values)
    n_2024 = ds.sizes["sample"]

offset_2024 = int(dc_idx_global.min())
dc_idx_2024 = dc_idx_global - offset_2024

keep = (dc_idx_2024 >= 0) & (dc_idx_2024 < n_2024)
dc_idx_2024 = dc_idx_2024[keep]
tgt_2024 = tgt_2024[keep]

# --------------------------------------------------
# Day-grouped split inside 2024 only
# --------------------------------------------------
def make_day_grouped_splits(local_indices, time_stamps):
    dc_times = pd.to_datetime(time_stamps[local_indices])
    dc_days  = pd.to_datetime(dc_times.normalize().values)
    df = pd.DataFrame({"sample": local_indices, "day": dc_days.values})

    unique_days = np.array(sorted(df["day"].unique()))
    n = len(unique_days)
    cut1 = int(round(0.70 * n))
    cut2 = int(round(0.85 * n))

    train_days = set(unique_days[:cut1])
    val_days   = set(unique_days[cut1:cut2])
    test_days  = set(unique_days[cut2:])

    train = df.loc[df.day.isin(train_days), "sample"].to_numpy()
    val   = df.loc[df.day.isin(val_days),   "sample"].to_numpy()
    test  = df.loc[df.day.isin(test_days),  "sample"].to_numpy()

    train.sort(); val.sort(); test.sort()
    return train, val, test

train_idx, val_idx, test_idx = make_day_grouped_splits(dc_idx_2024, time_2024)

# map to row positions in tgt_2024
pos = {int(g): i for i,g in enumerate(dc_idx_2024)}
train_pos = np.array([pos[g] for g in train_idx])
val_pos   = np.array([pos[g] for g in val_idx])
test_pos  = np.array([pos[g] for g in test_idx])

# --------------------------------------------------
# Extract summary features (quantiles only — no leakage)
# --------------------------------------------------
def extract_features(nc_file, positions):
    with xr.open_dataset(nc_file, engine="netcdf4", mask_and_scale=False) as ds:
        imgs = ds["sample_data"].astype("float32")
        feats = []
        for pos in positions:
            arr = imgs.isel(sample=int(pos)).values
            feats.append([
                np.quantile(arr, 0.10),
                np.quantile(arr, 0.25),
                np.quantile(arr, 0.50),
                np.quantile(arr, 0.75),
                np.quantile(arr, 0.90),
            ])
        return np.array(feats, dtype=np.float32)

X_train = extract_features(NC_2024, train_idx)
X_val   = extract_features(NC_2024, val_idx)
X_test  = extract_features(NC_2024, test_idx)

y_train = tgt_2024[train_pos]
y_val   = tgt_2024[val_pos]
y_test  = tgt_2024[test_pos]

# --------------------------------------------------
# Train RF
# --------------------------------------------------
rf = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

pred_val  = rf.predict(X_val)
pred_test = rf.predict(X_test)

def compute_metrics(y, p):
    mae = mean_absolute_error(y, p, multioutput="raw_values")
    mse = mean_squared_error(y, p, multioutput="raw_values")
    return {
        "mae_meanBT": float(mae[0]),
        "mae_stdBT":  float(mae[1]),
        "mae_avg":    float(np.mean(mae)),
        "mse_meanBT": float(mse[0]),
        "mse_stdBT":  float(mse[1]),
        "mse_avg":    float(np.mean(mse)),
    }

metrics_val  = compute_metrics(y_val,  pred_val)
metrics_test = compute_metrics(y_test, pred_test)

print("\n========== Baseline-1 (Random Forest, No Leakage) ==========")
print("[VAL ]", metrics_val)
print("[TEST]", metrics_test)

# --------------------------------------------------
# Near-domain (cp20) — convert to local, extract features, evaluate
# --------------------------------------------------
cp20_idx_global = np.load(CP20_IDX)
cp20_tgt_all = np.load(CP20_TGT)

cp20_idx_local = cp20_idx_global - offset_2024
keep = (cp20_idx_local >= 0) & (cp20_idx_local < n_2024)
cp20_idx = cp20_idx_local[keep]
cp20_tgt = cp20_tgt_all[keep]

X_cp20 = extract_features(NC_2024, cp20_idx)
pred_cp20 = rf.predict(X_cp20)
metrics_cp20 = compute_metrics(cp20_tgt, pred_cp20)

print("[CP20]", metrics_cp20)

# --------------------------------------------------
# Save JSON
# --------------------------------------------------
out = {
    "model": "baseline1_random_forest",
    "features": ["q10","q25","q50","q75","q90"],
    "metrics": {
        "q10_val": metrics_val,
        "q10_test": metrics_test,
        "cp20": metrics_cp20
    }
}

with open(REPORT_JSON, "w") as f:
    json.dump(out, f, indent=2)

print(f"\nSaved report → {REPORT_JSON}")

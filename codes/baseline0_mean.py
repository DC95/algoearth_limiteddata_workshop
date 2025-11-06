#!/usr/bin/env python3
import os
import json
import numpy as np
import pandas as pd
import xarray as xr

# -----------------------
# Config (paths)
# -----------------------
NC_2024 = '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2024.nc'

idx_train_path = '/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_cold.npy'
tgt_train_path = '/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd.npy'

REPORT_JSON = '/p/scratch/exaww/chatterjee1/algoearth/plots/baseline0_eval_report.json'

CP20_IDX = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_cold_cp20.npy"
CP20_TGT = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd_cp20.npy"

CP20_IDX_EXCL = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_meanstd_cp20_excl_q10.npy"
CP20_TGT_EXCL = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd_cp20_excl_q10.npy"


# -----------------------
# Helper
# -----------------------
def make_day_grouped_splits(local_indices, time_stamps, train_frac=0.70, val_frac=0.15):
    """
    Now we split ONLY WITHIN 2024.
    local_indices: sample indices (within 2024 dataset)
    time_stamps:   full time array from NC_2024 (length = n_samples_2024)
    """
    dc_times = pd.to_datetime(time_stamps[local_indices])
    dc_days  = pd.to_datetime(dc_times.normalize().values)

    df = pd.DataFrame({"sample": local_indices, "day": dc_days.values})

    unique_days = np.array(sorted(df["day"].unique()))
    n_days = len(unique_days)

    cut1 = int(round(train_frac * n_days))
    cut2 = int(round((train_frac + val_frac) * n_days))

    train_days = set(unique_days[:cut1])
    val_days   = set(unique_days[cut1:cut2])
    test_days  = set(unique_days[cut2:])

    train_idx = df.loc[df.day.isin(train_days), "sample"].to_numpy()
    val_idx   = df.loc[df.day.isin(val_days),   "sample"].to_numpy()
    test_idx  = df.loc[df.day.isin(test_days),  "sample"].to_numpy()

    train_idx.sort(); val_idx.sort(); test_idx.sort()

    return train_idx, val_idx, test_idx, {
        "n_days": n_days,
        "train_days": len(train_days),
        "val_days": len(val_days),
        "test_days": len(test_days)
    }


def compute_mae_mse(y_true, y_pred):
    err = y_pred - y_true
    mae_per = np.mean(np.abs(err), axis=0)
    mse_per = np.mean(err**2, axis=0)
    return {
        "mae_meanBT": float(mae_per[0]),
        "mae_stdBT" : float(mae_per[1]),
        "mae_avg"   : float(np.mean(mae_per)),
        "mse_meanBT": float(mse_per[0]),
        "mse_stdBT" : float(mse_per[1]),
        "mse_avg"   : float(np.mean(mse_per)),
    }


# -----------------------
# Main
# -----------------------
def main():
    # Load cold-subset indices (global indexing originally)
    dc_idx_global = np.load(idx_train_path)
    tgt_2024 = np.load(tgt_train_path)

    # Load 2024 dataset's times
    with xr.open_dataset(NC_2024, engine="netcdf4", mask_and_scale=False) as ds:
        time_2024 = pd.to_datetime(ds["time"].values)
        n_2024 = ds.sizes["sample"]

    # Convert global → local indices
    offset_2024 = int(dc_idx_global.min())
    dc_idx_2024 = dc_idx_global - offset_2024

    # Filter any invalid / out-of-range samples (safety)
    keep = (dc_idx_2024 >= 0) & (dc_idx_2024 < n_2024)
    dc_idx_2024 = dc_idx_2024[keep]
    tgt_2024 = tgt_2024[keep]

    # Day-group split entirely inside 2024
    tr_idx, va_idx, te_idx, info = make_day_grouped_splits(dc_idx_2024, time_2024)

    # Compute constant prediction from TRAIN
    train_mask = np.isin(dc_idx_2024, tr_idx)
    train_mean_vec = tgt_2024[train_mask].mean(axis=0)

    # Evaluate on val/test splits
    val_metrics  = compute_mae_mse(tgt_2024[np.isin(dc_idx_2024, va_idx)], train_mean_vec)
    test_metrics = compute_mae_mse(tgt_2024[np.isin(dc_idx_2024, te_idx)], train_mean_vec)

    # --- Near-domain cp20: convert to local indexing the same way ---
    cp20_idx_global = np.load(CP20_IDX)
    cp20_tgt_all = np.load(CP20_TGT)
    cp20_idx_local = cp20_idx_global - offset_2024

    keep_cp20 = (cp20_idx_local >= 0) & (cp20_idx_local < n_2024)
    cp20_idx = cp20_idx_local[keep_cp20]
    cp20_tgt = cp20_tgt_all[keep_cp20]

    cp20_metrics = compute_mae_mse(cp20_tgt, train_mean_vec)

    # Print summary
    print("========== Baseline-0 (Mean Predictor) ==========")
    print(f"Train mean/std: {train_mean_vec}")
    print("[VAL ]", val_metrics)
    print("[TEST]", test_metrics)
    print("[CP20]", cp20_metrics)

    # Save report
    out = {
        "constant_prediction": {
            "mean_BT": float(train_mean_vec[0]),
            "std_BT": float(train_mean_vec[1]),
        },
        "splits_info": info,
        "metrics": {
            "q10_val":  val_metrics,
            "q10_test": test_metrics,
            "cp20":     cp20_metrics
        }
    }
    with open(REPORT_JSON, "w") as f: json.dump(out, f, indent=2)
    print(f"\nSaved report to: {REPORT_JSON}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import os
import json
import numpy as np
import pandas as pd
import xarray as xr

# -----------------------
# Config (paths)
# -----------------------
YEARS = [
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2020.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2021.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2022.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2023.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2024.nc',
]

idx_train_path = '/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_cold.npy'      # indices in multi-year space
tgt_train_path = '/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd.npy'   # (N,2) -> [mean_BT, std_BT]

# (Optional) where to save a small report
REPORT_JSON = '/p/scratch/exaww/chatterjee1/algoearth/plots/baseline0_eval_report.json'

# --- add near-domain paths ---
CP20_IDX = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_cold_cp20.npy"
CP20_TGT = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd_cp20.npy"
# Optional: where to persist the disjoint cp20 set for reproducibility
CP20_IDX_EXCL = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_meanstd_cp20_excl_q10.npy"
CP20_TGT_EXCL = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd_cp20_excl_q10.npy"


# -----------------------
# Helpers (as you used before)
# -----------------------
def get_multiyear_times(year_paths):
    """Concatenate 'time' from each yearly file to a single 1D array aligned with multi-year sample index."""
    times = []
    for p in year_paths:
        with xr.open_dataset(p, engine="netcdf4", mask_and_scale=False) as ds:
            if "time" in ds:
                t = pd.to_datetime(ds["time"].values)
            else:
                n = int(ds.sizes["sample"])
                t = pd.date_range("2000-01-01", periods=n, freq="S")  # fallback (should not happen)
            times.append(t)
    return pd.to_datetime(np.concatenate(times, axis=0))


def make_day_grouped_splits(dc_indices, all_times, train_frac=0.70, val_frac=0.15):
    """
    Build chronological 70/15/15 splits grouped by day for leak-proof evaluation.
    Returns: train_idx, val_idx, test_idx  (multi-year indices)
    """
    dc_times = pd.to_datetime(all_times[dc_indices])
    dc_days  = pd.to_datetime(dc_times.normalize().values)
    df = pd.DataFrame({"sample": dc_indices, "day": dc_days.values})
    unique_days = np.array(sorted(df["day"].unique()))
    n_days = len(unique_days)
    cut1 = int(round(train_frac * n_days))
    cut2 = int(round((train_frac + val_frac) * n_days))
    train_days = set(unique_days[:cut1])
    val_days   = set(unique_days[cut1:cut2])
    test_days  = set(unique_days[cut2:])
    train_idx = df.loc[df["day"].isin(train_days), "sample"].to_numpy()
    val_idx   = df.loc[df["day"].isin(val_days),   "sample"].to_numpy()
    test_idx  = df.loc[df["day"].isin(test_days),  "sample"].to_numpy()
    train_idx.sort(); val_idx.sort(); test_idx.sort()
    return train_idx, val_idx, test_idx, {
        "n_days": n_days,
        "train_days": len(train_days),
        "val_days": len(val_days),
        "test_days": len(test_days)
    }


def compute_mae_mse(y_true, y_pred):
    """
    y_true: (N,2)
    y_pred: (N,2) or (2,) broadcastable
    Returns per-component and averaged metrics.
    """
    err = y_pred - y_true
    mae_per = np.mean(np.abs(err), axis=0)
    mse_per = np.mean(err**2, axis=0)
    mae_avg = float(np.mean(mae_per))
    mse_avg = float(np.mean(mse_per))
    return {
        "mae_meanBT": float(mae_per[0]),
        "mae_stdBT" : float(mae_per[1]),
        "mae_avg"   : mae_avg,
        "mse_meanBT": float(mse_per[0]),
        "mse_stdBT" : float(mse_per[1]),
        "mse_avg"   : mse_avg,
    }


# -----------------------
# Main
# -----------------------
def main():
    # Load index subset (cold 2024) and corresponding targets (N,2)
    dc_idx_2024 = np.load(idx_train_path)      # global multi-year indices for 2024-cold subset
    tgt_2024    = np.load(tgt_train_path)      # aligned targets: rows correspond 1:1 with dc_idx_2024

    assert tgt_2024.ndim == 2 and tgt_2024.shape[1] == 2, \
        f"Expected targets shape (N,2). Got {tgt_2024.shape}"

    # Build chronological, day-grouped splits within the dc_idx_2024 subset
    all_times = get_multiyear_times(YEARS)
    tr_idx, va_idx, te_idx, info = make_day_grouped_splits(dc_idx_2024, all_times, train_frac=0.70, val_frac=0.15)

    # Map split indices (multi-year) back to row positions in dc_idx_2024
    # We create a lookup from global index -> row id
    idx_to_pos = {int(g): i for i, g in enumerate(dc_idx_2024)}
    tr_pos = np.array([idx_to_pos[i] for i in tr_idx], dtype=int)
    va_pos = np.array([idx_to_pos[i] for i in va_idx], dtype=int)
    te_pos = np.array([idx_to_pos[i] for i in te_idx], dtype=int)

    # Sanity
    assert len(tr_pos) + len(va_pos) + len(te_pos) == len(dc_idx_2024), "Split mismatch in counts."

    # Compute the constant baseline from TRAIN ONLY
    train_mean_vec = tgt_2024[tr_pos].mean(axis=0)   # shape (2,) -> [mean_of_means, mean_of_stds]

    # Evaluate on val/test (broadcast constant to each row)
    val_metrics  = compute_mae_mse(tgt_2024[va_pos], train_mean_vec)
    test_metrics = compute_mae_mse(tgt_2024[te_pos], train_mean_vec)

    # -----------------------------
    # Near-domain (cp20) evaluation
    # -----------------------------
    cp20_idx_all = np.load(CP20_IDX)  # (~1857,)
    cp20_tgt_all = np.load(CP20_TGT)  # (N_cp20, 2), aligned 1:1 with cp20_idx_all

    # Exclude any overlap with the q10 cold subset (dc_idx_2024)
    keep_mask = ~np.isin(cp20_idx_all, dc_idx_2024)
    num_overlap = int((~keep_mask).sum())
    cp20_idx = cp20_idx_all[keep_mask]
    cp20_tgt = cp20_tgt_all[keep_mask]

    # Optional: persist the disjoint near-domain set
    try:
        np.save(CP20_IDX_EXCL, cp20_idx)
        np.save(CP20_TGT_EXCL, cp20_tgt)
    except Exception:
        pass

    # Evaluate with the SAME constant prediction from the q10 train split
    cp20_metrics = compute_mae_mse(cp20_tgt, train_mean_vec)
    
    # Print report
    print("========== Baseline-0 (Mean Predictor) ==========")
    print(f"Samples total: {len(dc_idx_2024)} | train/val/test days: "
          f"{info['train_days']}/{info['val_days']}/{info['test_days']}")
    print(f"Train rows: {len(tr_pos)} | Val rows: {len(va_pos)} | Test rows: {len(te_pos)}")
    print("-----------------------------------------------")
    print(f"Constant prediction (from train mean): mean_BT={train_mean_vec[0]:.4f} K, std_BT={train_mean_vec[1]:.4f} K\n")

    # Report
    print("\n[NEAR-DOMAIN cp20] total={}, overlap_with_q10={}, kept={}".format(
        len(cp20_idx_all), num_overlap, len(cp20_idx)))
    print("Using constant from q10-train: mean_BT={:.4f} K, std_BT={:.4f} K".format(
        train_mean_vec[0], train_mean_vec[1]))
    
    def fmt(m): 
        return (f"MAE(mean,std,avg) = ({m['mae_meanBT']:.4f}, {m['mae_stdBT']:.4f}, {m['mae_avg']:.4f})  |  "
                f"MSE(mean,std,avg) = ({m['mse_meanBT']:.4f}, {m['mse_stdBT']:.4f}, {m['mse_avg']:.4f})")

    print("[VAL ]", fmt(val_metrics))
    print("[TEST]", fmt(test_metrics))

    def fmt_nd(m):
        return (f"MAE(mean,std,avg) = ({m['mae_meanBT']:.4f}, {m['mae_stdBT']:.4f}, {m['mae_avg']:.4f})  |  "
                f"MSE(mean,std,avg) = ({m['mse_meanBT']:.4f}, {m['mse_stdBT']:.4f}, {m['mse_avg']:.4f})")

    print("[CP20]", fmt_nd(cp20_metrics))

    # Save small JSON report (optional)
    out = {
        "constant_prediction": {
            "mean_BT": float(train_mean_vec[0]),
            "std_BT":  float(train_mean_vec[1]),
        },

        "splits_info": info,

        "counts": {
            "q10_total": int(len(dc_idx_2024)),
            "q10_train": int(len(tr_pos)),
            "q10_val":   int(len(va_pos)),
            "q10_test":  int(len(te_pos)),
            "cp20_total_raw": int(len(cp20_idx_all)),
            "cp20_overlap_w_q10": int(num_overlap),
            "cp20_kept_disjoint": int(len(cp20_idx)),
        },

        "metrics": {
            "q10_val":  val_metrics,
            "q10_test": test_metrics,
            "cp20":     cp20_metrics
        }
    }
    with open(REPORT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved report to {os.path.abspath(REPORT_JSON)}")

if __name__ == "__main__":
    main()

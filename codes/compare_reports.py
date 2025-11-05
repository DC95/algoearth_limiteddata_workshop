#!/usr/bin/env python3
"""
Normalize and compare metrics from heterogeneous JSON reports:
- ViT finetuned (custom 'report' dict with metrics.test_cold / metrics.near_domain_cp20)
- Baseline-0 (metrics: q10_val/q10_test/cp20)
- Random Forest (metrics_q10.test, near_domain_cp20.metrics)
- Tiny-CNN (metrics_q10.test, near_domain_cp20.metrics)

Outputs:
  - metrics_summary.csv
  - mae_mean.png, mae_std.png
  - mae_panels.png
"""

import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -------------------- helpers --------------------

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def _take_first(d, *keys, default=np.nan):
    """Return the first present key from d (case-sensitive), else default."""
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default

def _to_float(x):
    try:
        return float(x)
    except Exception:
        return np.nan

def _extract_metric_block(m):
    """
    Normalize many possible shapes, e.g.:
      {"mae_meanBT": 0.9, "mae_stdBT": 0.5}
      {"mae": {"mean": 0.9, "std": 0.5}, "rmse": {"mean": 1.1, "std": 0.71}}
      {"MAE": {"mean": ...}, "RMSE": {"mean": ...}}
      {"mse_mean": ..., "mse_std": ...}
    Returns dict with mae_meanBT, mae_stdBT, mse_meanBT, mse_stdBT.
    """
    import numpy as np

    def get_nested(d, *ks):
        cur = d
        for k in ks:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return np.nan
        return cur

    # flat variants
    mae_mean = m.get("mae_meanBT", m.get("mae_mean", m.get("MAE_mean", np.nan)))
    mae_std  = m.get("mae_stdBT",  m.get("mae_std",  m.get("MAE_std",  np.nan)))
    mse_mean = m.get("mse_meanBT", m.get("mse_mean", m.get("MSE_mean", np.nan)))
    mse_std  = m.get("mse_stdBT",  m.get("mse_std",  m.get("MSE_std",  np.nan)))
    rmse_mean = m.get("rmse_meanBT", m.get("rmse_mean", m.get("RMSE_mean", np.nan)))
    rmse_std  = m.get("rmse_stdBT",  m.get("rmse_std",  m.get("RMSE_std",  np.nan)))

    # nested dict variants (lower/upper)
    if np.isnan(mae_mean): mae_mean = get_nested(m, "mae", "mean")
    if np.isnan(mae_std):  mae_std  = get_nested(m, "mae", "std")
    if np.isnan(mse_mean): mse_mean = get_nested(m, "mse", "mean")
    if np.isnan(mse_std):  mse_std  = get_nested(m, "mse", "std")
    if np.isnan(rmse_mean): rmse_mean = get_nested(m, "rmse", "mean")
    if np.isnan(rmse_std):  rmse_std  = get_nested(m, "rmse", "std")

    if np.isnan(mae_mean): mae_mean = get_nested(m, "MAE", "mean")
    if np.isnan(mae_std):  mae_std  = get_nested(m, "MAE", "std")
    if np.isnan(mse_mean): mse_mean = get_nested(m, "MSE", "mean")
    if np.isnan(mse_std):  mse_std  = get_nested(m, "MSE", "std")
    if np.isnan(rmse_mean): rmse_mean = get_nested(m, "RMSE", "mean")
    if np.isnan(rmse_std):  rmse_std  = get_nested(m, "RMSE", "std")

    # prefer MSE; if missing but RMSE present, square it
    def f(x):
        try: return float(x)
        except: return np.nan
    mse_mean = f(mse_mean); mse_std = f(mse_std)
    rmse_mean = f(rmse_mean); rmse_std = f(rmse_std)
    if (not np.isfinite(mse_mean)) and np.isfinite(rmse_mean): mse_mean = rmse_mean ** 2
    if (not np.isfinite(mse_std))  and np.isfinite(rmse_std):  mse_std  = rmse_std ** 2

    return {
        "mae_meanBT": f(mae_mean),
        "mae_stdBT":  f(mae_std),
        "mse_meanBT": mse_mean,
        "mse_stdBT":  mse_std,
    }

def extract_from_vit(report):
    """
    ViT report with:
      report["metrics"]["test_cold"] and ["near_domain_cp20"],
      each containing nested mae/rmse blocks with mean/std.
    """
    out = {"model": "vit_finetuned"}
    metrics = report.get("metrics", {})
    test_blk = metrics.get("test_cold", metrics.get("test", metrics.get("q10_test", {})))
    cp20_blk = metrics.get("near_domain_cp20", metrics.get("cp20", {}))

    test = _extract_metric_block(test_blk)
    cp20 = _extract_metric_block(cp20_blk)

    out.update({
        "q10_test_mae_mean": test["mae_meanBT"],
        "q10_test_mae_std":  test["mae_stdBT"],
        "q10_test_mse_mean": test["mse_meanBT"],
        "q10_test_mse_std":  test["mse_stdBT"],
        "cp20_mae_mean":     cp20["mae_meanBT"],
        "cp20_mae_std":      cp20["mae_stdBT"],
        "cp20_mse_mean":     cp20["mse_meanBT"],
        "cp20_mse_std":      cp20["mse_stdBT"],
    })
    return out

def extract_from_baseline0(report):
    """
    Baseline-0 structure:
    {
      "metrics": {
        "q10_val": {...}, "q10_test": {...}, "cp20": {...}
      }, ...
    }
    """
    out = {"model": "baseline0_mean"}
    M = report.get("metrics", {})
    test = _extract_metric_block(M.get("q10_test", {}))
    cp20 = _extract_metric_block(M.get("cp20", {}))

    out.update({
        "q10_test_mae_mean": test["mae_meanBT"],
        "q10_test_mae_std":  test["mae_stdBT"],
        "q10_test_mse_mean": test["mse_meanBT"],
        "q10_test_mse_std":  test["mse_stdBT"],
        "cp20_mae_mean":     cp20["mae_meanBT"],
        "cp20_mae_std":      cp20["mae_stdBT"],
        "cp20_mse_mean":     cp20["mse_meanBT"],
        "cp20_mse_std":      cp20["mse_stdBT"],
    })
    return out

def extract_from_rf(report):
    """
    RF structure:
    {
      "metrics_q10": {"val": {...}, "test": {...}},
      "near_domain_cp20": {"metrics": {...}}
    }
    """
    out = {"model": "baseline1_rf"}
    test = _extract_metric_block(report.get("metrics_q10", {}).get("test", {}))
    cp20 = _extract_metric_block(report.get("near_domain_cp20", {}).get("metrics", {}))
    out.update({
        "q10_test_mae_mean": test["mae_meanBT"],
        "q10_test_mae_std":  test["mae_stdBT"],
        "q10_test_mse_mean": test["mse_meanBT"],
        "q10_test_mse_std":  test["mse_stdBT"],
        "cp20_mae_mean":     cp20["mae_meanBT"],
        "cp20_mae_std":      cp20["mae_stdBT"],
        "cp20_mse_mean":     cp20["mse_meanBT"],
        "cp20_mse_std":      cp20["mse_stdBT"],
    })
    return out

def extract_from_tinycnn(report):
    """
    Tiny-CNN structure:
    {
      "metrics_q10": {"val": {...}, "test": {...}},
      "near_domain_cp20": {"metrics": {...}}
    }
    """
    out = {"model": "baseline2_tinycnn"}
    test = _extract_metric_block(report.get("metrics_q10", {}).get("test", {}))
    cp20 = _extract_metric_block(report.get("near_domain_cp20", {}).get("metrics", {}))
    out.update({
        "q10_test_mae_mean": test["mae_meanBT"],
        "q10_test_mae_std":  test["mae_stdBT"],
        "q10_test_mse_mean": test["mse_meanBT"],
        "q10_test_mse_std":  test["mse_stdBT"],
        "cp20_mae_mean":     cp20["mae_meanBT"],
        "cp20_mae_std":      cp20["mae_stdBT"],
        "cp20_mse_mean":     cp20["mse_meanBT"],
        "cp20_mse_std":      cp20["mse_stdBT"],
    })
    return out

def add_rmse(df):
    df["q10_test_rmse_mean"] = np.sqrt(df["q10_test_mse_mean"])
    df["q10_test_rmse_std"]  = np.sqrt(df["q10_test_mse_std"])
    df["cp20_rmse_mean"]     = np.sqrt(df["cp20_mse_mean"])
    df["cp20_rmse_std"]      = np.sqrt(df["cp20_mse_std"])
    return df

def barplot(df, cols, title, out_png, ylabel):
    models = df["model"].tolist()
    x = np.arange(len(models))
    width = 0.35

    plt.figure(figsize=(9,4.5))
    for i, (label, col) in enumerate(cols):
        vals = df[col].values
        offset = (i - (len(cols)-1)/2) * width
        plt.bar(x + offset, vals, width, label=label)
    plt.xticks(x, models, rotation=15, ha="right")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()
    print(f"Saved {out_png}")

def two_panel(df):
    fig, axes = plt.subplots(1, 2, figsize=(11,4.5), sharey=False)
    x = np.arange(len(df))
    width = 0.35

    # Panel A: MAE Mean BT
    ax = axes[0]
    ax.bar(x - width/2, df["q10_test_mae_mean"], width, label="q10 Test")
    ax.bar(x + width/2, df["cp20_mae_mean"], width, label="CP20")
    ax.set_title("MAE (Mean BT)")
    ax.set_ylabel("Kelvin")
    ax.set_xticks(x, df["model"], rotation=15, ha="right")
    ax.legend()

    # Panel B: MAE Std BT
    ax = axes[1]
    ax.bar(x - width/2, df["q10_test_mae_std"], width, label="q10 Test")
    ax.bar(x + width/2, df["cp20_mae_std"], width, label="CP20")
    ax.set_title("MAE (Std BT)")
    ax.set_xticks(x, df["model"], rotation=15, ha="right")
    ax.legend()

    fig.tight_layout()
    fig.savefig("/p/scratch/exaww/chatterjee1/algoearth/plots/mae_panels.png", dpi=200)
    plt.close(fig)
    print("Saved mae_panels.png")

# -------------------- main --------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vit",       type=str, help="ViT finetuned report (JSON)")
    ap.add_argument("--baseline0", type=str, help="Baseline-0 report (JSON)")
    ap.add_argument("--rf",        type=str, help="Random Forest report (JSON)")
    ap.add_argument("--tinycnn",   type=str, help="Tiny-CNN report (JSON)")
    ap.add_argument("--out_csv",   type=str, default="metrics_summary.csv")
    args = ap.parse_args()

    rows = []

    if args.baseline0 and os.path.exists(args.baseline0):
        rows.append(extract_from_baseline0(load_json(args.baseline0)))
    if args.rf and os.path.exists(args.rf):
        rows.append(extract_from_rf(load_json(args.rf)))
    if args.tinycnn and os.path.exists(args.tinycnn):
        rows.append(extract_from_tinycnn(load_json(args.tinycnn)))
    if args.vit and os.path.exists(args.vit):
        rows.append(extract_from_vit(load_json(args.vit)))

    if not rows:
        raise SystemExit("No valid reports found. Provide at least one JSON path.")

    df = pd.DataFrame(rows)

    # Order models nicely if present
    order = [m for m in ["baseline0_mean", "baseline1_rf", "baseline2_tinycnn", "vit_finetuned"]
             if m in set(df["model"])]
    df["model"] = pd.Categorical(df["model"], categories=order, ordered=True)
    df = df.sort_values("model").reset_index(drop=True)
    for _, row in df.iterrows():
        miss = [k for k in ["q10_test_mae_mean","q10_test_mae_std","cp20_mae_mean","cp20_mae_std"]
                if not np.isfinite(row.get(k, np.nan))]
        if miss:
            print(f"[WARN] Missing metrics for model '{row['model']}': {miss}")

    df = add_rmse(df)
    df.to_csv(args.out_csv, index=False)
    print(f"Saved {args.out_csv}")

    # Plots
    barplot(df,
            [("q10 Test", "q10_test_mae_mean"), ("CP20", "cp20_mae_mean")],
            "MAE (Mean BT) — q10 Test vs CP20",
            "/p/scratch/exaww/chatterjee1/algoearth/plots/mae_mean.png",
            "MAE (K)")
    barplot(df,
            [("q10 Test", "q10_test_mae_std"), ("CP20", "cp20_mae_std")],
            "MAE (Std BT) — q10 Test vs CP20",
            "/p/scratch/exaww/chatterjee1/algoearth/plots/mae_std.png",
            "MAE (K)")
    two_panel(df)

if __name__ == "__main__":
    main()
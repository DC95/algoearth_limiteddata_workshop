
#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Fine-tune ViT-S (pretrained with DINO) to regress BT mean and std (Kelvin) on cold DC scenes (2024).
- Uses 2020–2023 normalization (mu, sigma).
- Chronological day-grouped split on the 958 cold DC samples (leak-proof).
- Stage-1: linear head; Stage-2: unfreeze last block.
- Evaluates on held-out cold test set and near-domain generalization (cp20).
"""

import os
import math
import time
import json
import numpy as np
import pandas as pd
import xarray as xr
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr

# -----------------------
# CONFIG (edit as needed)
# -----------------------
# Data
YEARS = [
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2020.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2021.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2022.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2023.nc',
    '/p/project1/exaww/chatterjee1/dataset/warmworld_datasets/msgobs_108_randcrops_2024.nc',
]
NC_2024 = YEARS[-1]

# Indices/targets for the 10th-percentile cold DC set (958 samples)
COLD_DIR = "/p/scratch/exaww/chatterjee1/algoearth/plots/"
IDX_958  = os.path.join(COLD_DIR, "dc_indices_2024_cold.npy")     # 958 sample indices (global multiyear space)
TGT_958  = os.path.join(COLD_DIR, "dc_targets_2024_meanstd.npy")      # q10 targets in Kelvin (global-aligned)
CUTOFF_10 = os.path.join(COLD_DIR, "dc_q10_cold_cutoff_2024.npy") # [220.1] K stored earlier (not strictly needed)

# Near-domain generalization (cp20) — your provided files
CP20_IDX = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_cold_cp20.npy"
CP20_TGT = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd_cp20.npy"
CP20_META_PKL = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_table_2024_cold_cp20.pkl"

# Pretrained checkpoint (DINO)
CKPT = "/p/scratch/exaww/chatterjee1/algoearth/pretrained_weights/checkpoint.pth"
ARCH = "vit_small"   # your DINO arch (after "deit"->"vit" rename)
PATCH = 16
IN_CHANS = 1
USE_TEACHER = True    # load teacher EMA weights if present

# Normalization from 2020–2023 pretraining
MU_PRE, SIG_PRE = 270.585, 17.378

# Training hyperparams
BATCH_TRAIN = 16
BATCH_EVAL  = 128
EPOCHS_HEAD = 20          # Stage-1 (head only)
EPOCHS_LAST = 15          # Stage-2 (last block + head)
LR_HEAD     = 1e-3
WD_HEAD     = 1e-4
LR_LAST     = 5e-5
WD_LAST     = 1e-5
NUM_WORKERS = 0
SEED = 42

# Outputs
OUT_DIR = "/p/scratch/exaww/chatterjee1/algoearth/finetuned_models/"
os.makedirs(OUT_DIR, exist_ok=True)
MODEL_OUT = os.path.join(OUT_DIR, "vits_dc2024_meanstd_finetuned.pth")
REPORT_JSON = os.path.join(OUT_DIR, "vits_dc2024_meanstd_report.json")
SPLIT_DIR = COLD_DIR  # save splits alongside previous artifacts

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🧠 Using device: {device}")


# ---------------------------------
# Utilities
# ---------------------------------
def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def get_multiyear_times(year_paths):
    """Concatenate 'time' from each yearly file to a single 1D array aligned with multi-year sample index."""
    times = []
    for p in year_paths:
        with xr.open_dataset(p, engine="netcdf4", mask_and_scale=False) as ds:
            if "time" in ds:
                t = pd.to_datetime(ds["time"].values)
            else:
                # Fallback: if 'time' missing, fabricate monotonic timestamps (should not happen here)
                n = int(ds.sizes["sample"])
                t = pd.date_range("2000-01-01", periods=n, freq="S")  # dummy
            times.append(t)
    return pd.to_datetime(np.concatenate(times, axis=0))

def make_day_grouped_splits(dc_indices, all_times, train_frac=0.70, val_frac=0.15):
    """
    Build chronological 70/15/15 splits grouped by day for leak-proof evaluation.
    dc_indices: np.ndarray of shape (N_dc,), indices in the multi-year sample space.
    all_times : DatetimeIndex of shape (N_total,), for all samples in the multi-year space.
    Returns: train_idx, val_idx, test_idx (numpy arrays of sample indices).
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
    return train_idx, val_idx, test_idx, {"n_days": n_days,
                                          "train_days": len(train_days),
                                          "val_days": len(val_days),
                                          "test_days": len(test_days)}

# ---------------------------------
# Dataset
# ---------------------------------
class MSGQ10Dataset(Dataset):
    """
    Reads NC (2024) once; 'indices' are GLOBAL sample ids in the multi-year space.
    'targets' must be aligned 1:1 by position with 'indices'.
    """
    def __init__(self, nc_2024_path, indices, targets, mu, sig, years_for_offset):
        super().__init__()
        self.ds = xr.open_dataset(nc_2024_path, engine="netcdf4", mask_and_scale=False)
        self.imgs = self.ds["sample_data"].astype("float32")  # (sample, y, x)

        # compute 2024 local index mapping
        n_24 = int(self.imgs.sizes["sample"])
        offset_2024 = 0
        for p in years_for_offset:
            with xr.open_dataset(p, engine="netcdf4", mask_and_scale=False) as ds_y:
                offset_2024 += int(ds_y.sizes["sample"])

        indices = np.asarray(indices, dtype=int)
        in_2024 = (indices >= offset_2024) & (indices < offset_2024 + n_24)
        if not np.all(in_2024):
            # remove any that don't map to 2024 (shouldn't happen for your splits)
            keep = np.where(in_2024)[0]
            indices = indices[keep]
            targets = np.asarray(targets)[keep]

        self.indices_global = indices
        self.indices_local  = indices - offset_2024
        self.targets        = np.asarray(targets, dtype=np.float32)

        assert len(self.indices_local) == len(self.targets), "indices/targets length mismatch"
        self.mu, self.sig = float(mu), float(sig)

    def __len__(self):
        return len(self.indices_local)

    def __getitem__(self, i):
        loc = int(self.indices_local[i])
        x = (self.imgs.isel(sample=loc).values - self.mu) / self.sig
        x = torch.from_numpy(x).unsqueeze(0)  # (1,H,W)
        y = torch.tensor(self.targets[i], dtype=torch.float32)
        return x, y

# ---------------------------------
# Model
# ---------------------------------
def build_vit_regressor(arch, patch, in_chans, ckpt_path, use_teacher=True):
    import vision_transformer as vits  # your module
    vit = vits.__dict__[arch](patch_size=patch, in_chans=in_chans)  # assumes in_chans is supported
    embed_dim = vit.embed_dim

    class ViTRegressor(nn.Module):
        def __init__(self, vit, embed_dim):
            super().__init__()
            self.vit = vit
            self.head = nn.Linear(embed_dim, 2)

        def forward(self, x):
            feats = self.vit.forward_features(x) if hasattr(self.vit, "forward_features") else self.vit(x)
            return self.head(feats)  # [B, 2]

    model = ViTRegressor(vit, embed_dim)

    # load pretrained
    ckpt = torch.load(ckpt_path, map_location="cpu")
    root = "teacher" if use_teacher else "student"
    pre = ckpt[root] if root in ckpt else ckpt

    # strip 'backbone.' prefix
    new_state = {}
    for k, v in pre.items():
        if k.startswith("backbone."):
            nk = k.replace("backbone.", "")
            new_state[nk] = v

    # handle in_chans mismatch if any
    pe_key = "patch_embed.proj.weight"
    if pe_key in new_state:
        w = new_state[pe_key]
        # w: [out, in_chans_pre, p, p]
        in_chans_pre = w.shape[1]
        if in_chans_pre == 3 and in_chans == 1:
            new_state[pe_key] = w.mean(dim=1, keepdim=True)
        elif in_chans_pre == 1 and in_chans == 3:
            new_state[pe_key] = w.repeat(1, 3, 1, 1)

    missing, unexpected = model.vit.load_state_dict(new_state, strict=False)
    print("Loaded backbone weights. Missing:", missing, "Unexpected:", unexpected)
    return model

# ---------------------------------
# Train / Eval
# ---------------------------------
def mae(pred, tgt):
    return torch.mean(torch.abs(pred - tgt)).item()

def rmse(pred, tgt):
    return torch.sqrt(torch.mean((pred - tgt) ** 2)).item()

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    P, T = [], []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        p = model(x)  # [B,2] Kelvin
        P.append(p.cpu().numpy()); T.append(y.cpu().numpy())
    P = np.concatenate(P, axis=0); T = np.concatenate(T, axis=0)  # [N,2]

    mae_all  = np.mean(np.abs(P - T), axis=0)     # [2]
    rmse_all = np.sqrt(np.mean((P - T) ** 2, axis=0))  # [2]

    # Spearman per-dimension
    try:
        rho_mean = spearmanr(P[:,0], T[:,0])[0]
        rho_std  = spearmanr(P[:,1], T[:,1])[0]
    except Exception:
        rho_mean, rho_std = np.nan, np.nan

    return {
        "mae":   {"mean": float(mae_all[0]),  "std": float(mae_all[1])},
        "rmse":  {"mean": float(rmse_all[0]), "std": float(rmse_all[1])},
        "rho":   {"mean": float(rho_mean),    "std": float(rho_std)},
        "n":     int(P.shape[0])
    }

def train_one_epoch(model, loader, opt, device, y_mu_t, y_std_t):
    model.train()
    total_maeK, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)           # y: [B,2] in Kelvin
        y_z = (y - y_mu_t) / y_std_t                # standardize
        pred = model(x)                              # [B,2] in Kelvin
        pred_z = (pred - y_mu_t) / y_std_t
        loss = torch.mean((pred_z - y_z) ** 2)       # MSE in z-space (balanced dims)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        # log MAE in Kelvin
        total_maeK += torch.sum(torch.abs(pred - y)).item()
        n += y.numel()
    return total_maeK / max(n, 1)


# ---------------------------------
# Main
# ---------------------------------
def main():
    set_seed(SEED)

    # 1) Load 958 cold indices/targets (GLOBAL indices + position-aligned targets)
    dc_idx_2024 = np.load(IDX_958)          # shape (958,), GLOBAL indices
    y_full_958  = np.load(TGT_958)          # shape (958,), aligned to dc_idx_2024 ORDER

    # all multiyear times (to split by day)
    all_times = get_multiyear_times(YEARS)

    # Map global index -> position inside the 958-array
    pos_of = {int(g): i for i, g in enumerate(dc_idx_2024)}

    # 2) Chronological day-grouped splits (70/15/15) — returns GLOBAL indices
    train_idx, val_idx, test_idx, day_info = make_day_grouped_splits(dc_idx_2024, all_times)

    # Save splits
    np.save(os.path.join(SPLIT_DIR, "dc2024_cold_train_idx.npy"), train_idx)
    np.save(os.path.join(SPLIT_DIR, "dc2024_cold_val_idx.npy"),   val_idx)
    np.save(os.path.join(SPLIT_DIR, "dc2024_cold_test_idx.npy"),  test_idx)

    print(f"[Splits] Days: {day_info['n_days']} -> train/val/test day-counts: "
          f"{day_info['train_days']}/{day_info['val_days']}/{day_info['test_days']}")
    print(f"[Splits] Samples (cold DC) train/val/test: {len(train_idx)}/{len(val_idx)}/{len(test_idx)}")

    # --- NEW: align targets (Kelvin) to each split using the global->position map ---
    def align_targets(subset_global_idx, y_all, pos_map):
        pos = np.array([pos_map[int(g)] for g in subset_global_idx], dtype=int)
        return y_all[pos]

    train_tgt = align_targets(train_idx, y_full_958, pos_of)
    val_tgt   = align_targets(val_idx,   y_full_958, pos_of)
    test_tgt  = align_targets(test_idx,  y_full_958, pos_of)
    
    # Per-dim stats
    print("Cold train BTmean stats (min/mean/std/max):",
          float(train_tgt[:,0].min()), float(train_tgt[:,0].mean()), float(train_tgt[:,0].std()), float(train_tgt[:,0].max()))
    print("Cold train BTstd  stats (min/mean/std/max):",
          float(train_tgt[:,1].min()), float(train_tgt[:,1].mean()), float(train_tgt[:,1].std()), float(train_tgt[:,1].max()))
    print("Cold val   BTmean stats (min/mean/std/max):",
          float(val_tgt[:,0].min()),   float(val_tgt[:,0].mean()),   float(val_tgt[:,0].std()),   float(val_tgt[:,0].max()))
    print("Cold val   BTstd  stats (min/mean/std/max):",
          float(val_tgt[:,1].min()),   float(val_tgt[:,1].mean()),   float(val_tgt[:,1].std()),   float(val_tgt[:,1].max()))

    # Naïve medians per-dimension
    val_med = np.median(val_tgt, axis=0)  # [2]
    mae_naive = np.mean(np.abs(val_tgt - val_med), axis=0)  # [2]
    print(f"Naïve median → Val MAE (mean/std) = {mae_naive[0]:.3f}/{mae_naive[1]:.3f} K")

    
    # Standardization params (fit on train)
    y_mu  = train_tgt.mean(axis=0).astype(np.float32)   # [2]
    y_std = (train_tgt.std(axis=0) + 1e-8).astype(np.float32)
    y_mu_t  = torch.from_numpy(y_mu).to(device)
    y_std_t = torch.from_numpy(y_std).to(device)
    
    print(f"Target standardization (train): mean={y_mu.tolist()} std={y_std.tolist()}")
    
    
    # 3) Build datasets/loaders (datasets expect indices + position-aligned targets)
    years_before_2024 = YEARS[:-1]
    train_ds = MSGQ10Dataset(NC_2024, train_idx, train_tgt, MU_PRE, SIG_PRE, years_for_offset=years_before_2024)
    val_ds   = MSGQ10Dataset(NC_2024, val_idx,   val_tgt,   MU_PRE, SIG_PRE, years_for_offset=years_before_2024)
    test_ds  = MSGQ10Dataset(NC_2024, test_idx,  test_tgt,  MU_PRE, SIG_PRE, years_for_offset=years_before_2024)

    print(f"train_ds: {len(train_ds)} samples | first sample target (mean/std): {train_tgt[0,0]:.2f}/{train_tgt[0,1]:.2f} K")
    print(f"val_ds:   {len(val_ds)} samples | first sample target (mean/std): {val_tgt[0,0]:.2f}/{val_tgt[0,1]:.2f} K")

    pin_memory = (device.type == "cuda")
    dl_train = DataLoader(train_ds, batch_size=BATCH_TRAIN, shuffle=True,
                      num_workers=NUM_WORKERS, pin_memory=pin_memory, drop_last=False)
    dl_val   = DataLoader(val_ds,   batch_size=BATCH_EVAL, shuffle=False,
                      num_workers=NUM_WORKERS, pin_memory=pin_memory)
    dl_test  = DataLoader(test_ds,  batch_size=BATCH_EVAL, shuffle=False,
                      num_workers=NUM_WORKERS, pin_memory=pin_memory)

    # 4) Near-domain generalization (cp20) — EXCLUDE overlap with q10 and keep targets position-aligned
    cp20_idx_all = np.load(CP20_IDX)    # shape (~1857,)
    cp20_tgt_all = np.load(CP20_TGT)    # same length, aligned to cp20_idx_all order
    keep_mask = ~np.isin(cp20_idx_all, dc_idx_2024)  # drop q10 overlaps
    num_overlap = int((~keep_mask).sum())

    cp20_idx = cp20_idx_all[keep_mask]
    cp20_tgt = cp20_tgt_all[keep_mask]

    print(f"[Near-domain] cp20 total={len(cp20_idx_all)} | overlap with 10th-pct cold set={num_overlap} | kept={len(cp20_idx)}")
    assert len(np.intersect1d(cp20_idx, dc_idx_2024)) == 0, "cp20 still overlaps with q10!"

    # (optional) persist the disjoint cp20 set for reproducibility
    np.save(os.path.join(COLD_DIR, "dc_indices_2024_meanstd_cp20_excl_q10.npy"), cp20_idx)
    np.save(os.path.join(COLD_DIR, "dc_targets_2024_meanstd_cp20_excl_q10.npy"), cp20_tgt)

    cp20_ds  = MSGQ10Dataset(NC_2024, cp20_idx, cp20_tgt, MU_PRE, SIG_PRE, years_for_offset=years_before_2024)
    dl_cp20  = DataLoader(cp20_ds, batch_size=BATCH_EVAL, shuffle=False,
                      num_workers=NUM_WORKERS, pin_memory=pin_memory)
    print(f"[Near-domain] cp20 size (mapped to 2024): {len(cp20_ds)}")

    # 5) Build model and load DINO backbone
    model = build_vit_regressor(ARCH, PATCH, IN_CHANS, CKPT, use_teacher=USE_TEACHER)
    model.to(device)
    #loss_fn = nn.L1Loss()  # MAE in Kelvin
    
    
    # Initialize head near the data scale
    train_med = np.median(train_tgt, axis=0).astype(np.float32)  # [2] = (median_mean, median_std)
    with torch.no_grad():
        nn.init.zeros_(model.head.weight)
        model.head.bias[:] = torch.from_numpy(train_med).to(device)

    def get_lr(opt):
        for g in opt.param_groups:
            return g.get("lr", None)
    
    
    # ----------------------------
    # Stage-1: linear head only
    # ----------------------------
    for p in model.vit.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.head.parameters(), lr=LR_HEAD, weight_decay=WD_HEAD)

    best_val = float("inf"); best_state=None; patience=5; bad=0
    
    for epoch in range(EPOCHS_HEAD):
        t0 = time.time()
        tr_mae = train_one_epoch(model, dl_train, opt, device, y_mu_t, y_std_t)
        val = evaluate(model, dl_val, device)
        dt = time.time() - t0
        
        # composite criterion for early stop / model selection
        val_mae_scalar = val["mae"]["mean"] + val["mae"]["std"]  # simple composite
        
        print(
            f"[Head] Epoch {epoch:03d}/{EPOCHS_HEAD} | "
            f"Train MAE={tr_mae:.3f} | "
            f"Val MAE mean/std={val['mae']['mean']:.3f}/{val['mae']['std']:.3f} | "
            f"Val RMSE mean/std={val['rmse']['mean']:.3f}/{val['rmse']['std']:.3f} | "
            f"ρ mean/std={val['rho']['mean']:.3f}/{val['rho']['std']:.3f} | "
            f"LR={get_lr(opt):.2e} | {dt:.1f}s"
        )
        
        if val_mae_scalar + 1e-4 < best_val:
            best_val = val_mae_scalar; bad=0
            best_state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
            print(f"   ↳ ✓ new best (criterion={best_val:.3f})")
        else:
            bad += 1
            print(f"   ↳ no improvement ({bad}/{patience})")
            if bad >= patience:
                print(f"Early stop after {epoch} epochs."); break
    
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    # ----------------------------
    # Stage-2: unfreeze last block + head  (with early stopping)
    # ----------------------------
    for p in model.vit.blocks[-1].parameters():
        p.requires_grad = True
    params = list(model.head.parameters()) + list(model.vit.blocks[-1].parameters())
    opt2 = torch.optim.AdamW(params, lr=LR_LAST, weight_decay=WD_LAST)

    best_val2 = float("inf")
    best_state2 = None
    patience2, bad2 = 5, 0

    for epoch in range(EPOCHS_LAST):
        t0 = time.time()
        tr_mae = train_one_epoch(model, dl_train, opt2, device, y_mu_t, y_std_t)
        val = evaluate(model, dl_val, device)
        dt = time.time() - t0

        val_scalar2 = val["mae"]["mean"] + val["mae"]["std"]
        print(f"[LastBlk] Epoch {epoch:03d}/{EPOCHS_LAST}  "
            f"Train MAE={tr_mae:.3f} | "
            f"Val MAE mean/std={val['mae']['mean']:.3f}/{val['mae']['std']:.3f}  "
            f"(RMSE mean/std={val['rmse']['mean']:.3f}/{val['rmse']['std']:.3f}, "
            f"ρ mean/std={val['rho']['mean']:.3f}/{val['rho']['std']:.3f}) | {dt:.1f}s")

        if val_scalar2 + 1e-3 < best_val2:
            best_val2 = val_scalar2
            bad2 = 0
            best_state2 = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            print(f"   ↳ ✓ new best (criterion={best_val2:.3f})")
        else:
            bad2 += 1
            print(f"   ↳ no improvement ({bad2}/{patience2})")
            if bad2 >= patience2:
                print(f"Early stop Stage-2 after {epoch+1} epochs.")
                break

    # Always restore the best Stage-2 weights if we have them
    if best_state2 is not None:
        model.load_state_dict(best_state2, strict=True)

    # ----------------------------
    # Choose the truly best of Stage-1 vs Stage-2
    # ----------------------------
    # Re-evaluate Stage-1 best state on val
    model.load_state_dict(best_state, strict=True)  # stage-1 best
    val_head = evaluate(model, dl_val, device)
    crit_head = val_head["mae"]["mean"] + val_head["mae"]["std"]

    # Re-evaluate Stage-2 best state on val
    model.load_state_dict(best_state2 if best_state2 is not None else best_state, strict=True)
    val_last = evaluate(model, dl_val, device)
    crit_last = val_last["mae"]["mean"] + val_last["mae"]["std"]

    # Keep the better one
    if crit_head <= crit_last:
        print(f"→ Keeping Stage-1 model (val criterion {crit_head:.3f} ≤ {crit_last:.3f})")
        model.load_state_dict(best_state, strict=True)
    else:
        print(f"→ Keeping Stage-2 model (val criterion {crit_last:.3f} < {crit_head:.3f})")
        model.load_state_dict(best_state2, strict=True)

    # 6) Final evaluation
    test_metrics = evaluate(model, dl_test, device)
    cp20_metrics = evaluate(model, dl_cp20, device)

    print("\n=== Final Evaluation (Kelvin) ===")
    test = test_metrics; cp20 = cp20_metrics
    print(f"Cold DC Test  | MAE mean={test['mae']['mean']:.3f}, std={test['mae']['std']:.3f} | "
          f"RMSE mean={test['rmse']['mean']:.3f}, std={test['rmse']['std']:.3f} | "
          f"ρ mean={test['rho']['mean']:.3f}, std={test['rho']['std']:.3f} | n={test['n']}")
    print(f"Near-domain   | MAE mean={cp20['mae']['mean']:.3f}, std={cp20['mae']['std']:.3f} | "
          f"RMSE mean={cp20['rmse']['mean']:.3f}, std={cp20['rmse']['std']:.3f} | "
          f"ρ mean={cp20['rho']['mean']:.3f}, std={cp20['rho']['std']:.3f} | n={cp20['n']}")

    # 7) Save model + report
    torch.save({
        "model": model.state_dict(),
        "arch": ARCH,
        "patch": PATCH,
        "in_chans": IN_CHANS,
        "mu": MU_PRE,
        "sigma": SIG_PRE,
        "splits": {
            "train_idx": os.path.join(SPLIT_DIR, "dc2024_cold_train_idx.npy"),
            "val_idx":   os.path.join(SPLIT_DIR, "dc2024_cold_val_idx.npy"),
            "test_idx":  os.path.join(SPLIT_DIR, "dc2024_cold_test_idx.npy"),
        }
    }, MODEL_OUT)

    report = {
        "model_path": MODEL_OUT,
        "metrics": {
            "test_cold": test_metrics,
            "near_domain_cp20": cp20_metrics
        },
        "splits_info": {
            "train": int(len(train_idx)),
            "val":   int(len(val_idx)),
            "test":  int(len(test_idx)),
        },
        "day_info": day_info,
        "config": {
            "epochs_head": EPOCHS_HEAD,
            "epochs_last": EPOCHS_LAST,
            "lr_head": LR_HEAD,
            "wd_head": WD_HEAD,
            "lr_last": LR_LAST,
            "wd_last": WD_LAST,
            "batch_train": BATCH_TRAIN,
            "batch_eval": BATCH_EVAL
        }
    }
    with open(REPORT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n✅ Saved model to: {MODEL_OUT}")
    print(f"📝 Report JSON:   {REPORT_JSON}")

if __name__ == "__main__":
    main()


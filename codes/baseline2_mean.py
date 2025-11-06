#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import xarray as xr
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from sklearn.metrics import mean_absolute_error, mean_squared_error
import math, json, os


# -----------------------
# Model
# -----------------------
class TinyCNN(nn.Module):
    """
    Input : (B, 1, 128, 128) BT patch
    Output: (B, 2) → [mean_BT, std_BT]
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(128, 2)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.gap(x).view(x.size(0), -1)
        return self.fc(x)


# -----------------------
# Dataset
# -----------------------
class PatchDataset(Dataset):
    def __init__(self, nc_path, positions, targets, mu, sig):
        super().__init__()
        self.ds = xr.open_dataset(nc_path, engine="netcdf4", mask_and_scale=False)
        self.imgs = self.ds["sample_data"].astype("float32")
        self.positions = positions
        self.targets = targets.astype(np.float32)
        self.mu = mu
        self.sig = sig

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        loc = int(self.positions[i])
        patch = self.imgs.isel(sample=loc).values
        patch = (patch - self.mu) / (self.sig + 1e-6)
        x = torch.from_numpy(patch).unsqueeze(0)
        y = torch.from_numpy(self.targets[i])
        return x, y


# -----------------------
# Z-score handling for targets
# -----------------------
class ZScore:
    def __init__(self, y_train):
        self.mu = y_train.mean(axis=0)
        self.sig = y_train.std(axis=0) + 1e-6

    def encode(self, y):
        return (y - self.mu) / self.sig

    def decode(self, y):
        return y * self.sig + self.mu


# -----------------------
# Learning rate schedule
# -----------------------
def cosine_with_warmup(optimizer, *, warmup_steps, total_steps, base_lr):
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# -----------------------
# Training
# -----------------------
def train_cnn_with_zscore(model, train_loader, val_loader, device, y_train_np,
                          epochs=60, base_lr=3e-4, warmup_frac=0.1, patience=10):

    z = ZScore(y_train_np)  # fit on TRAIN targets
    loss_fn = nn.SmoothL1Loss(beta=1.0)

    model = model.to(device)
    opt = Adam(model.parameters(), lr=base_lr, weight_decay=1e-5)

    total_steps = epochs * len(train_loader)
    sched = cosine_with_warmup(opt, warmup_steps=int(warmup_frac*total_steps),
                               total_steps=total_steps, base_lr=base_lr)

    best_val = float("inf")
    best_state = None
    bad = 0
    step = 0

    for ep in range(epochs):

        # -------------------------
        # TRAIN  (loss in Z-space)
        # -------------------------
        model.train()
        train_losses = []
        for x,y in train_loader:
            x = x.to(device)
            y_z = torch.from_numpy(z.encode(y.numpy())).to(device)

            pred = model(x)
            loss = loss_fn(pred, y_z)

            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1

            train_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))

        # -------------------------
        # VALIDATION (loss in physical units)
        # -------------------------
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x,y in val_loader:
                x = x.to(device)
                pred_z = model(x).cpu().numpy()
                pred   = z.decode(pred_z)  # back to BT units
                err    = pred - y.numpy()
                val_losses.append((err**2).mean())

        val_mse = float(np.mean(val_losses))

        print(f"Epoch {ep:02d} | Train Loss (z): {train_loss:.4f} | Val MSE (phys): {val_mse:.4f}")

        # -------------------------
        # Early stopping
        # -------------------------
        if val_mse < best_val - 1e-4:
            best_val = val_mse
            best_state = {k:v.cpu().clone() for k,v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stop at epoch {ep}, best Val MSE: {best_val:.4f}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, z


# -----------------------
# Evaluation
# -----------------------
def evaluate_phys(model, loader, device, z):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device)
            pred = z.decode(model(x).cpu().numpy())
            preds.append(pred); trues.append(y.numpy())
    preds = np.vstack(preds); trues = np.vstack(trues)
    mae = mean_absolute_error(trues, preds, multioutput="raw_values")
    mse = mean_squared_error(trues, preds, multioutput="raw_values")
    return mae, mse


# -----------------------
# Data paths
# -----------------------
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

CP20_IDX = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_cold_cp20.npy"
CP20_TGT = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd_cp20.npy"

REPORT_JSON = "/p/scratch/exaww/chatterjee1/algoearth/plots/tinycnn_report.json"

# -----------------------
# 1) Convert global indices → local 2024 indices
# -----------------------
dc_idx_global = np.load(IDX)
tgt_2024 = np.load(TGT)

offset_2024 = int(dc_idx_global.min())
dc_idx_local = dc_idx_global - offset_2024

with xr.open_dataset(NC_2024, engine="netcdf4", mask_and_scale=False) as ds:
    time_2024 = pd.to_datetime(ds["time"].values)
    n_2024 = int(ds.sizes["sample"])

keep = (dc_idx_local >= 0) & (dc_idx_local < n_2024)
dc_idx_local = dc_idx_local[keep]
tgt_2024 = tgt_2024[keep]

# -----------------------
# 2) Day-grouped split (in 2024 only)
# -----------------------
days = time_2024[dc_idx_local].normalize()
df = pd.DataFrame({"idx": dc_idx_local, "day": days})
unique_days = np.array(sorted(df.day.unique()))
n = len(unique_days)
cut1, cut2 = int(0.70*n), int(0.85*n)

train_days = set(unique_days[:cut1])
val_days   = set(unique_days[cut1:cut2])
test_days  = set(unique_days[cut2:])

train_idx = df.loc[df.day.isin(train_days),"idx"].to_numpy()
val_idx   = df.loc[df.day.isin(val_days),"idx"].to_numpy()
test_idx  = df.loc[df.day.isin(test_days),"idx"].to_numpy()

train_idx.sort(); val_idx.sort(); test_idx.sort()

pos = {int(g):i for i,g in enumerate(dc_idx_local)}
train_pos = np.array([pos[i] for i in train_idx])
val_pos   = np.array([pos[i] for i in val_idx])
test_pos  = np.array([pos[i] for i in test_idx])

# -----------------------
# 3) Prepare loaders
# -----------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

train_ds = PatchDataset(NC_2024, train_idx, tgt_2024[train_pos], mu=270.585, sig=17.378)
val_ds   = PatchDataset(NC_2024, val_idx,   tgt_2024[val_pos],   mu=270.585, sig=17.378)
test_ds  = PatchDataset(NC_2024, test_idx,  tgt_2024[test_pos],  mu=270.585, sig=17.378)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=4)
test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False, num_workers=4)

# -----------------------
# 4) CP20 disjoint mapping
# -----------------------
cp20_idx_global = np.load(CP20_IDX)
cp20_tgt_all = np.load(CP20_TGT)

keep_mask = ~np.isin(cp20_idx_global, dc_idx_global)
cp20_idx_global = cp20_idx_global[keep_mask]
cp20_tgt_all = cp20_tgt_all[keep_mask]

cp20_idx_local = cp20_idx_global - offset_2024
in_2024 = (cp20_idx_local >= 0) & (cp20_idx_local < n_2024)
cp20_idx_local = cp20_idx_local[in_2024]
cp20_tgt = cp20_tgt_all[in_2024]

cp20_ds = PatchDataset(NC_2024, cp20_idx_local, cp20_tgt, mu=270.585, sig=17.378)
cp20_loader = DataLoader(cp20_ds, batch_size=32, shuffle=False, num_workers=4)

print(f"[CP20] total_raw={len(cp20_idx_global)} | kept={len(cp20_idx_local)}")


# -----------------------
# 5) Train model
# -----------------------
model = TinyCNN()
model, z = train_cnn_with_zscore(
    model, train_loader, val_loader, device, y_train_np=tgt_2024[train_pos]
)

mae_val, mse_val = evaluate_phys(model, val_loader, device, z)
mae_test, mse_test = evaluate_phys(model, test_loader, device, z)
mae_cp20, mse_cp20 = evaluate_phys(model, cp20_loader, device, z)

print("\n========== Tiny-CNN v2 (z-scored targets) ==========")
print(f"[VAL ] MAE=({mae_val[0]:.4f},{mae_val[1]:.4f})  MSE=({mse_val[0]:.4f},{mse_val[1]:.4f})")
print(f"[TEST] MAE=({mae_test[0]:.4f},{mae_test[1]:.4f})  MSE=({mse_test[0]:.4f},{mse_test[1]:.4f})")
print(f"[CP20] MAE=({mae_cp20[0]:.4f},{mae_cp20[1]:.4f})  MSE=({mse_cp20[0]:.4f},{mse_cp20[1]:.4f})")


# -----------------------
# 6) JSON report
# -----------------------
def pack(mae, mse):
    return {
        "mae_meanBT": float(mae[0]),
        "mae_stdBT":  float(mae[1]),
        "mae_avg":    float(np.mean(mae)),
        "mse_meanBT": float(mse[0]),
        "mse_stdBT":  float(mse[1]),
        "mse_avg":    float(np.mean(mse)),
    }

out = {
    "model": "baseline2_tinycnn_v2",
    "input_norm": {"mu": 270.585, "sig": 17.378},
    "target_zscore": {"mu": list(map(float, z.mu)), "sig": list(map(float, z.sig))},
    "counts_q10": {
        "total_rows": int(len(dc_idx_local)),
        "train_rows": int(len(train_idx)),
        "val_rows":   int(len(val_idx)),
        "test_rows":  int(len(test_idx)),
    },
    "metrics_q10": {
        "val":  pack(mae_val, mse_val),
        "test": pack(mae_test, mse_test),
    },
    "near_domain_cp20": {
        "counts": {
            "total_kept_disjoint": int(len(cp20_idx_local)),
        },
        "metrics": pack(mae_cp20, mse_cp20)
    }
}

with open(REPORT_JSON, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved Tiny-CNN report → {REPORT_JSON}")

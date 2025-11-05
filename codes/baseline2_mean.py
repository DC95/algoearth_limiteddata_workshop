import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import xarray as xr
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.optim import Adam
from sklearn.metrics import mean_absolute_error, mean_squared_error
import math


class TinyCNN(nn.Module):
    """
    Input : (B, 1, 128, 128) BT patch
    Output: (B, 2) → [mean_BT, std_BT]
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=5, stride=2, padding=2)   # (B,16,64,64)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, stride=2, padding=2)  # (B,32,32,32)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=5, stride=2, padding=2)  # (B,64,16,16)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=5, stride=2, padding=2) # (B,128,8,8)

        self.gap = nn.AdaptiveAvgPool2d(1)  # → (B,128,1,1)
        self.fc = nn.Linear(128, 2)         # regress mean & std

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.gap(x).view(x.size(0), -1)  # (B,128)
        return self.fc(x)


class PatchDataset(Dataset):
    """
    Returns normalized BT patches (1,128,128) and targets (2,)
    """
    def __init__(self, nc_path, positions, targets, mu, sig):
        super().__init__()
        self.ds = xr.open_dataset(nc_path, engine="netcdf4", mask_and_scale=False)
        self.imgs = self.ds["sample_data"].astype("float32")  # (sample,y,x)
        self.positions = positions
        self.targets = targets.astype(np.float32)
        self.mu = mu
        self.sig = sig

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, i):
        loc = int(self.positions[i])
        patch = self.imgs.isel(sample=loc).values  # (128,128)
        patch = (patch - self.mu) / (self.sig + 1e-6)
        x = torch.from_numpy(patch).unsqueeze(0)   # (1,128,128)
        y = torch.from_numpy(self.targets[i])      # (2,)
        return x, y


def train_model(model, train_loader, val_loader, device):
    model = model.to(device)
    opt = Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    for epoch in range(50):   # small dataset → ~20–40 epochs is enough
        model.train()
        for x,y in train_loader:
            x,y = x.to(device), y.to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            opt.zero_grad()
            loss.backward()
            opt.step()

        # --- validation ---
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x,y in val_loader:
                x,y = x.to(device), y.to(device)
                val_losses.append(loss_fn(model(x),y).item())
        print(f"Epoch {epoch:02d} | Val MSE: {sum(val_losses)/len(val_losses):.4f}")

    return model


def evaluate(model, loader, device):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device)
            pred = model(x).cpu().numpy()
            preds.append(pred)
            trues.append(y.numpy())
    preds = np.vstack(preds)
    trues = np.vstack(trues)
    mae = mean_absolute_error(trues, preds, multioutput="raw_values")
    mse = mean_squared_error(trues, preds, multioutput="raw_values")
    return mae, mse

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


class ZScore:
    def __init__(self, y_train: np.ndarray):
        self.mu = y_train.mean(axis=0)      # shape (2,)
        self.sig = y_train.std(axis=0) + 1e-6
    def encode(self, y):  # np -> torch ok if needed
        return (y - self.mu) / self.sig
    def decode(self, y):
        return y * self.sig + self.mu

def cosine_with_warmup(optimizer, warmup_steps, total_steps, base_lr):
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

def train_cnn_with_zscore(model, train_loader, val_loader, device, y_train_np,
                          epochs=60, base_lr=3e-4, warmup_frac=0.1, patience=10):
    z = ZScore(y_train_np)  # fit on TRAIN only
    loss_fn = nn.SmoothL1Loss(beta=1.0)
    model = model.to(device)
    opt = Adam(model.parameters(), lr=base_lr, weight_decay=1e-5)

    total_steps = epochs * len(train_loader)
    sched = cosine_with_warmup(opt, warmup_steps=int(warmup_frac*total_steps),
                               total_steps=total_steps, base_lr=base_lr)

    best_val = float("inf")
    best_state = None
    steps = 0
    bad = 0

    for ep in range(epochs):
        model.train()
        for x,y in train_loader:
            x = x.to(device)
            # z-score targets
            yz = torch.from_numpy(z.encode(y.numpy())).to(device)
            pred = model(x)
            loss = loss_fn(pred, yz)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step(); steps += 1

        # --- validation (report in physical units) ---
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x,y in val_loader:
                x = x.to(device)
                pred_z = model(x).cpu().numpy()                 # (B,2) in z-space
                pred   = z.decode(pred_z)                       # back to K
                err    = pred - y.numpy()
                val_losses.append((err**2).mean())              # average MSE over both comps
        val_mse = float(np.mean(val_losses))
        print(f"Epoch {ep:02d} | Val MSE (phys): {val_mse:.4f}")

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

def evaluate_phys(model, loader, device, z):
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for x,y in loader:
            x = x.to(device)
            pred_z = model(x).cpu().numpy()
            pred = z.decode(pred_z)
            preds.append(pred); trues.append(y.numpy())
    preds = np.vstack(preds); trues = np.vstack(trues)
    mae = mean_absolute_error(trues, preds, multioutput="raw_values")
    mse = mean_squared_error(trues, preds, multioutput="raw_values")
    return mae, mse

# --- helper to map global -> 2024 local positions (same as used in RF example)
def compute_offset_2024(year_paths):
    offset = 0
    for p in year_paths[:-1]:
        with xr.open_dataset(p, engine="netcdf4", mask_and_scale=False) as ds:
            offset += int(ds.sizes["sample"])
    with xr.open_dataset(year_paths[-1], engine="netcdf4", mask_and_scale=False) as ds:
        n_24 = int(ds.sizes["sample"])
    return offset, n_24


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

# ---------------- CP20 paths ----------------
CP20_IDX = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_indices_2024_cold_cp20.npy"
CP20_TGT = "/p/scratch/exaww/chatterjee1/algoearth/plots/dc_targets_2024_meanstd_cp20.npy"
REPORT_JSON = "/p/scratch/exaww/chatterjee1/algoearth/plots/tinycnn_report.json" 

dc_idx_2024 = np.load(IDX)
tgt_2024 = np.load(TGT) 

all_times = get_multiyear_times(YEARS)
train_idx, val_idx, test_idx = make_day_grouped_splits(dc_idx_2024, all_times)

# ---------------- CP20 disjoint set ----------------
cp20_idx_all = np.load(CP20_IDX)      # (~1857,)
cp20_tgt_all = np.load(CP20_TGT)      # (N_cp20, 2)
keep_mask    = ~np.isin(cp20_idx_all, dc_idx_2024)  # drop overlaps with q10
num_overlap  = int((~keep_mask).sum())
cp20_idx     = cp20_idx_all[keep_mask]
cp20_tgt     = cp20_tgt_all[keep_mask]

# map global indices → row positions in tgt_2024
pos = {int(g): i for i,g in enumerate(dc_idx_2024)}
train_pos = np.array([pos[i] for i in train_idx])
val_pos   = np.array([pos[i] for i in val_idx])
test_pos  = np.array([pos[i] for i in test_idx])

# map to 2024 local
offset_2024, n_24 = compute_offset_2024(YEARS)
in_2024 = (cp20_idx >= offset_2024) & (cp20_idx < offset_2024 + n_24)
cp20_idx = cp20_idx[in_2024]
cp20_tgt = cp20_tgt[in_2024]
cp20_pos_local = (cp20_idx - offset_2024).astype(int)

print(f"\n[NEAR-DOMAIN cp20] total_raw={len(cp20_idx_all)} | overlap_with_q10={num_overlap} | kept_in_2024={len(cp20_pos_local)}")

# assume you have train_pos, val_pos, test_pos, dc_idx_2024, tgt_2024 from earlier split
device = "cuda" if torch.cuda.is_available() else "cpu"

train_ds = PatchDataset(NC_2024, train_pos, tgt_2024[train_pos], mu=270.585, sig=17.378)
val_ds   = PatchDataset(NC_2024, val_pos,   tgt_2024[val_pos],   mu=270.585, sig=17.378)
test_ds  = PatchDataset(NC_2024, test_pos,  tgt_2024[test_pos],  mu=270.585, sig=17.378)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
val_loader   = DataLoader(val_ds,   batch_size=32, shuffle=False, num_workers=4)
test_loader  = DataLoader(test_ds,  batch_size=32, shuffle=False, num_workers=4)

# ---------------- CP20 loader (reuse same normalization of inputs) ----------------
cp20_ds = PatchDataset(NC_2024, cp20_pos_local, cp20_tgt, mu=270.585, sig=17.378)
cp20_loader = DataLoader(cp20_ds, batch_size=32, shuffle=False, num_workers=4)

model = TinyCNN()
'''
model = train_model(model, train_loader, val_loader, device)

mae_val, mse_val = evaluate(model, val_loader, device)
mae_test, mse_test = evaluate(model, test_loader, device)

print("\n========== Tiny-CNN Results ==========")
print(f"[VAL ] MAE(mean,std)=({mae_val[0]:.4f}, {mae_val[1]:.4f}), MSE(mean,std)=({mse_val[0]:.4f}, {mse_val[1]:.4f})")
print(f"[TEST] MAE(mean,std)=({mae_test[0]:.4f}, {mae_test[1]:.4f}), MSE(mean,std)=({mse_test[0]:.4f}, {mse_test[1]:.4f})")
'''

model, z = train_cnn_with_zscore(
    model, train_loader, val_loader, device, y_train_np=tgt_2024[train_pos],
    epochs=80, base_lr=3e-4, warmup_frac=0.1, patience=12
)

mae_val, mse_val   = evaluate_phys(model, val_loader, device, z)
mae_test, mse_test = evaluate_phys(model, test_loader, device, z)

# ---------------- Evaluate on CP20 (use same trained model + same z-scaler z) ----------------
mae_cp20, mse_cp20 = evaluate_phys(model, cp20_loader, device, z)

print("\n========== Tiny-CNN v2 (z-scored targets) ==========")
print(f"[VAL ] MAE(mean,std)=({mae_val[0]:.4f}, {mae_val[1]:.4f}), MSE(mean,std)=({mse_val[0]:.4f}, {mse_val[1]:.4f})")
print(f"[TEST] MAE(mean,std)=({mae_test[0]:.4f}, {mae_test[1]:.4f}), MSE(mean,std)=({mse_test[0]:.4f}, {mse_test[1]:.4f})")
print(f"[CP20] MAE(mean,std)=({mae_cp20[0]:.4f}, {mae_cp20[1]:.4f}), MSE(mean,std)=({mse_cp20[0]:.4f}, {mse_cp20[1]:.4f})")


# ---------------- Build JSON report ----------------
def pack_metrics_mae_mse(mae, mse):
    return {
        "mae_meanBT": float(mae[0]),
        "mae_stdBT":  float(mae[1]),
        "mae_avg":    float(np.mean(mae)),
        "mse_meanBT": float(mse[0]),
        "mse_stdBT":  float(mse[1]),
        "mse_avg":    float(np.mean(mse)),
    }

metrics_val   = pack_metrics_mae_mse(mae_val,  mse_val)
metrics_test  = pack_metrics_mae_mse(mae_test, mse_test)
metrics_cp20d = pack_metrics_mae_mse(mae_cp20, mse_cp20)

out = {
    "model": "baseline2_tinycnn_v2",
    "input_norm": {"mu": 270.585, "sig": 17.378},
    "target_zscore": {
        "mu": list(map(float, z.mu)),   # train-set target means (2,)
        "sig": list(map(float, z.sig)), # train-set target stds  (2,)
    },
    "counts_q10": {
        "total_rows": int(len(dc_idx_2024)),
        "train_rows": int(len(train_pos)),
        "val_rows":   int(len(val_pos)),
        "test_rows":  int(len(test_pos)),
    },
    "metrics_q10": {
        "val":  metrics_val,
        "test": metrics_test
    },
    "near_domain_cp20": {
        "counts": {
            "total_raw": int(len(cp20_idx_all)),
            "overlap_with_q10": int(num_overlap),
            "kept_disjoint_in_2024": int(len(cp20_pos_local)),
        },
        "metrics": metrics_cp20d
    }
}

import json, os
with open(REPORT_JSON, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nSaved Tiny-CNN report to {os.path.abspath(REPORT_JSON)}")
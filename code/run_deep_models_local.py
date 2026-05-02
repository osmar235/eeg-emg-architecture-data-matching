"""
run_deep_models_local.py
=========================

Train and evaluate three deep architectures (EEGNet CNN, Transformer encoder,
Graph attention network) on the cached WAY-EEG-GAL grasp-and-lift trials, using
PyTorch on CPU or GPU. Results are written to results/deep_metrics.csv with the
exact column layout the rest of the analysis pipeline (05_compare.py,
07_figures.py) expects.

------------------------------------------------------------
Setup (one-time, in a terminal at the project root)
------------------------------------------------------------
    python -m venv .venv
    .venv\Scripts\activate          # Windows
    # source .venv/bin/activate     # macOS / Linux
    pip install --upgrade pip
    pip install torch numpy pandas scikit-learn

If you have a CUDA GPU, install the CUDA build instead (one-line; visit
pytorch.org for the exact wheel for your CUDA version, e.g.):
    pip install torch --index-url https://download.pytorch.org/whl/cu121

------------------------------------------------------------
Run
------------------------------------------------------------
    # all 3 models x 2 tasks x 12 LOSO folds  (~ 30-90 min on CPU; ~5 min on GPU)
    python run_deep_models_local.py

    # subset
    python run_deep_models_local.py --models cnn transformer --tasks weight
    python run_deep_models_local.py --folds 1 2 3
    python run_deep_models_local.py --epochs 20 --batch-size 32

The script is resumable: completed (model, task, held_out_subject) rows are
skipped on subsequent runs. Delete results/deep_metrics.csv to start fresh.

------------------------------------------------------------
Cache layout expected
------------------------------------------------------------
    Second_dataset/cache_v2/P1.npz ... P12.npz
        eeg          float32 (n_trials, 32, 500)
        emg          float32 (n_trials,  5, 500)
        y_weight     int8    (n_trials,)   in {0,1,2}  -- 165, 330, 660 g
        y_surface    int8    (n_trials,)   in {0,1,2}  -- sandpaper, suede, silk
        valid_mask   bool    (n_trials,)
        ...

------------------------------------------------------------
"""
from __future__ import annotations
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

# --------------------------------------------------------------------------
# Paths -- edit if your project root differs from the script's location.
# --------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "code" else SCRIPT_DIR
CACHE_DIR = PROJECT_ROOT / "cache_v2"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
OUT_CSV = RESULTS_DIR / "deep_metrics.csv"

N_EEG = 32
N_EMG = 5
N_CHANNELS = N_EEG + N_EMG     # 37
N_SAMPLES = 500                # 1 second @ 500 Hz
N_CLASSES = 3

# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------

class EEGNet(nn.Module):
    """EEGNet (Lawhern 2018) extended to multimodal EEG+EMG input.

    Block 1: temporal convolution (F1 filters, kernel 1x64).
    Block 2: depthwise spatial convolution across all 37 channels (depth D).
    Block 3: separable temporal convolution (F2 filters, kernel 1x16).
    Each block followed by BN, ELU, average pooling, dropout. Final linear head.
    """
    def __init__(self, n_channels=N_CHANNELS, n_samples=N_SAMPLES,
                 n_classes=N_CLASSES, F1=16, D=2, F2=32, dropout=0.4):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv2 = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)
        self.conv3 = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)
        # Determine flattened size dynamically once
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            h = self.bn2(self.conv2(self.bn1(self.conv1(dummy))))
            h = self.pool1(h)
            h = self.bn3(self.conv3(h))
            h = self.pool2(h)
            self.flat = h.numel()
        self.fc = nn.Linear(self.flat, n_classes)

    def forward(self, x):                 # x: (B, 37, 500)
        x = x.unsqueeze(1)                # (B, 1, 37, 500)
        x = self.bn1(self.conv1(x))
        x = F.elu(self.bn2(self.conv2(x)))
        x = self.drop1(self.pool1(x))
        x = F.elu(self.bn3(self.conv3(x)))
        x = self.drop2(self.pool2(x))
        return self.fc(x.flatten(1))


class EEGTransformer(nn.Module):
    """Lightweight Transformer encoder over time-tokenized signal.

    Conv1d patch embedding splits the 500-sample window into n_tokens patches,
    each projected to d_model dims. A learnable CLS token is prepended; positional
    embedding is learnable. n_layers self-attention blocks; the CLS output feeds
    a linear classification head.
    """
    def __init__(self, n_channels=N_CHANNELS, n_samples=N_SAMPLES, n_classes=N_CLASSES,
                 n_tokens=25, d_model=128, n_heads=8, n_layers=4, dropout=0.2):
        super().__init__()
        stride = n_samples // n_tokens
        assert stride * n_tokens == n_samples, "n_tokens must divide n_samples"
        self.patch = nn.Conv1d(n_channels, d_model, kernel_size=stride, stride=stride)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, n_tokens + 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x):                       # (B, 37, 500)
        x = self.patch(x).transpose(1, 2)       # (B, n_tokens, d_model)
        cls = self.cls.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos
        x = self.encoder(x)
        return self.fc(self.norm(x[:, 0]))


class EEGGNN(nn.Module):
    """Graph attention network over 37 channels.

    Each channel produces a temporal-CNN embedding (per-channel stem). All-pairs
    self-attention over the 37 channel tokens implements a fully-connected graph
    with learnable, attention-weighted edges. Mean pooling across channels feeds
    a linear head.
    """
    def __init__(self, n_channels=N_CHANNELS, n_samples=N_SAMPLES, n_classes=N_CLASSES,
                 embed_dim=64, n_heads=4, n_layers=2, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 16, 16, stride=4), nn.ELU(),
            nn.Conv1d(16, 32, 8, stride=4),  nn.ELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.proj = nn.Linear(32, embed_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=embed_dim * 2,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.gat = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, n_classes)

    def forward(self, x):                       # (B, 37, 500)
        B, C, T = x.shape
        h = self.stem(x.reshape(B * C, 1, T)).squeeze(-1)  # (B*C, 32)
        h = self.proj(h.view(B, C, 32))                    # (B, C, embed)
        h = self.gat(h)
        return self.fc(self.norm(h.mean(1)))


MODELS = {"cnn": EEGNet, "transformer": EEGTransformer, "gnn": EEGGNN}

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_all_data(task: str):
    """Returns X (N, 37, 500), y (N,), subj (N,) all as numpy."""
    Xs, ys, subj = [], [], []
    for p in range(1, 13):
        d = np.load(CACHE_DIR / f"P{p}.npz")
        v = d["valid_mask"]
        eeg = d["eeg"][v]
        emg = d["emg"][v]
        x = np.concatenate([eeg, emg], axis=1).astype(np.float32)  # (n, 37, 500)
        y = (d["y_weight"] if task == "weight" else d["y_surface"])[v]
        Xs.append(x); ys.append(y); subj.append(np.full(len(x), p, dtype=np.int8))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(subj)


# --------------------------------------------------------------------------
# Training a single LOSO fold
# --------------------------------------------------------------------------

def train_one_fold(model_name, task, held, X, y, subj, *, device,
                    n_epochs, batch_size, lr, weight_decay, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)

    test = subj == held
    Xtr, ytr = X[~test], y[~test].astype(np.int64)
    Xte, yte = X[test],  y[test].astype(np.int64)

    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True) + 1e-6
    Xtr = ((Xtr - mu) / sd).astype(np.float32)
    Xte = ((Xte - mu) / sd).astype(np.float32)

    Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr)
    Xte_t = torch.from_numpy(Xte); yte_t = torch.from_numpy(yte)

    cw = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=ytr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32).to(device))

    Model = MODELS[model_name]
    model = Model().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    ds = TensorDataset(Xtr_t, ytr_t)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                        num_workers=0, pin_memory=device.type == "cuda")

    model.train()
    for ep in range(n_epochs):
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte_t), batch_size):
            xb = Xte_t[i:i + batch_size].to(device)
            preds.append(model(xb).argmax(1).cpu().numpy())
    yp = np.concatenate(preds)
    return dict(
        model=model_name, task=task, held_out_subject=int(held),
        n_test=int(test.sum()),
        balanced_accuracy=float(balanced_accuracy_score(yte, yp)),
        f1_macro=float(f1_score(yte, yp, average="macro")),
    )


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["cnn", "transformer", "gnn"],
                     choices=list(MODELS))
    ap.add_argument("--tasks", nargs="+", default=["weight", "surface"],
                     choices=["weight", "surface"])
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(1, 13)),
                     help="held-out subject IDs (1..12)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--device", default=None,
                     help="'cpu' or 'cuda' (default: auto-detect)")
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    done = set()
    if OUT_CSV.exists():
        df_old = pd.read_csv(OUT_CSV)
        done = set(zip(df_old["model"], df_old["task"], df_old["held_out_subject"].astype(int)))
        print(f"Resuming -- {len(done)} (model, task, fold) rows already complete in {OUT_CSV.name}")

    total = len(args.models) * len(args.tasks) * len(args.folds)
    pending = [(m, t, h) for m in args.models for t in args.tasks for h in args.folds
                if (m, t, h) not in done]
    print(f"Plan: {total} runs total, {len(pending)} pending after resume")

    cached_data = {}  # task -> (X, y, subj)
    for i, (m, t, h) in enumerate(pending, 1):
        if t not in cached_data:
            print(f"loading task={t} ...", flush=True)
            cached_data[t] = load_all_data(t)
        X, y, subj = cached_data[t]
        t0 = time.time()
        result = train_one_fold(
            m, t, h, X, y, subj,
            device=device, n_epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, weight_decay=args.weight_decay,
        )
        elapsed = time.time() - t0
        print(f"[{i:>3}/{len(pending)}]  {m}/{t}/P{h:02d}: "
              f"bal_acc={result['balanced_accuracy']:.3f}  "
              f"f1_macro={result['f1_macro']:.3f}  "
              f"({elapsed:.1f}s)", flush=True)

        # Append immediately so a crash mid-run is recoverable
        df_new = pd.DataFrame([result])
        if OUT_CSV.exists():
            df_combined = pd.concat([pd.read_csv(OUT_CSV), df_new], ignore_index=True)
        else:
            df_combined = df_new
        df_combined.to_csv(OUT_CSV, index=False)

    # final summary
    if OUT_CSV.exists():
        df = pd.read_csv(OUT_CSV)
        print("\n--- Group means (LOSO across 12 subjects) ---")
        for (m, tk), g in df.groupby(["model", "task"]):
            n = len(g)
            print(f"  {m:12s} / {tk:8s}  bal_acc={g.balanced_accuracy.mean():.3f}"
                  f" +/- {g.balanced_accuracy.std():.3f}"
                  f"  f1m={g.f1_macro.mean():.3f}   (n_folds={n})")
        print(f"\nResults saved to: {OUT_CSV}")


if __name__ == "__main__":
    main()

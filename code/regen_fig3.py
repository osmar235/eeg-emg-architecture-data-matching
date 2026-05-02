"""
regen_fig3.py
=============

Regenerate figures/fig3_confusion.png as a 4-panel layout that includes the
two best deep models (gnn for weight, cnn for surface) alongside the two best
classical decoders (HGBM, LogReg).

Why this script is separate
---------------------------
The deep models were trained in run_complete_local.py but that script only
saved per-fold balanced accuracy / F1 -- not the actual class predictions
needed for a confusion matrix. This script re-trains all four decoders under
LOSO with prediction collection.

Run
---
    .venv\Scripts\activate
    python code\regen_fig3.py

Time budget (RTX 5080 GPU): ~3-5 minutes.
Time budget (CPU):           ~25-40 minutes.

Output: figures/fig3_confusion.png
"""
from __future__ import annotations
import time
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent if Path(__file__).resolve().parent.name == "code" else Path(__file__).resolve().parent
CACHE = ROOT / "cache_v2"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
N_CHANNELS, N_SAMPLES, N_CLASSES = 37, 500, 3

# ----- Models (same as run_complete_local.py) -----
class EEGNet(nn.Module):
    def __init__(self, F1=16, D=2, F2=32, dropout=0.4):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv2 = nn.Conv2d(F1, F1*D, (N_CHANNELS, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1*D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)
        self.conv3 = nn.Conv2d(F1*D, F2, (1, 16), padding=(0, 8), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)
        with torch.no_grad():
            d = torch.zeros(1, 1, N_CHANNELS, N_SAMPLES)
            h = self.bn2(self.conv2(self.bn1(self.conv1(d))))
            h = self.pool2(self.bn3(self.conv3(self.pool1(h))))
            self.flat = h.numel()
        self.fc = nn.Linear(self.flat, N_CLASSES)
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.bn1(self.conv1(x))
        x = F.elu(self.bn2(self.conv2(x)))
        x = self.drop1(self.pool1(x))
        x = F.elu(self.bn3(self.conv3(x)))
        x = self.drop2(self.pool2(x))
        return self.fc(x.flatten(1))

class EEGGNN(nn.Module):
    def __init__(self, embed_dim=64, n_heads=4, n_layers=2, dropout=0.2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 16, 16, stride=4), nn.ELU(),
            nn.Conv1d(16, 32, 8, stride=4),  nn.ELU(),
            nn.AdaptiveAvgPool1d(1))
        self.proj = nn.Linear(32, embed_dim)
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads,
                  dim_feedforward=embed_dim*2, dropout=dropout, batch_first=True, activation="gelu")
        self.gat = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, N_CLASSES)
    def forward(self, x):
        B, C, T = x.shape
        h = self.stem(x.reshape(B*C, 1, T)).squeeze(-1)
        h = self.proj(h.view(B, C, 32))
        h = self.gat(h)
        return self.fc(self.norm(h.mean(1)))

# ----- Data -----
def load_all_data(task):
    Xs, ys, subj = [], [], []
    for p in range(1, 13):
        d = np.load(CACHE / f"P{p}.npz")
        v = d["valid_mask"]
        eeg = d["eeg"][v]; emg = d["emg"][v]
        x = np.concatenate([eeg, emg], axis=1).astype(np.float32)
        y = (d["y_weight"] if task == "weight" else d["y_surface"])[v]
        Xs.append(x); ys.append(y); subj.append(np.full(len(x), p, dtype=np.int8))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(subj)

# ----- Deep training with prediction saving -----
def deep_loso_predictions(model_class, task, X, y, subj, *, device, n_epochs=30, batch_size=64, lr=1e-3):
    all_y, all_yp = [], []
    for held in range(1, 13):
        torch.manual_seed(0); np.random.seed(0)
        test = subj == held
        Xtr, ytr = X[~test], y[~test].astype(np.int64)
        Xte, yte = X[test],  y[test].astype(np.int64)
        mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-6
        Xtr = ((Xtr-mu)/sd).astype(np.float32)
        Xte = ((Xte-mu)/sd).astype(np.float32)
        Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr)
        Xte_t = torch.from_numpy(Xte)
        cw = compute_class_weight("balanced", classes=np.array([0,1,2]), y=ytr)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32).to(device))
        model = model_class().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch_size, shuffle=True)
        model.train()
        for _ in range(n_epochs):
            for xb, yb in loader:
                xb = xb.to(device); yb = yb.to(device)
                opt.zero_grad()
                loss_fn(model(xb), yb).backward()
                opt.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(Xte_t), batch_size):
                preds.append(model(Xte_t[i:i+batch_size].to(device)).argmax(1).cpu().numpy())
        yp = np.concatenate(preds)
        all_y.append(yte); all_yp.append(yp)
    return np.concatenate(all_y), np.concatenate(all_yp)

# ----- Classical baselines -----
def classical_loso_predictions(clf_factory, task):
    feats = np.load(CACHE / "features_classical.npz", allow_pickle=True)
    Xc = feats["X"]; subj_c = feats["subject"]
    y = feats["y_weight"] if task == "weight" else feats["y_surface"]
    sc = StandardScaler().fit(Xc); Xs = sc.transform(Xc)
    all_y, all_yp = [], []
    for held in range(1, 13):
        test = subj_c == held
        clf = clf_factory()
        clf.fit(Xs[~test], y[~test])
        all_y.append(y[test])
        all_yp.append(clf.predict(Xs[test]))
    return np.concatenate(all_y), np.concatenate(all_yp)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    print("\n[1/4] HGBM weight ...")
    yt_hgb, yp_hgb = classical_loso_predictions(
        lambda: HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05,
                                                class_weight="balanced", random_state=0),
        "weight")

    print("[2/4] GNN weight (12 LOSO folds) ...")
    t0 = time.time()
    Xw, yw, sw = load_all_data("weight")
    yt_gnn, yp_gnn = deep_loso_predictions(EEGGNN, "weight", Xw, yw, sw, device=device)
    print(f"  done in {time.time()-t0:.0f}s")

    print("[3/4] LogReg surface ...")
    yt_lr, yp_lr = classical_loso_predictions(
        lambda: LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced",
                                    n_jobs=-1, random_state=0),
        "surface")

    print("[4/4] CNN surface (12 LOSO folds) ...")
    t0 = time.time()
    Xs, ys, ss = load_all_data("surface")
    yt_cnn, yp_cnn = deep_loso_predictions(EEGNet, "surface", Xs, ys, ss, device=device)
    print(f"  done in {time.time()-t0:.0f}s")

    weight_lbl = ["165 g", "330 g", "660 g"]
    surf_lbl = ["sandpaper", "suede", "silk"]
    fig, axs = plt.subplots(2, 2, figsize=(9, 9))
    panels = [
        (axs[0,0], "Weight - HGBM (classical)",  yt_hgb, yp_hgb, weight_lbl),
        (axs[0,1], "Weight - GNN (deep)",         yt_gnn, yp_gnn, weight_lbl),
        (axs[1,0], "Surface - LogReg (classical)", yt_lr,  yp_lr,  surf_lbl),
        (axs[1,1], "Surface - CNN (deep)",         yt_cnn, yp_cnn, surf_lbl),
    ]
    for ax, title, yt, yp, lbl in panels:
        cm = confusion_matrix(yt, yp, normalize="true")
        im = ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, format(cm[i,j], ".2f"), ha="center", va="center",
                         color="black" if cm[i,j] < 0.55 else "white", fontsize=10)
        ax.set_xticks(range(3), lbl, rotation=15)
        ax.set_yticks(range(3), lbl)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout()
    out = FIG / "fig3_confusion.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)

if __name__ == "__main__":
    main()

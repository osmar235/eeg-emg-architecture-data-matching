"""
run_complete_local.py
=====================

Single self-contained script for the local PyTorch run.

What it does, in order:
  1. Verifies the cache_v2/ folder is present (if not, runs preprocessing from
     the raw .mat files in the project root, calling 01_build_dataset.py).
  2. Trains EEGNet (CNN), Transformer encoder, and Graph Attention network
     under leave-one-subject-out cross-validation across all 12 participants
     for both decoding tasks (weight, surface).
  3. Updates results/deep_metrics.csv (resumable across runs).
  4. Recomputes the Friedman / Wilcoxon comparison stats including the new
     deep-model rows.
  5. Regenerates the per-subject accuracy figure (fig2) and the
     classifier x task heatmap (fig5) so the manuscript figures reflect the
     new architectures.

Setup (one-time, in a VS Code terminal at the project root):
    python -m venv .venv
    .venv\Scripts\activate                  # Windows
    # source .venv/bin/activate              # macOS / Linux
    pip install --upgrade pip
    pip install torch numpy pandas scikit-learn scipy matplotlib

For a CUDA GPU use the cuda wheel from pytorch.org instead, e.g.:
    pip install torch --index-url https://download.pytorch.org/whl/cu121

Run:
    python run_complete_local.py
    python run_complete_local.py --models cnn transformer
    python run_complete_local.py --epochs 20 --batch-size 32
    python run_complete_local.py --device cuda
    python run_complete_local.py --skip-figures        # results-only
    python run_complete_local.py --reset                # rebuild from scratch

Layout assumed (auto-detected if this script lives in <root>/code/):
    <root>/
        cache_v2/  P1.npz ... P12.npz       (preprocessed trial tensors)
        results/   *.csv                     (metric CSVs)
        figures/   *.png                     (manuscript figures)
        code/      run_complete_local.py     (this file)
"""
from __future__ import annotations
import argparse, sys, time, shutil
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
# Auto-detect project root (works whether script is in <root>/ or <root>/code/)
# --------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "code" else SCRIPT_DIR
CACHE = ROOT / "cache_v2"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True); FIGURES.mkdir(exist_ok=True)
DEEP_CSV = RESULTS / "deep_metrics.csv"

N_CHANNELS, N_SAMPLES, N_CLASSES = 37, 500, 3

# ==========================================================================
# Models
# ==========================================================================
class EEGNet(nn.Module):
    def __init__(self, n_channels=N_CHANNELS, n_samples=N_SAMPLES, n_classes=N_CLASSES,
                 F1=16, D=2, F2=32, dropout=0.4):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv2 = nn.Conv2d(F1, F1*D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1*D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.drop1 = nn.Dropout(dropout)
        self.conv3 = nn.Conv2d(F1*D, F2, (1, 16), padding=(0, 8), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.drop2 = nn.Dropout(dropout)
        with torch.no_grad():
            d = torch.zeros(1, 1, n_channels, n_samples)
            h = self.bn2(self.conv2(self.bn1(self.conv1(d))))
            h = self.pool2(self.bn3(self.conv3(self.pool1(h))))
            self.flat = h.numel()
        self.fc = nn.Linear(self.flat, n_classes)
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.bn1(self.conv1(x))
        x = F.elu(self.bn2(self.conv2(x)))
        x = self.drop1(self.pool1(x))
        x = F.elu(self.bn3(self.conv3(x)))
        x = self.drop2(self.pool2(x))
        return self.fc(x.flatten(1))

class EEGTransformer(nn.Module):
    def __init__(self, n_channels=N_CHANNELS, n_samples=N_SAMPLES, n_classes=N_CLASSES,
                 n_tokens=25, d_model=128, n_heads=8, n_layers=4, dropout=0.2):
        super().__init__()
        stride = n_samples // n_tokens
        self.patch = nn.Conv1d(n_channels, d_model, kernel_size=stride, stride=stride)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model)*0.02)
        self.pos = nn.Parameter(torch.randn(1, n_tokens+1, d_model)*0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                  dim_feedforward=d_model*2, dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, n_classes)
    def forward(self, x):
        x = self.patch(x).transpose(1, 2)
        cls = self.cls.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos
        x = self.encoder(x)
        return self.fc(self.norm(x[:, 0]))

class EEGGNN(nn.Module):
    def __init__(self, n_channels=N_CHANNELS, n_samples=N_SAMPLES, n_classes=N_CLASSES,
                 embed_dim=64, n_heads=4, n_layers=2, dropout=0.2):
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
        self.fc = nn.Linear(embed_dim, n_classes)
    def forward(self, x):
        B, C, T = x.shape
        h = self.stem(x.reshape(B*C, 1, T)).squeeze(-1)
        h = self.proj(h.view(B, C, 32))
        h = self.gat(h)
        return self.fc(self.norm(h.mean(1)))

MODELS = {"cnn": EEGNet, "transformer": EEGTransformer, "gnn": EEGGNN}

# ==========================================================================
# Data
# ==========================================================================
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

def check_cache_or_build():
    """If cache_v2/ is missing, run preprocessing from raw .mat files."""
    have = all((CACHE / f"P{p}.npz").exists() for p in range(1, 13))
    if have:
        print(f"Cache OK at {CACHE}")
        return
    print(f"Cache missing at {CACHE} -- attempting to build from raw .mat files in {ROOT} ...")
    builder = SCRIPT_DIR / "01_build_dataset.py"
    if not builder.exists():
        builder = ROOT / "code" / "01_build_dataset.py"
    if not builder.exists():
        print(f"ERROR: cannot find 01_build_dataset.py near {SCRIPT_DIR}.")
        print("Please make sure the 'code/' folder is present and the raw HS_P*_S*.mat / "
              "P*_AllLifts.mat files are at the project root.")
        sys.exit(1)
    import subprocess
    res = subprocess.run([sys.executable, str(builder)], capture_output=True, text=True)
    print(res.stdout)
    if res.returncode:
        print(res.stderr); sys.exit(res.returncode)

# ==========================================================================
# Train / evaluate
# ==========================================================================
def train_one_fold(model_name, task, held, X, y, subj, *, device,
                    n_epochs, batch_size, lr, weight_decay, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    test = subj == held
    Xtr, ytr = X[~test], y[~test].astype(np.int64)
    Xte, yte = X[test],  y[test].astype(np.int64)
    mu = Xtr.mean(axis=0, keepdims=True); sd = Xtr.std(axis=0, keepdims=True) + 1e-6
    Xtr = ((Xtr - mu)/sd).astype(np.float32)
    Xte = ((Xte - mu)/sd).astype(np.float32)
    Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr)
    Xte_t = torch.from_numpy(Xte); yte_t = torch.from_numpy(yte)
    cw = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=ytr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32).to(device))
    model = MODELS[model_name]().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch_size, shuffle=True,
                         num_workers=0, pin_memory=device.type=="cuda")
    model.train()
    for _ in range(n_epochs):
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte_t), batch_size):
            preds.append(model(Xte_t[i:i+batch_size].to(device)).argmax(1).cpu().numpy())
    yp = np.concatenate(preds)
    return dict(model=model_name, task=task, held_out_subject=int(held),
                n_test=int(test.sum()),
                balanced_accuracy=float(balanced_accuracy_score(yte, yp)),
                f1_macro=float(f1_score(yte, yp, average="macro")))

# ==========================================================================
# Stats + figures
# ==========================================================================
def update_comparison_stats():
    """Recompute Friedman / Wilcoxon stats over all model rows."""
    from scipy import stats
    cl_path = RESULTS / "classical_baseline_metrics.csv"
    nl_path = RESULTS / "neural_metrics.csv"
    deep_path = RESULTS / "deep_metrics.csv"
    frames = []
    if cl_path.exists():
        cl = pd.read_csv(cl_path).rename(columns={"target":"task","classifier":"model"})
        frames.append(cl)
    if nl_path.exists():
        frames.append(pd.read_csv(nl_path))
    if deep_path.exists():
        frames.append(pd.read_csv(deep_path))
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    df["model_class"] = df["model"].apply(
        lambda m: "neural_deep" if m in MODELS else
                  ("neural_mlp" if str(m).startswith("MLP_") else "classical"))
    rows = []
    for task in ["weight", "surface"]:
        sub = df[df.task == task]
        if sub.empty: continue
        means = sub.groupby("model")["balanced_accuracy"].mean()
        for cls_label in ["classical", "neural_mlp", "neural_deep"]:
            cls_models = sub[sub.model_class == cls_label].model.unique()
            if len(cls_models) == 0: continue
            best = means.loc[means.index.isin(cls_models)].idxmax()
            arr = sub[sub.model == best].sort_values("held_out_subject")["balanced_accuracy"].values
            rows.append(dict(task=task, model_class=cls_label, best_model=best,
                              mean_acc=float(arr.mean()), sd_acc=float(arr.std())))
        # Friedman across all models that have full 12 folds
        pivot = sub.pivot_table(index="held_out_subject", columns="model",
                                  values="balanced_accuracy").dropna(how="any")
        if pivot.shape[0] >= 2 and pivot.shape[1] >= 2:
            try:
                W, p = stats.friedmanchisquare(*[pivot[c].values for c in pivot.columns])
                rows.append(dict(task=task, model_class="Friedman_all_models",
                                  best_model="-", mean_acc=float(W), sd_acc=float(p)))
            except Exception:
                pass
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "comparison_stats.csv", index=False)
    df.to_csv(RESULTS / "all_metrics.csv", index=False)
    return df

def regenerate_figures(df_all):
    """Refresh fig2 (per-subject) and fig5 (heatmap)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if df_all is None or df_all.empty:
        print("no metrics to plot"); return
    order = sorted(df_all.model.unique(),
                    key=lambda m: (m in MODELS, m.startswith("MLP_"), m))
    colors = plt.cm.tab10(np.linspace(0, 1, len(order)))

    # fig 2 -- per-subject accuracy
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, task in zip(axs, ["weight", "surface"]):
        sub = df_all[df_all.task == task]
        for j, m in enumerate(order):
            mm = sub[sub.model == m].sort_values("held_out_subject")
            if len(mm) == 0: continue
            ax.plot(mm.held_out_subject.values, mm.balanced_accuracy.values,
                    marker="o", label=m, color=colors[j], lw=1.6, markersize=5)
        ax.axhline(1/3, color="gray", linestyle="--", lw=1, label="chance")
        ax.set_title(task.capitalize() + " decoding"); ax.set_xlabel("Held-out subject")
        ax.set_xticks(range(1, 13)); ax.set_ylim(0.20, 0.95)
    axs[0].set_ylabel("LOSO balanced accuracy")
    axs[1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "fig2_perfold_accuracy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {FIGURES / 'fig2_perfold_accuracy.png'}")

    # fig 5 -- heatmap
    g = df_all.groupby(["model","task"])["balanced_accuracy"].mean().unstack(0).reindex(columns=order)
    fig, ax = plt.subplots(figsize=(11, 3.5))
    im = ax.imshow(g.values, cmap="viridis", vmin=0.30, vmax=0.75, aspect="auto")
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            v = g.values[i, j]
            if np.isnan(v): continue
            ax.text(j, i, format(v, ".3f"), ha="center", va="center",
                     color="white" if v < 0.55 else "black", fontsize=10)
    ax.set_yticks(range(g.shape[0]), g.index)
    ax.set_xticks(range(g.shape[1]), g.columns, rotation=15)
    ax.set_title("Mean LOSO balanced accuracy across 12 subjects")
    plt.colorbar(im, ax=ax, label="balanced accuracy")
    fig.tight_layout()
    fig.savefig(FIGURES / "fig5_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {FIGURES / 'fig5_heatmap.png'}")

# ==========================================================================
# Main
# ==========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--tasks", nargs="+", default=["weight","surface"], choices=["weight","surface"])
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(1, 13)))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--device", default=None, help="'cpu' or 'cuda' (auto-detect default)")
    ap.add_argument("--reset", action="store_true", help="delete existing deep_metrics.csv before running")
    ap.add_argument("--skip-figures", action="store_true")
    args = ap.parse_args()

    if args.reset and DEEP_CSV.exists():
        DEEP_CSV.unlink()
        print(f"removed {DEEP_CSV}")

    check_cache_or_build()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    done = set()
    if DEEP_CSV.exists():
        df_old = pd.read_csv(DEEP_CSV)
        done = set(zip(df_old["model"], df_old["task"], df_old["held_out_subject"].astype(int)))
        print(f"Resuming -- {len(done)} (model, task, fold) rows already complete")

    pending = [(m, t, h) for m in args.models for t in args.tasks for h in args.folds
                if (m, t, h) not in done]
    print(f"{len(pending)} runs pending")

    cached = {}
    for i, (m, t, h) in enumerate(pending, 1):
        if t not in cached:
            print(f"  loading task={t} ...", flush=True)
            cached[t] = load_all_data(t)
        X, y, subj = cached[t]
        t0 = time.time()
        result = train_one_fold(m, t, h, X, y, subj,
                                  device=device, n_epochs=args.epochs,
                                  batch_size=args.batch_size, lr=args.lr,
                                  weight_decay=args.weight_decay)
        elapsed = time.time() - t0
        print(f"[{i:>3}/{len(pending)}] {m}/{t}/P{h:02d}: "
              f"bal={result['balanced_accuracy']:.3f} f1={result['f1_macro']:.3f} ({elapsed:.1f}s)",
              flush=True)
        df_new = pd.DataFrame([result])
        if DEEP_CSV.exists():
            df_combined = pd.concat([pd.read_csv(DEEP_CSV), df_new], ignore_index=True)
        else:
            df_combined = df_new
        df_combined.to_csv(DEEP_CSV, index=False)

    # update stats + figures
    print("\nrecomputing comparison stats ...")
    df_all = update_comparison_stats()
    if df_all is not None:
        print("--- Group means (LOSO across 12 subjects) ---")
        for (m, tk), g in df_all.groupby(["model", "task"]):
            print(f"  {m:14s} / {tk:8s}  bal={g.balanced_accuracy.mean():.3f}"
                   f" +/- {g.balanced_accuracy.std():.3f}  (n={len(g)})")
    if not args.skip_figures:
        print("\nregenerating figures ...")
        regenerate_figures(df_all)

    print(f"\nDone. Deep results: {DEEP_CSV}")

if __name__ == "__main__":
    main()

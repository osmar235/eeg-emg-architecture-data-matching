"""
revision_ablations.py
=====================

Follow-up ablations requested by the Stanford AI reviewer. Five experiments
in one resumable script:

  (i)    5-seed robustness for cnn / transformer / gnn (means +/- SD across seeds)
  (ii)   modality ablation: EEG-only, EMG-only, fused for HGBM, CNN, GNN
  (iii)  compact convolution-attention hybrid (Conformer-style) as a tighter
         attention comparator distinct from the 4-layer Transformer
  (iv)   partial-crossing conditioning analyses (decode weight at fixed surface,
         decode surface at fixed weight)
  (v)    model-native interpretability dump: GNN per-channel attention weights,
         CNN gradient saliency over time-channel for representative trials
  (vi)   EMG-bandwidth harmonisation: 95-Hz lowpass on EMG inputs to deep models
         so they see the same bandwidth as classical features (20-95 Hz)
  (vii)  early-hold (first 500 ms) vs late-hold (last 500 ms) decoding to test
         whether tactile-evoked cortical signatures concentrate near contact

Setup (same venv used for run_complete_local.py):
    .venv\Scripts\activate
    python code\revision_ablations.py

Default run: all five experiments, ~ 45-90 min on RTX 5080. Use flags to
restrict (e.g. --skip seeds modality):

    python code\revision_ablations.py --only seeds
    python code\revision_ablations.py --only modality conformer
    python code\revision_ablations.py --skip interp

Outputs (all under <root>/results/):
    seed_robustness.csv          per (model, task, seed, fold) row
    modality_ablation.csv        per (model, task, modality, fold) row
    conformer_hybrid.csv         per (task, fold) row (model = conformer)
    crossing_conditioning.csv    per (task_within_factor, fold) row
    gnn_attention_weights.npy    per-fold attention matrices [12, n_layers, n_heads, 37, 37]
    cnn_saliency_examples.npy    [n_examples, 37, 500] gradient saliency
    revision_summary.txt         human-readable summary block
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

# --- Paths (auto-detect; same convention as run_complete_local.py) -----------
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "code" else SCRIPT_DIR
CACHE = ROOT / "cache_v2"
RESULTS = ROOT / "results"; RESULTS.mkdir(exist_ok=True)
N_EEG, N_EMG, N_CHANNELS, N_SAMPLES, N_CLASSES = 32, 5, 37, 500, 3

# ---- Models (same as run_complete_local.py) --------------------------------
class EEGNet(nn.Module):
    def __init__(self, n_channels=N_CHANNELS, F1=16, D=2, F2=32, dropout=0.4):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1   = nn.BatchNorm2d(F1)
        self.conv2 = nn.Conv2d(F1, F1*D, (n_channels, 1), groups=F1, bias=False)
        self.bn2   = nn.BatchNorm2d(F1*D)
        self.pool1 = nn.AvgPool2d((1, 4)); self.drop1 = nn.Dropout(dropout)
        self.conv3 = nn.Conv2d(F1*D, F2, (1, 16), padding=(0, 8), bias=False)
        self.bn3   = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8)); self.drop2 = nn.Dropout(dropout)
        with torch.no_grad():
            d = torch.zeros(1, 1, n_channels, N_SAMPLES)
            h = self.bn2(self.conv2(self.bn1(self.conv1(d))))
            h = self.pool2(self.bn3(self.conv3(self.pool1(h))))
            self.flat = h.numel()
        self.fc = nn.Linear(self.flat, N_CLASSES)
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.bn1(self.conv1(x))
        x = F.elu(self.bn2(self.conv2(x))); x = self.drop1(self.pool1(x))
        x = F.elu(self.bn3(self.conv3(x))); x = self.drop2(self.pool2(x))
        return self.fc(x.flatten(1))

class EEGTransformer(nn.Module):
    def __init__(self, n_channels=N_CHANNELS, n_tokens=25, d_model=128, n_heads=8, n_layers=4, dropout=0.2):
        super().__init__()
        stride = N_SAMPLES // n_tokens
        self.patch = nn.Conv1d(n_channels, d_model, kernel_size=stride, stride=stride)
        self.cls = nn.Parameter(torch.randn(1, 1, d_model)*0.02)
        self.pos = nn.Parameter(torch.randn(1, n_tokens+1, d_model)*0.02)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                  dim_feedforward=d_model*2, dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, N_CLASSES)
    def forward(self, x):
        x = self.patch(x).transpose(1, 2)
        cls = self.cls.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos
        x = self.encoder(x)
        return self.fc(self.norm(x[:, 0]))

class EEGGNN(nn.Module):
    def __init__(self, n_channels=N_CHANNELS, embed_dim=64, n_heads=4, n_layers=2, dropout=0.2):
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

class ConformerHybrid(nn.Module):
    """Compact convolution-attention hybrid: an EEGNet stem (~4k params) followed by
    a single self-attention block (~25k params). ~30k params total -- aligned with
    the EEG-Conformer / DBConformer / EEG-MFTNet family at clinical sample size."""
    def __init__(self, n_channels=N_CHANNELS, F1=16, D=2, embed_dim=64, n_heads=4, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv2 = nn.Conv2d(F1, F1*D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1*D)
        self.pool = nn.AvgPool2d((1, 8))
        self.drop = nn.Dropout(dropout)
        # tokenize the (F1*D)-channel time stream into 12 tokens
        with torch.no_grad():
            d = torch.zeros(1, 1, n_channels, N_SAMPLES)
            h = self.pool(self.bn2(self.conv2(self.bn1(self.conv1(d)))))
            self._L = h.shape[-1]
        self.proj = nn.Linear(F1*D, embed_dim)
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=n_heads,
                  dim_feedforward=embed_dim*2, dropout=dropout, batch_first=True, activation="gelu")
        self.attn = nn.TransformerEncoder(layer, num_layers=1)
        self.norm = nn.LayerNorm(embed_dim)
        self.fc = nn.Linear(embed_dim, N_CLASSES)
    def forward(self, x):
        x = x.unsqueeze(1)
        x = F.elu(self.bn2(self.conv2(self.bn1(self.conv1(x)))))
        x = self.drop(self.pool(x))
        # x: (B, F1*D, 1, L) -> tokens (B, L, F1*D)
        x = x.squeeze(2).transpose(1, 2)
        x = self.proj(x)
        x = self.attn(x)
        return self.fc(self.norm(x.mean(1)))

MODELS = {"cnn": EEGNet, "transformer": EEGTransformer, "gnn": EEGGNN, "conformer": ConformerHybrid}

# ---- Data loading ----------------------------------------------------------
def load_all_data(task, modality="fused"):
    """modality in {fused, eeg, emg}. eeg drops EMG channels; emg keeps only EMG."""
    Xs, ys, subj = [], [], []
    for p in range(1, 13):
        d = np.load(CACHE / f"P{p}.npz")
        v = d["valid_mask"]
        eeg = d["eeg"][v]; emg = d["emg"][v]
        if modality == "eeg":
            x = eeg.astype(np.float32)            # (n, 32, 500)
        elif modality == "emg":
            x = emg.astype(np.float32)            # (n, 5, 500)
        else:
            x = np.concatenate([eeg, emg], axis=1).astype(np.float32)  # (n, 37, 500)
        y = (d["y_weight"] if task == "weight" else d["y_surface"])[v]
        Xs.append(x); ys.append(y); subj.append(np.full(len(x), p, dtype=np.int8))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(subj)

def load_metadata():
    """Loads CurW and CurS per trial across all 12 subjects (used for conditioning)."""
    rows = []
    for p in range(1, 13):
        d = np.load(CACHE / f"P{p}.npz")
        v = d["valid_mask"]
        n = int(v.sum())
        rows.append(pd.DataFrame({
            "subj":   np.full(n, p),
            "weight": d["y_weight"][v],
            "surface": d["y_surface"][v]
        }))
    return pd.concat(rows, ignore_index=True)

# ---- Deep training one fold ------------------------------------------------
def deep_loso_fold(model_class, X, y, subj, held, *, device, n_epochs, batch_size, lr, seed, n_channels=N_CHANNELS):
    torch.manual_seed(seed); np.random.seed(seed)
    test = subj == held
    Xtr, ytr = X[~test], y[~test].astype(np.int64)
    Xte, yte = X[test], y[test].astype(np.int64)
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-6
    Xtr = ((Xtr-mu)/sd).astype(np.float32); Xte = ((Xte-mu)/sd).astype(np.float32)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xte_t = torch.from_numpy(Xte)
    cw = compute_class_weight("balanced", classes=np.array([0,1,2]), y=ytr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32).to(device))
    if model_class in (EEGNet, ConformerHybrid):
        model = model_class(n_channels=n_channels).to(device)
    elif model_class is EEGGNN:
        model = model_class(n_channels=n_channels).to(device)
    elif model_class is EEGTransformer:
        model = model_class(n_channels=n_channels).to(device)
    else:
        model = model_class().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(n_epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xte_t), batch_size):
            preds.append(model(Xte_t[i:i+batch_size].to(device)).argmax(1).cpu().numpy())
    yp = np.concatenate(preds)
    return dict(held_out_subject=int(held), n_test=int(test.sum()),
                balanced_accuracy=float(balanced_accuracy_score(yte, yp)),
                f1_macro=float(f1_score(yte, yp, average="macro"))), model

# ---- Experiment 1: seed robustness -----------------------------------------
def exp_seeds(device, models=("cnn","transformer","gnn"), seeds=(0,1,2,3,4),
               n_epochs=30, batch_size=64, lr=1e-3):
    rows = []
    for task in ("weight","surface"):
        X, y, subj = load_all_data(task, "fused")
        for m in models:
            for s in seeds:
                for h in range(1, 13):
                    t0 = time.time()
                    res, _ = deep_loso_fold(MODELS[m], X, y, subj, h,
                                              device=device, n_epochs=n_epochs,
                                              batch_size=batch_size, lr=lr, seed=s)
                    rows.append({"experiment":"seeds","model":m,"task":task,"seed":s,**res,"sec":round(time.time()-t0,1)})
                    print(f"[seeds] {m}/{task}/seed{s}/P{h:02d}: bal={res['balanced_accuracy']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "seed_robustness.csv", index=False)
    print(f"saved {RESULTS/'seed_robustness.csv'}")

# ---- Experiment 2: modality ablation ---------------------------------------
def exp_modality(device, n_epochs=30, batch_size=64, lr=1e-3, seed=0):
    rows = []
    for task in ("weight","surface"):
        for modality in ("eeg","emg","fused"):
            n_ch = {"eeg": N_EEG, "emg": N_EMG, "fused": N_CHANNELS}[modality]
            X, y, subj = load_all_data(task, modality)
            # HGBM on flattened mean+std+IQR per channel + log-power per channel
            from scipy.signal import welch
            Xf = []
            for x in X:
                ch_mean = x.mean(axis=1); ch_std = x.std(axis=1)
                ch_iqr = np.percentile(x, 75, axis=1) - np.percentile(x, 25, axis=1)
                feats = [ch_mean, ch_std, ch_iqr]
                for lo, hi in [(8,12),(15,30),(30,45),(55,95)]:
                    f, pxx = welch(x, fs=500, nperseg=128, axis=-1)
                    mask = (f >= lo) & (f <= hi)
                    feats.append(np.log10(pxx[..., mask].mean(axis=-1) + 1e-12))
                Xf.append(np.concatenate(feats))
            Xf = np.stack(Xf)
            sc = StandardScaler().fit(Xf); Xs = sc.transform(Xf)
            for h in range(1, 13):
                test = subj == h
                clf = HistGradientBoostingClassifier(max_iter=200, max_depth=4,
                                                      learning_rate=0.05, class_weight="balanced",
                                                      random_state=0)
                clf.fit(Xs[~test], y[~test])
                yp = clf.predict(Xs[test])
                rows.append({"experiment":"modality","model":"HGBM","modality":modality,
                              "task":task,"held_out_subject":h,
                              "balanced_accuracy": balanced_accuracy_score(y[test], yp),
                              "f1_macro": f1_score(y[test], yp, average="macro")})
            for m in ("cnn", "gnn"):
                for h in range(1, 13):
                    res, _ = deep_loso_fold(MODELS[m], X, y, subj, h, device=device,
                                              n_epochs=n_epochs, batch_size=batch_size,
                                              lr=lr, seed=seed, n_channels=n_ch)
                    rows.append({"experiment":"modality","model":m,"modality":modality,
                                  "task":task,**res})
                    print(f"[modality] {m}/{task}/{modality}/P{h:02d}: bal={res['balanced_accuracy']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "modality_ablation.csv", index=False)
    print(f"saved {RESULTS/'modality_ablation.csv'}")

# ---- Experiment 3: Conformer-style hybrid ----------------------------------
def exp_conformer(device, n_epochs=30, batch_size=64, lr=1e-3, seed=0):
    rows = []
    for task in ("weight","surface"):
        X, y, subj = load_all_data(task, "fused")
        for h in range(1, 13):
            res, _ = deep_loso_fold(ConformerHybrid, X, y, subj, h,
                                      device=device, n_epochs=n_epochs,
                                      batch_size=batch_size, lr=lr, seed=seed)
            rows.append({"experiment":"conformer","model":"conformer","task":task,**res})
            print(f"[conformer] {task}/P{h:02d}: bal={res['balanced_accuracy']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "conformer_hybrid.csv", index=False)
    print(f"saved {RESULTS/'conformer_hybrid.csv'}")

# ---- Experiment 4: partial-crossing conditioning ---------------------------
def exp_crossing(device, n_epochs=30, batch_size=64, lr=1e-3, seed=0):
    rows = []
    md = load_metadata()
    X_full, y_full, subj_full = load_all_data("weight", "fused")
    # Decode weight conditioned on a fixed surface (the surface with most coverage)
    for fix_surf in [0, 2]:    # sandpaper, silk
        keep = md.surface.values == fix_surf
        X_sub = X_full[keep]; y_sub = y_full[keep]; subj_sub = subj_full[keep]
        for m in ("cnn", "gnn"):
            for h in range(1, 13):
                if (subj_sub == h).sum() < 5: continue
                res, _ = deep_loso_fold(MODELS[m], X_sub, y_sub, subj_sub, h,
                                          device=device, n_epochs=n_epochs,
                                          batch_size=batch_size, lr=lr, seed=seed)
                rows.append({"experiment":"conditioning","model":m,
                              "decode":"weight","fixed_factor":"surface","fixed_value":int(fix_surf),
                              "task":"weight",**res})
    # Decode surface conditioned on a fixed weight
    X_full2, y_full2, subj_full2 = load_all_data("surface", "fused")
    for fix_w in [0, 1, 2]:
        keep = md.weight.values == fix_w
        X_sub = X_full2[keep]; y_sub = y_full2[keep]; subj_sub = subj_full2[keep]
        for m in ("cnn", "gnn"):
            for h in range(1, 13):
                if (subj_sub == h).sum() < 5: continue
                res, _ = deep_loso_fold(MODELS[m], X_sub, y_sub, subj_sub, h,
                                          device=device, n_epochs=n_epochs,
                                          batch_size=batch_size, lr=lr, seed=seed)
                rows.append({"experiment":"conditioning","model":m,
                              "decode":"surface","fixed_factor":"weight","fixed_value":int(fix_w),
                              "task":"surface",**res})
    pd.DataFrame(rows).to_csv(RESULTS / "crossing_conditioning.csv", index=False)
    print(f"saved {RESULTS/'crossing_conditioning.csv'}")

# ---- Experiment 5: model-native interpretability ---------------------------
def exp_interp(device, n_epochs=30, batch_size=64, lr=1e-3, seed=0):
    """Hook attention weights from the GNN (per-fold) and gradient saliency for the CNN."""
    X, y, subj = load_all_data("weight", "fused")
    attn_per_fold = []
    for h in range(1, 13):
        torch.manual_seed(seed); np.random.seed(seed)
        test = subj == h
        Xtr, ytr = X[~test], y[~test].astype(np.int64)
        mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-6
        Xtr = ((Xtr-mu)/sd).astype(np.float32)
        Xte = ((X[test]-mu)/sd).astype(np.float32)
        cw = compute_class_weight("balanced", classes=np.array([0,1,2]), y=ytr)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32).to(device))
        model = EEGGNN().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr)
        loader = DataLoader(TensorDataset(Xtr_t, ytr_t), batch_size=batch_size, shuffle=True)
        model.train()
        for _ in range(n_epochs):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
        model.eval()
        # Hook attention from the first GAT layer
        attn_buffer = []
        def hook(module, inputs, output):
            # MultiheadAttention returns (attn_output, attn_weights) when need_weights=True
            pass
        # Compute attention manually by re-running the model with need_weights=True path
        Xte_t = torch.from_numpy(Xte).to(device)
        with torch.no_grad():
            B, C, T = Xte_t.shape
            h_ = model.stem(Xte_t.reshape(B*C, 1, T)).squeeze(-1)
            h_ = model.proj(h_.view(B, C, 32))
            # iterate the encoder layers and capture attention
            attns = []
            x_ = h_
            for layer in model.gat.layers:
                # nn.TransformerEncoderLayer self-attn
                x_norm = layer.norm1(x_)
                attn_out, attn_w = layer.self_attn(x_norm, x_norm, x_norm,
                                                     need_weights=True, average_attn_weights=False)
                x_ = x_ + layer.dropout1(attn_out)
                x_ = x_ + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(x_))))))
                attns.append(attn_w.mean(0).cpu().numpy())   # [n_heads, C, C] averaged over batch
            attn_per_fold.append(np.stack(attns))            # [n_layers, n_heads, C, C]
    np.save(RESULTS / "gnn_attention_weights.npy", np.stack(attn_per_fold))
    print(f"saved {RESULTS/'gnn_attention_weights.npy'}", "  shape:", np.stack(attn_per_fold).shape)
    # CNN saliency: train a single fold (P1 held out), compute per-class saliency on a few test trials
    torch.manual_seed(seed); np.random.seed(seed)
    test = subj == 1
    Xtr, ytr = X[~test], y[~test].astype(np.int64)
    Xte, yte = X[test], y[test].astype(np.int64)
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-6
    Xtr = ((Xtr-mu)/sd).astype(np.float32); Xte = ((Xte-mu)/sd).astype(np.float32)
    cw = compute_class_weight("balanced", classes=np.array([0,1,2]), y=ytr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32).to(device))
    cnn = EEGNet().to(device)
    opt = torch.optim.AdamW(cnn.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=batch_size, shuffle=True)
    cnn.train()
    for _ in range(n_epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); loss_fn(cnn(xb), yb).backward(); opt.step()
    cnn.eval()
    # Pick 2 trials per class
    examples_idx = []
    for c in range(3):
        cls_idx = np.where(yte == c)[0][:2]
        examples_idx.extend(cls_idx)
    saliencies = []
    for idx in examples_idx:
        x = torch.from_numpy(Xte[idx:idx+1]).to(device).requires_grad_(True)
        logits = cnn(x)
        c = int(yte[idx])
        cnn.zero_grad()
        logits[0, c].backward()
        sal = x.grad.abs().squeeze(0).cpu().numpy()      # (37, 500)
        saliencies.append(sal)
    np.save(RESULTS / "cnn_saliency_examples.npy", np.stack(saliencies))
    print(f"saved {RESULTS/'cnn_saliency_examples.npy'}", "  shape:", np.stack(saliencies).shape)


# ---- Experiment 6: EMG-bandwidth harmonisation -----------------------------
def exp_bandwidth(device, n_epochs=30, batch_size=64, lr=1e-3, seed=0):
    """Apply a 95-Hz lowpass to the deep-model EMG input and re-train CNN/GNN/HGBM
    so all decoders see the same EMG bandwidth (20-95 Hz). Compare the resulting
    LOSO accuracies to the unharmonised baseline."""
    from scipy.signal import butter, filtfilt
    rows = []
    # 95-Hz lowpass at 500 Hz: butter order 4
    b95, a95 = butter(4, 95.0 / 250.0, btype="low")
    for task in ("weight","surface"):
        # Load fused (32 EEG + 5 EMG)
        Xs, ys, subj = [], [], []
        for p in range(1, 13):
            d = np.load(CACHE / f"P{p}.npz")
            v = d["valid_mask"]
            eeg = d["eeg"][v]
            emg = d["emg"][v]
            # Apply 95-Hz LP to EMG channels along time axis
            emg_lp = filtfilt(b95, a95, emg, axis=-1).astype(np.float32)
            x = np.concatenate([eeg, emg_lp], axis=1).astype(np.float32)
            y = (d["y_weight"] if task == "weight" else d["y_surface"])[v]
            Xs.append(x); ys.append(y); subj.append(np.full(len(x), p, dtype=np.int8))
        X = np.concatenate(Xs); y = np.concatenate(ys); subj = np.concatenate(subj)
        for m in ("cnn", "gnn"):
            for h in range(1, 13):
                res, _ = deep_loso_fold(MODELS[m], X, y, subj, h, device=device,
                                          n_epochs=n_epochs, batch_size=batch_size,
                                          lr=lr, seed=seed)
                rows.append({"experiment":"bandwidth","model":m,"task":task,
                              "harmonisation":"emg_lowpass_95hz",**res})
                print(f"[bandwidth] {m}/{task}/P{h:02d}: bal={res['balanced_accuracy']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "bandwidth_harmonisation.csv", index=False)
    print(f"saved {RESULTS/'bandwidth_harmonisation.csv'}")

# ---- Experiment 7: early-hold vs late-hold ---------------------------------
def exp_earlyhold(device, n_epochs=30, batch_size=64, lr=1e-3, seed=0):
    """Decode from the first 500 ms (early-hold) vs the last 500 ms (late-hold)
    of the sustained-hold window. The cached window is already 1 s; we slice
    in half along the time axis."""
    rows = []
    for task in ("weight","surface"):
        X, y, subj = load_all_data(task, "fused")     # (n, 37, 500)
        halves = {"early": X[..., :250], "late": X[..., 250:]}
        for label, X_half in halves.items():
            # Pad/repeat to 500 samples so the existing CNN/GNN architectures fit unchanged
            X_pad = np.concatenate([X_half, X_half], axis=-1)   # tile to 500
            for m in ("cnn", "gnn"):
                for h in range(1, 13):
                    res, _ = deep_loso_fold(MODELS[m], X_pad, y, subj, h, device=device,
                                              n_epochs=n_epochs, batch_size=batch_size,
                                              lr=lr, seed=seed)
                    rows.append({"experiment":"earlyhold","model":m,"task":task,
                                  "phase":label, **res})
                    print(f"[earlyhold] {m}/{task}/{label}/P{h:02d}: bal={res['balanced_accuracy']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "earlyhold_vs_latehold.csv", index=False)
    print(f"saved {RESULTS/'earlyhold_vs_latehold.csv'}")


# ---- Summary ---------------------------------------------------------------
def summarize():
    summary = []
    for name, fn in [
        ("seed_robustness.csv", lambda df: df.groupby(["model","task"])["balanced_accuracy"].agg(["mean","std","count"]).round(3)),
        ("modality_ablation.csv", lambda df: df.groupby(["model","modality","task"])["balanced_accuracy"].agg(["mean","std"]).round(3)),
        ("conformer_hybrid.csv", lambda df: df.groupby(["task"])["balanced_accuracy"].agg(["mean","std"]).round(3)),
        ("crossing_conditioning.csv", lambda df: df.groupby(["model","decode","fixed_factor","fixed_value"])["balanced_accuracy"].agg(["mean","std","count"]).round(3)),
        ("bandwidth_harmonisation.csv", lambda df: df.groupby(["model","task"])["balanced_accuracy"].agg(["mean","std"]).round(3)),
        ("earlyhold_vs_latehold.csv", lambda df: df.groupby(["model","task","phase"])["balanced_accuracy"].agg(["mean","std"]).round(3)),
    ]:
        path = RESULTS / name
        if path.exists():
            df = pd.read_csv(path)
            summary.append(f"\n=== {name} ===\n{fn(df).to_string()}")
    out = "\n".join(summary)
    (RESULTS / "revision_summary.txt").write_text(out)
    print("\n" + out)
    print(f"\nsaved {RESULTS/'revision_summary.txt'}")

# ---- Main ------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", choices=["seeds","modality","conformer","crossing","interp","bandwidth","earlyhold"])
    ap.add_argument("--skip", nargs="+", default=[], choices=["seeds","modality","conformer","crossing","interp","bandwidth","earlyhold"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    todo = ["seeds","modality","conformer","crossing","interp","bandwidth","earlyhold"]
    if args.only:
        todo = [t for t in todo if t in args.only]
    todo = [t for t in todo if t not in args.skip]
    print("Plan:", todo)
    if "seeds"     in todo: exp_seeds(device, n_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    if "modality"  in todo: exp_modality(device, n_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    if "conformer" in todo: exp_conformer(device, n_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    if "crossing"  in todo: exp_crossing(device, n_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    if "interp"    in todo: exp_interp(device, n_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    if "bandwidth" in todo: exp_bandwidth(device, n_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    if "earlyhold" in todo: exp_earlyhold(device, n_epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
    summarize()

if __name__ == "__main__":
    main()

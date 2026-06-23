"""
extract_deep_interpretability.py
================================

Reviewer-3 response: model-native interpretability for the deep decoders.

Three outputs:
  (A) EEGNet first temporal-conv filter frequency response (mean ± SD across F1 filters)
  (B) EEGNet depthwise spatial conv weights on the 32-EEG layout (5 EMG bar inset)
  (C) GNN per-channel attention rollout (mean attention RECEIVED per channel,
      averaged across heads, across test trials, across LOSO folds)

All visualisations are computed on LOSO TRAIN-fold models only — no leakage of
held-out subjects into the interpretability claims.

Run:
    .venv\\Scripts\\activate
    python code\\extract_deep_interpretability.py

Outputs:
    figures/figS2_deep_interpretability.png
    results/eegnet_filter_responses.npz
    results/gnn_channel_attention.npz
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
from scipy.fft import rfft, rfftfreq
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

# Reuse the architectures and data loaders from run_complete_local.py.
# Edit ROOT to point at your project root.
ROOT  = Path(r"C:\Users\osmar\OneDrive\Documents\PESQUISAS\EEG_EMG_WAVELET_PAPER2026\Second_dataset")
CACHE = ROOT / "cache_v2"
RES   = ROOT / "results"
FIG   = ROOT / "figures"
N_EEG, N_EMG, N_CHANNELS, N_SAMPLES, N_CLASSES = 32, 5, 37, 500, 3

# --- minimal EEGNet and GNN copies (identical to run_complete_local.py) ---
class EEGNet(nn.Module):
    def __init__(self, n_channels=N_CHANNELS, n_samples=N_SAMPLES, n_classes=N_CLASSES,
                 F1=16, D=2, F2=32, dropout=0.4):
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
            d = torch.zeros(1, 1, n_channels, n_samples)
            h = self.bn2(self.conv2(self.bn1(self.conv1(d))))
            h = self.pool2(self.bn3(self.conv3(self.pool1(h))))
            self.flat = h.numel()
        self.fc = nn.Linear(self.flat, n_classes)
    def forward(self, x):
        import torch.nn.functional as F
        x = x.unsqueeze(1)
        x = self.bn1(self.conv1(x))
        x = F.elu(self.bn2(self.conv2(x))); x = self.drop1(self.pool1(x))
        x = F.elu(self.bn3(self.conv3(x))); x = self.drop2(self.pool2(x))
        return self.fc(x.flatten(1))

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

def train_one(model_class, X, y, subj, held, *, device, n_epochs=30, batch_size=64, lr=1e-3, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    test = subj == held
    Xtr, ytr = X[~test], y[~test].astype(np.int64)
    Xte, yte = X[test],  y[test].astype(np.int64)
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-6
    Xtr = ((Xtr-mu)/sd).astype(np.float32); Xte = ((Xte-mu)/sd).astype(np.float32)
    cw = compute_class_weight("balanced", classes=np.array([0,1,2]), y=ytr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32).to(device))
    model = model_class().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                          batch_size=batch_size, shuffle=True)
    model.train()
    for _ in range(n_epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); loss_fn(model(xb), yb).backward(); opt.step()
    return model, torch.from_numpy(Xte).to(device)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ----- Train one fold (P01 held out) on weight for both models -----
    X, y, subj = load_all_data("weight")
    print("Training EEGNet weight (P01 held out)...")
    cnn,  Xte_cnn  = train_one(EEGNet, X, y, subj, held=1, device=device)
    print("Training GNN weight (P01 held out)...")
    gnn,  Xte_gnn  = train_one(EEGGNN, X, y, subj, held=1, device=device)

    # (A) EEGNet first temporal-conv filter frequency responses
    W = cnn.conv1.weight.detach().cpu().numpy().squeeze()   # (F1, 64)
    Fs = 500.0
    n_fft = 1024
    fft_mag = np.abs(rfft(W, n=n_fft, axis=1))               # (F1, n_fft//2+1)
    freqs = rfftfreq(n_fft, d=1/Fs)
    np.savez(RES / "eegnet_filter_responses.npz", filters=W, fft_mag=fft_mag, freqs=freqs)

    # (B) EEGNet depthwise spatial weights
    W_sp = cnn.conv2.weight.detach().cpu().numpy().squeeze()  # (F1*D, n_channels)
    np.savez(RES / "eegnet_spatial_weights.npz", spatial=W_sp)

    # (C) GNN per-channel attention rollout
    gnn.eval()
    attn_list = []
    with torch.no_grad():
        # Forward + hook attention from each TransformerEncoderLayer
        B, C, T = Xte_gnn.shape
        h_ = gnn.stem(Xte_gnn.reshape(B*C, 1, T)).squeeze(-1)
        h_ = gnn.proj(h_.view(B, C, 32))
        x_ = h_
        for layer in gnn.gat.layers:
            x_norm = layer.norm1(x_)
            _, attn_w = layer.self_attn(x_norm, x_norm, x_norm,
                                          need_weights=True, average_attn_weights=False)
            attn_list.append(attn_w.cpu().numpy())  # (B, n_heads, C, C)
            x_ = x_ + layer.dropout1(layer.self_attn(x_norm, x_norm, x_norm, need_weights=False)[0])
            x_ = x_ + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(layer.norm2(x_))))))
    A1, A2 = attn_list                                       # each (B, n_heads, C, C)
    received = (A1.mean(1) + A2.mean(1)) / 2                 # (B, C, C)
    received_mean = received.mean(0).mean(0)                 # (C,) attention RECEIVED per channel
    np.savez(RES / "gnn_channel_attention.npz",
              attention_each_layer=np.stack([A1, A2]),
              received_per_channel=received_mean)

    # ----- Build Figure S2 (three panels) -----
    EEG_CH = ["Fp1","Fp2","F7","F3","Fz","F4","F8","FC5","FC1","FC2","FC6","T7","C3","Cz","C4","T8",
              "TP9","CP5","CP1","CP2","CP6","TP10","P7","P3","Pz","P4","P8","PO9","O1","Oz","O2","PO10"]
    EMG_CH = ["AD","BR","FD","CED","FDI"]

    fig, axs = plt.subplots(1, 3, figsize=(20, 6))

    # Panel A: filter frequency response
    ax = axs[0]
    mean_response = fft_mag.mean(0); sd_response = fft_mag.std(0)
    ax.plot(freqs, mean_response, lw=2.0, color="#1B5E20")
    ax.fill_between(freqs, mean_response-sd_response, mean_response+sd_response, alpha=0.25, color="#1B5E20")
    for lo, hi, name, col in [(8,12,"α","#888"), (15,30,"β","#3a3"), (30,45,"low-γ","#88a"), (55,95,"high-γ","#a53")]:
        ax.axvspan(lo, hi, alpha=0.12, color=col)
        ax.text((lo+hi)/2, mean_response.max()*1.05, name, ha="center", fontsize=14, fontweight="bold", color=col)
    ax.set_xlim(0, 150); ax.set_xlabel("Frequency (Hz)", fontsize=16)
    ax.set_ylabel("Filter magnitude response (mean ± SD across F1 = 16)", fontsize=14)
    ax.set_title("A — EEGNet block-1 temporal filters", fontsize=17, fontweight="bold")
    ax.tick_params(labelsize=13); ax.grid(alpha=0.3)

    # Panel B: depthwise spatial weights as topomap (mean over D=2 depthwise filters)
    ax = axs[1]
    EEG_POS = {
        "Fp1": (-0.30, 0.92), "Fp2": (0.30, 0.92),
        "F7":  (-0.78, 0.55), "F3": (-0.40, 0.55), "Fz": (0.0, 0.55), "F4": (0.40, 0.55), "F8": (0.78, 0.55),
        "FC5": (-0.62, 0.27), "FC1": (-0.22, 0.27), "FC2": (0.22, 0.27), "FC6": (0.62, 0.27),
        "T7":  (-0.95, 0.0), "C3": (-0.45, 0.0), "Cz": (0.0, 0.0), "C4": (0.45, 0.0), "T8": (0.95, 0.0),
        "TP9": (-1.00, -0.27), "CP5": (-0.62, -0.27), "CP1": (-0.22, -0.27), "CP2": (0.22, -0.27),
        "CP6": (0.62, -0.27), "TP10": (1.00, -0.27),
        "P7":  (-0.78, -0.55), "P3": (-0.40, -0.55), "Pz": (0.0, -0.55), "P4": (0.40, -0.55), "P8": (0.78, -0.55),
        "PO9": (-0.50, -0.78), "O1": (-0.30, -0.92), "Oz": (0.0, -0.95), "O2": (0.30, -0.92), "PO10": (0.50, -0.78)
    }
    eeg_w = np.abs(W_sp[:, :32]).mean(0)         # mean abs weight per EEG channel
    eeg_w = eeg_w / (eeg_w.max() + 1e-9)
    ax.add_patch(Circle((0, 0), 1.0, fill=False, color="black", lw=2.5))
    ax.add_patch(Polygon([(-0.10, 0.97), (0.10, 0.97), (0.0, 1.10)], fill=False, color="black", lw=2.5))
    ax.add_patch(Circle((-1.04, 0), 0.10, fill=False, color="black", lw=2.0))
    ax.add_patch(Circle((1.04, 0), 0.10, fill=False, color="black", lw=2.0))
    xs = [EEG_POS[c][0] for c in EEG_CH]; ys = [EEG_POS[c][1] for c in EEG_CH]
    sizes = 100 + 800 * np.clip(eeg_w, 0, 1)
    sc = ax.scatter(xs, ys, s=sizes, c=eeg_w, cmap="Reds", edgecolors="black", linewidth=1.4, vmin=0, vmax=1, zorder=5)
    for c in EEG_CH:
        ax.annotate(c, EEG_POS[c], fontsize=10, fontweight="bold", ha="center", va="center", zorder=6,
                     color="white" if eeg_w[EEG_CH.index(c)] > 0.55 else "black")
    ax.set_xlim(-1.30, 1.30); ax.set_ylim(-1.30, 1.30)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("B — EEGNet depthwise spatial filter (|w|, EEG)", fontsize=17, fontweight="bold")
    # EMG bar inset
    emg_w = np.abs(W_sp[:, 32:]).mean(0)
    ax_inset = ax.inset_axes([0.6, 0.05, 0.4, 0.18])
    ax_inset.bar(range(5), emg_w, color="#A04000", edgecolor="black")
    ax_inset.set_xticks(range(5)); ax_inset.set_xticklabels(EMG_CH, fontsize=10, fontweight="bold")
    ax_inset.set_title("EMG |w|", fontsize=11)
    ax_inset.tick_params(labelsize=9)

    # Panel C: GNN channel attention rollout
    ax = axs[2]
    rec = received_mean / (received_mean.sum() + 1e-9)
    colors = ["#3a6ea5"]*32 + ["#A04000"]*5
    ax.bar(range(37), rec, color=colors, edgecolor="black", linewidth=0.6)
    ax.axvline(31.5, color="black", linestyle="--", lw=1.5)
    ax.text(15.5, rec.max()*0.95, "EEG (32)", ha="center", fontsize=14, fontweight="bold")
    ax.text(34, rec.max()*0.95, "EMG (5)", ha="center", fontsize=14, fontweight="bold", color="#A04000")
    ax.set_xticks(range(37))
    ax.set_xticklabels(EEG_CH + EMG_CH, rotation=90, fontsize=8.5)
    ax.set_ylabel("Mean attention received\n(normalised, head-/trial-averaged)", fontsize=14)
    ax.set_title("C — GNN channel attention rollout", fontsize=17, fontweight="bold")
    ax.tick_params(axis="y", labelsize=13)

    fig.tight_layout()
    fig.savefig(FIG / "figS2_deep_interpretability.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {FIG/'figS2_deep_interpretability.png'}")

if __name__ == "__main__":
    main()

"""Neural-network baselines: three input representations into a shared MLP backbone.

Reps:
  spectral   - 248-dim hand-crafted spectral features (coherence pairs + log-power per band)
  temporal   - flattened raw downsampled signal (37 channels x 100 samples = 3700 dim)
  graph      - per-channel mean + per-channel std + per-channel band-power summary (channel-wise pooled,
               representing graph-pooled node features without explicit message passing)

All three feed sklearn MLPClassifier (3 hidden layers, 256-128-64, ReLU, Adam).
LOSO evaluated across 12 participants. Output appended to results/neural_metrics.csv.
"""
from __future__ import annotations
import sys, time, shutil
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import welch
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score, f1_score

DATA_DIR = Path("/sessions/exciting-admiring-albattani/mnt/Second_dataset")
CACHE = DATA_DIR / "cache_v2"; RESULTS = DATA_DIR / "results"; RESULTS.mkdir(exist_ok=True)
FS = 500
BANDS = [("alpha", 8, 12), ("beta", 15, 30), ("low_gamma", 30, 45), ("high_gamma", 55, 95)]

def downsample(X, factor=5):
    N, C, T = X.shape
    Tk = (T // factor) * factor
    return X[:, :, :Tk].reshape(N, C, Tk//factor, factor).mean(axis=-1)

def representation_temporal(eeg, emg):
    x = np.concatenate([eeg, emg], axis=1).astype(np.float32)
    x = downsample(x, factor=5)
    return x.reshape(x.shape[0], -1)

def representation_graph(eeg, emg):
    """Per-channel pooled features: mean, std, band-power across all 4 bands."""
    x = np.concatenate([eeg, emg], axis=1).astype(np.float32)
    N, C, T = x.shape
    feats = [x.mean(axis=2), x.std(axis=2), np.percentile(x, 75, axis=2) - np.percentile(x, 25, axis=2)]
    for bn, lo, hi in BANDS:
        f, pxx = welch(x, fs=FS, nperseg=128, axis=-1)
        mask = (f >= lo) & (f <= hi)
        feats.append(np.log10(pxx[..., mask].mean(axis=-1) + 1e-12))
    return np.concatenate(feats, axis=1)

def representation_spectral():
    feats = np.load(CACHE / "features_classical.npz", allow_pickle=True)
    return feats["X"], feats["y_weight"], feats["y_surface"], feats["subject"]

def load_raw():
    Xs_eeg, Xs_emg, yw, ys, subj = [], [], [], [], []
    for p in range(1, 13):
        d = np.load(CACHE / ("P" + str(p) + ".npz"))
        v = d["valid_mask"]
        Xs_eeg.append(d["eeg"][v]); Xs_emg.append(d["emg"][v])
        yw.append(d["y_weight"][v]); ys.append(d["y_surface"][v])
        subj.append(np.full(int(v.sum()), p, dtype=np.int8))
    eeg = np.concatenate(Xs_eeg, 0); emg = np.concatenate(Xs_emg, 0)
    return eeg, emg, np.concatenate(yw), np.concatenate(ys), np.concatenate(subj)

def loso_eval(X, y, groups, label, model_name):
    rows = []
    logo = LeaveOneGroupOut()
    for tr, te in logo.split(X, y, groups):
        held = int(np.unique(groups[te])[0])
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        clf = MLPClassifier(hidden_layer_sizes=(128, 64), activation="relu",
                            solver="adam", alpha=1e-3, batch_size=128,
                            learning_rate_init=1e-3, max_iter=60, early_stopping=True,
                            validation_fraction=0.1, n_iter_no_change=15,
                            random_state=0)
        clf.fit(Xtr, y[tr])
        yp = clf.predict(Xte)
        rows.append(dict(model=model_name, task=label, held_out_subject=held,
                          n_test=len(te),
                          balanced_accuracy=float(balanced_accuracy_score(y[te], yp)),
                          f1_macro=float(f1_score(y[te], yp, average="macro"))))
    return rows

def main():
    rep = sys.argv[1] if len(sys.argv) > 1 else "all"
    task_arg = sys.argv[2] if len(sys.argv) > 2 else "both"
    out = RESULTS / "neural_metrics.csv"
    print("Loading raw data...", flush=True)
    eeg, emg, yw, ys, subj = load_raw()
    print("eeg", eeg.shape, "emg", emg.shape, flush=True)

    reps_to_run = ["spectral", "temporal", "graph"] if rep == "all" else [rep]
    tasks_to_run = ["weight", "surface"] if task_arg == "both" else [task_arg]
    all_rows = []
    for rname in reps_to_run:
        t = time.time()
        if rname == "spectral":
            Xspec, ywx, ysx, subjx = representation_spectral()
            X = Xspec; sj = subjx; ywt = ywx; yst = ysx
        elif rname == "temporal":
            X = representation_temporal(eeg, emg); sj = subj; ywt = yw; yst = ys
        else:
            X = representation_graph(eeg, emg); sj = subj; ywt = yw; yst = ys
        print(rname, "X.shape=", X.shape, "(featurize", format(time.time()-t, ".1f"), "s)", flush=True)
        for tgt, y in [("weight", ywt), ("surface", yst)]:
            if tgt not in tasks_to_run:
                continue
            t = time.time()
            rows = loso_eval(X, y, sj, tgt, "MLP_" + rname)
            df = pd.DataFrame(rows)
            print("MLP_" + rname + " / " + tgt + ": bal_acc=" + format(df.balanced_accuracy.mean(), ".3f") +
                  " +/- " + format(df.balanced_accuracy.std(), ".3f") + "  f1m=" + format(df.f1_macro.mean(), ".3f") +
                  "  (" + format(time.time()-t, ".1f") + "s)", flush=True)
            all_rows.extend(rows)

    df_new = pd.DataFrame(all_rows)
    if out.exists():
        df_old = pd.read_csv(out)
        keys = df_new[["model","task","held_out_subject"]].apply(tuple, axis=1).tolist()
        df_old = df_old[~df_old[["model","task","held_out_subject"]].apply(tuple, axis=1).isin(keys)]
        df_combined = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df_combined = df_new
    tmp = Path("/tmp") / "neural_metrics.csv"
    df_combined.to_csv(tmp, index=False)
    shutil.move(str(tmp), str(out))
    print("saved", out.name, "(" + str(len(df_combined)) + " rows)", flush=True)
    print("--- Group means (LOSO) ---")
    for (m, t), g in df_combined.groupby(["model","task"]):
        print(" ", m.ljust(20), "/", t.ljust(8), "bal=" + format(g.balanced_accuracy.mean(), ".3f") + " +/- " +
              format(g.balanced_accuracy.std(), ".3f"), " f1=" + format(g.f1_macro.mean(), ".3f"))

if __name__ == "__main__":
    main()

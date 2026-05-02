"""
Classical-feature baseline.

Features per trial (extracted on the cached 1-s sustained-hold epochs):

Coherence features (Welch magnitude-squared coherence; nperseg=256; 50% overlap)
    pairs:  C3, C4, Cz, FC1, FC2  x  AD, BR, FD, CED, FDI   -> 25 pairs
    bands:  alpha (8-12), beta (15-30), low-gamma (30-45), high-gamma (55-95)
    -> 25 * 4 = 100 features

Per-channel band-power
    32 EEG channels x 4 bands = 128 features
     5 EMG channels x 4 bands =  20 features

Total feature dimension per trial: 248.

Classifiers compared per task (weight 3-class, surface 3-class):
    - Logistic regression (multinomial, L2)
    - Linear SVM
    - Gradient boosting

Evaluation:
    - leave-one-subject-out cross-validation across the 12 participants
    - balanced accuracy, F1 macro
    - the LOSO test fold metrics define the classical baseline that the deep
      models must beat in `04_train_models.py`

Output: Second_dataset/results/classical_baseline_metrics.csv
        Second_dataset/cache_v2/features_classical.npz   (cached features for
        re-use by the deep-model paper writeup)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import coherence, welch
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

DATA_DIR = Path("/sessions/exciting-admiring-albattani/mnt/Second_dataset")
CACHE = DATA_DIR / "cache_v2"
RESULTS = DATA_DIR / "results"
RESULTS.mkdir(exist_ok=True)

FS = 500
BANDS = [("alpha", 8, 12), ("beta", 15, 30), ("low_gamma", 30, 45), ("high_gamma", 55, 95)]

EEG_CH = ["Fp1","Fp2","F7","F3","Fz","F4","F8","FC5","FC1","FC2","FC6","T7","C3","Cz","C4","T8",
          "TP9","CP5","CP1","CP2","CP6","TP10","P7","P3","Pz","P4","P8","PO9","O1","Oz","O2","PO10"]
EMG_CH = ["AD","BR","FD","CED","FDI"]

SEL_EEG = ["C3","C4","Cz","FC1","FC2"]
SEL_EEG_IDX = [EEG_CH.index(c) for c in SEL_EEG]


def extract_features(eeg, emg):
    """
    eeg : (n_trials, 32, 500)
    emg : (n_trials, 5,  500)
    -> (n_trials, n_features)
    """
    n = eeg.shape[0]
    feats = []
    names = []
    nperseg = 256

    # Coherence on selected pairs
    for ei, ec_name in zip(SEL_EEG_IDX, SEL_EEG):
        for mi, mc_name in enumerate(EMG_CH):
            f, cxy = coherence(eeg[:, ei, :], emg[:, mi, :], fs=FS, nperseg=nperseg, axis=-1)
            for bn, lo, hi in BANDS:
                mask = (f >= lo) & (f <= hi)
                feats.append(cxy[:, mask].mean(axis=1))
                names.append(f"coh_{ec_name}_{mc_name}_{bn}")

    # Per-channel band-power (log10 of mean PSD in band)
    for ci, ch_name in enumerate(EEG_CH):
        f, pxx = welch(eeg[:, ci, :], fs=FS, nperseg=nperseg, axis=-1)
        for bn, lo, hi in BANDS:
            mask = (f >= lo) & (f <= hi)
            feats.append(np.log10(pxx[:, mask].mean(axis=1) + 1e-12))
            names.append(f"pow_{ch_name}_{bn}")
    for ci, ch_name in enumerate(EMG_CH):
        f, pxx = welch(emg[:, ci, :], fs=FS, nperseg=nperseg, axis=-1)
        for bn, lo, hi in BANDS:
            mask = (f >= lo) & (f <= hi)
            feats.append(np.log10(pxx[:, mask].mean(axis=1) + 1e-12))
            names.append(f"pow_emg_{ch_name}_{bn}")

    X = np.stack(feats, axis=1).astype(np.float32)
    return X, names


def load_all():
    Xs, yw, ys, subj = [], [], [], []
    feature_names = None
    for p in range(1, 13):
        d = np.load(CACHE / f"P{p}.npz")
        valid = d["valid_mask"]
        eeg = d["eeg"][valid]
        emg = d["emg"][valid]
        X, names = extract_features(eeg, emg)
        Xs.append(X)
        yw.append(d["y_weight"][valid])
        ys.append(d["y_surface"][valid])
        subj.append(np.full(len(X), p, dtype=np.int8))
        if feature_names is None:
            feature_names = names
        print(f"  P{p:02d}: {X.shape}", flush=True)
    return (np.concatenate(Xs, 0),
            np.concatenate(yw, 0),
            np.concatenate(ys, 0),
            np.concatenate(subj, 0),
            feature_names)


def evaluate_loso(X, y, groups, classifier_fn, label):
    logo = LeaveOneGroupOut()
    rows = []
    for fold, (tr, te) in enumerate(logo.split(X, y, groups)):
        held = int(np.unique(groups[te])[0])
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        clf = classifier_fn()
        clf.fit(Xtr, y[tr])
        yp = clf.predict(Xte)
        bacc = balanced_accuracy_score(y[te], yp)
        f1 = f1_score(y[te], yp, average="macro")
        rows.append(dict(target=label, classifier=clf.__class__.__name__,
                         held_out_subject=held, n_test=len(te),
                         balanced_accuracy=bacc, f1_macro=f1))
    return rows


def main():
    t0 = time.time()
    print("Extracting features for all 12 participants...", flush=True)
    X, yw, ys, subj, names = load_all()
    print(f"X={X.shape}, dt={time.time()-t0:.1f}s", flush=True)

    # save features for re-use
    import shutil
    tmp = Path("/tmp") / "features_classical.npz"
    np.savez_compressed(tmp, X=X, y_weight=yw, y_surface=ys,
                        subject=subj, feature_names=np.array(names))
    out = CACHE / "features_classical.npz"
    if out.exists() and out.stat().st_size > 1024:
        # OneDrive may lock; try to overwrite anyway
        pass
    shutil.move(str(tmp), str(out))
    print(f"saved {out.name} ({out.stat().st_size/1e6:.1f} MB)", flush=True)

    classifiers = {
        "LogReg": lambda: LogisticRegression(max_iter=2000, multi_class="multinomial",
                                             C=1.0, class_weight="balanced", n_jobs=-1),
        "LinearSVM": lambda: LinearSVC(C=0.5, class_weight="balanced", max_iter=4000),
        "GBM": lambda: GradientBoostingClassifier(n_estimators=80, max_depth=3,
                                                  learning_rate=0.05),
    }

    all_rows = []
    for clf_name, clf_fn in classifiers.items():
        for task_label, y in [("weight", yw), ("surface", ys)]:
            t = time.time()
            rows = evaluate_loso(X, y, subj, clf_fn, task_label)
            for r in rows:
                r["classifier"] = clf_name
            all_rows.extend(rows)
            df = pd.DataFrame(rows)
            print(f"{clf_name} / {task_label}: bal_acc {df.balanced_accuracy.mean():.3f}"
                  f" +/- {df.balanced_accuracy.std():.3f}  (LOSO over 12 subjects)  "
                  f"f1m {df.f1_macro.mean():.3f}  ({time.time()-t:.1f}s)", flush=True)

    df_all = pd.DataFrame(all_rows)
    out_csv = RESULTS / "classical_baseline_metrics.csv"
    tmp_csv = Path("/tmp") / "classical_baseline_metrics.csv"
    df_all.to_csv(tmp_csv, index=False)
    shutil.move(str(tmp_csv), str(out_csv))
    print(f"saved {out_csv.name}", flush=True)

    print("\n--- Group means (LOSO) ---")
    for (clf, task), g in df_all.groupby(["classifier", "target"]):
        print(f"  {clf:10s} / {task:7s}  bal_acc = {g.balanced_accuracy.mean():.3f} "
              f"+/- {g.balanced_accuracy.std():.3f}  f1m = {g.f1_macro.mean():.3f}")


if __name__ == "__main__":
    main()

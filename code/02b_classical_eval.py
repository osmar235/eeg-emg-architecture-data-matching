"""Run LOSO classifier evaluation from cached features."""
from __future__ import annotations
import shutil, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

DATA_DIR = Path("/sessions/exciting-admiring-albattani/mnt/Second_dataset")
CACHE = DATA_DIR / "cache_v2"
RESULTS = DATA_DIR / "results"

CLASSIFIERS = {
    "LogReg":    lambda: LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", n_jobs=-1),
    "LinearSVM": lambda: LinearSVC(C=0.5, class_weight="balanced", max_iter=4000),
    "HGBM":      lambda: HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05, class_weight="balanced"),
    "RF":        lambda: RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced", n_jobs=-1, random_state=0),
}

def evaluate(X, y, groups, name, clf_fn, target):
    logo = LeaveOneGroupOut()
    rows = []
    for tr, te in logo.split(X, y, groups):
        held = int(np.unique(groups[te])[0])
        sc = StandardScaler().fit(X[tr])
        Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        clf = clf_fn()
        clf.fit(Xtr, y[tr])
        yp = clf.predict(Xte)
        rows.append(dict(target=target, classifier=name, held_out_subject=held, n_test=len(te), balanced_accuracy=balanced_accuracy_score(y[te], yp), f1_macro=f1_score(y[te], yp, average="macro")))
    return rows

def main():
    name = sys.argv[1] if len(sys.argv) > 1 else None
    targets = sys.argv[2:] if len(sys.argv) > 2 else ["weight", "surface"]
    feats = np.load(CACHE / "features_classical.npz", allow_pickle=True)
    X = feats["X"]; subj = feats["subject"]; y_w = feats["y_weight"]; y_s = feats["y_surface"]
    print("Features X=" + str(X.shape) + ", subjects=" + str(np.unique(subj)), flush=True)
    todo = [(k, v) for k, v in CLASSIFIERS.items() if (name is None or k == name)]
    rows = []
    for clf_name, clf_fn in todo:
        for tgt, y in [("weight", y_w), ("surface", y_s)]:
            if tgt not in targets:
                continue
            t = time.time()
            rows.extend(evaluate(X, y, subj, clf_name, clf_fn, tgt))
            df = pd.DataFrame(rows)
            sub = df[(df.classifier == clf_name) & (df.target == tgt)]
            ba = sub.balanced_accuracy.mean(); ba_sd = sub.balanced_accuracy.std(); fm = sub.f1_macro.mean()
            print(clf_name + " / " + tgt + ": bal_acc " + format(ba, ".3f") + " +/- " + format(ba_sd, ".3f") + "  f1m " + format(fm, ".3f") + "  (" + format(time.time()-t, ".1f") + "s)", flush=True)
    df_new = pd.DataFrame(rows)
    out = RESULTS / "classical_baseline_metrics.csv"
    if out.exists():
        df_old = pd.read_csv(out)
        keep = ~(df_old.set_index(["classifier", "target"]).index.isin(df_new.set_index(["classifier", "target"]).index))
        df_combined = pd.concat([df_old[keep], df_new], ignore_index=True)
    else:
        df_combined = df_new
    tmp = Path("/tmp") / "classical_baseline_metrics.csv"
    df_combined.to_csv(tmp, index=False)
    shutil.move(str(tmp), str(out))
    print("saved " + out.name + " (" + str(len(df_combined)) + " rows)", flush=True)
    print("--- Group means (LOSO) ---")
    for (clf, task), g in df_combined.groupby(["classifier", "target"]):
        print("  " + clf.ljust(10) + " / " + task.ljust(7) + "  bal_acc = " + format(g.balanced_accuracy.mean(), ".3f") + " +/- " + format(g.balanced_accuracy.std(), ".3f") + "  f1m = " + format(g.f1_macro.mean(), ".3f"))

if __name__ == "__main__":
    main()

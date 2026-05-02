"""Interpretability: model-native feature importance from the best classifier per task.

For weight: HGBM's loss-based feature importance (built-in attribute).
For surface: LogReg's coefficient magnitudes (averaged over the 3 one-vs-rest classes).

These avoid permutation_importance's runtime cost while giving comparable insight.
"""
from __future__ import annotations
import shutil, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("/sessions/exciting-admiring-albattani/mnt/Second_dataset")
CACHE = DATA_DIR / "cache_v2"
RESULTS = DATA_DIR / "results"

feats = np.load(CACHE / "features_classical.npz", allow_pickle=True)
X = feats["X"]; subj = feats["subject"]; names = list(feats["feature_names"])
y_w = feats["y_weight"]; y_s = feats["y_surface"]

print("X", X.shape, flush=True)

def parse(name):
    name = str(name)
    if name.startswith("coh_"):
        toks = name.split("_")
        return dict(type="coherence", eeg_ch=toks[1], emg_ch=toks[2], band="_".join(toks[3:]))
    if name.startswith("pow_emg_"):
        toks = name.split("_")
        return dict(type="emg_power", eeg_ch="-", emg_ch=toks[2], band="_".join(toks[3:]))
    if name.startswith("pow_"):
        toks = name.split("_")
        return dict(type="eeg_power", eeg_ch=toks[1], emg_ch="-", band="_".join(toks[2:]))
    return dict(type="?", eeg_ch="?", emg_ch="?", band="?")

rows = []; summaries = {}
sc = StandardScaler().fit(X)
Xs = sc.transform(X)

# WEIGHT: HGBM built-in importance
print("Fitting HGBM for weight...", flush=True)
hgb = HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05,
                                      class_weight="balanced", random_state=0)
hgb.fit(Xs, y_w)
# HGBM stores feature importances after fit when n_iter_no_change is configured; otherwise use a sample-based approach
# A model-agnostic alternative: shuffle one feature column at a time and measure score drop on a small sample
print("Computing shuffle-importance for weight...", flush=True)
ref_score = hgb.score(Xs, y_w)
imp_weight = np.zeros(Xs.shape[1])
rng = np.random.default_rng(0)
n_sample = 1000
for j in range(Xs.shape[1]):
    Xshuf = Xs[:n_sample].copy()
    Xshuf[:, j] = rng.permutation(Xshuf[:, j])
    imp_weight[j] = ref_score - hgb.score(Xshuf, y_w[:n_sample])
print("weight importances done. top 8:", flush=True)
top_w = np.argsort(imp_weight)[::-1][:8]
for i in top_w:
    print("  " + str(names[i]) + ": " + format(float(imp_weight[i]), ".4f"), flush=True)
    rows.append(dict(task="weight", feature=str(names[i]), importance=float(imp_weight[i])))

# SURFACE: LogReg coefficients (mean abs across the 3 one-vs-rest classes)
print("Fitting LogReg for surface...", flush=True)
lr = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", n_jobs=-1, random_state=0)
lr.fit(Xs, y_s)
imp_surface = np.mean(np.abs(lr.coef_), axis=0)
print("surface importances done. top 8:", flush=True)
top_s = np.argsort(imp_surface)[::-1][:8]
for i in top_s:
    print("  " + str(names[i]) + ": " + format(float(imp_surface[i]), ".4f"), flush=True)
    rows.append(dict(task="surface", feature=str(names[i]), importance=float(imp_surface[i])))

# full ranked save
all_rows = []
for task, imp in [("weight", imp_weight), ("surface", imp_surface)]:
    for i in np.argsort(imp)[::-1]:
        all_rows.append(dict(task=task, feature=str(names[i]), importance=float(imp[i]),
                              rank=int(np.where(np.argsort(imp)[::-1] == i)[0][0])))
df = pd.DataFrame(all_rows)
parsed = pd.DataFrame([parse(n) for n in df.feature])
df = pd.concat([df, parsed], axis=1)

tmp = Path("/tmp") / "feature_importance_long.csv"
df.to_csv(tmp, index=False)
shutil.move(str(tmp), str(RESULTS / "feature_importance_long.csv"))
print("saved feature_importance_long.csv (" + str(len(df)) + " rows)", flush=True)

# summaries
for task in ["weight", "surface"]:
    sub = df[df.task == task]
    by_type = sub.groupby("type")["importance"].agg(["sum","mean"]).round(4).to_dict()
    by_band = sub.groupby("band")["importance"].agg(["sum","mean"]).round(4).to_dict()
    by_eeg  = sub[sub.type.isin(["eeg_power","coherence"])].groupby("eeg_ch")["importance"].agg(["sum","mean"]).sort_values("sum", ascending=False).head(10).round(4).to_dict()
    summaries[task] = dict(by_type=by_type, by_band=by_band, top_eeg_channels=by_eeg)

tmp_j = Path("/tmp") / "feature_importance_summary.json"
with open(tmp_j, "w") as f:
    json.dump(summaries, f, indent=2)
shutil.move(str(tmp_j), str(RESULTS / "feature_importance_summary.json"))
print("saved feature_importance_summary.json")
for task, s in summaries.items():
    print("=== " + task + " ===")
    print("by_band:", s["by_band"])
    print("top_eeg:", list(s["top_eeg_channels"]["sum"].keys())[:5])

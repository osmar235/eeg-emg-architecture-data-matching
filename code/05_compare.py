"""Statistical comparison across all classical + neural baselines.

For each task (weight, surface):
  - aggregate per-subject scores from classical_baseline_metrics.csv and neural_metrics.csv
  - compute paired Wilcoxon test between top-2 models (one classical, one neural)
  - Friedman test across all models (paired across 12 subjects)
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

DATA_DIR = Path("/sessions/exciting-admiring-albattani/mnt/Second_dataset")
RESULTS = DATA_DIR / "results"

cl = pd.read_csv(RESULTS / "classical_baseline_metrics.csv").rename(columns={"target":"task","classifier":"model"})
nl = pd.read_csv(RESULTS / "neural_metrics.csv")
df = pd.concat([cl, nl], ignore_index=True)
df["model_class"] = df["model"].apply(lambda m: "neural" if str(m).startswith("MLP_") else "classical")

print("=== Group means (LOSO across 12 subjects) ===")
for task in ["weight", "surface"]:
    print("--- task:", task, "---")
    g = df[df.task == task].groupby("model")["balanced_accuracy"].agg(["mean","std"]).sort_values("mean", ascending=False)
    print(g.round(3).to_string())
    print()

print("=== Paired Wilcoxon: best classical vs best neural ===")
import shutil
rows = []
for task in ["weight", "surface"]:
    sub = df[df.task == task]
    means = sub.groupby("model")["balanced_accuracy"].mean()
    best_classical = means.loc[means.index.isin(sub[sub.model_class=="classical"].model)].idxmax()
    best_neural = means.loc[means.index.isin(sub[sub.model_class=="neural"].model)].idxmax()
    arr_c = sub[sub.model == best_classical].sort_values("held_out_subject")["balanced_accuracy"].values
    arr_n = sub[sub.model == best_neural].sort_values("held_out_subject")["balanced_accuracy"].values
    if len(arr_c) == len(arr_n) and len(arr_c) > 0:
        try:
            W, p = stats.wilcoxon(arr_c, arr_n)
        except Exception:
            W, p = float("nan"), float("nan")
        diff = float((arr_c - arr_n).mean())
        cohens_dz = float(diff / (arr_c - arr_n).std(ddof=1)) if (arr_c - arr_n).std(ddof=1) > 0 else float("nan")
    else:
        W, p, diff, cohens_dz = float("nan"), float("nan"), float("nan"), float("nan")
    print("task=" + task + ": " + best_classical + " vs " + best_neural +
          "; mean_diff=" + format(diff, "+.3f") + ", dz=" + format(cohens_dz, ".2f") +
          ", Wilcoxon W=" + format(W, ".0f") + ", p=" + format(p, ".3g"))
    rows.append(dict(task=task, best_classical=best_classical, best_neural=best_neural,
                     classical_mean=float(arr_c.mean()), neural_mean=float(arr_n.mean()),
                     mean_diff=diff, cohens_dz=cohens_dz, wilcoxon_W=float(W), wilcoxon_p=float(p)))

print()
print("=== Friedman across all models ===")
for task in ["weight", "surface"]:
    sub = df[df.task == task]
    pivot = sub.pivot_table(index="held_out_subject", columns="model", values="balanced_accuracy")
    pivot = pivot.dropna(how="any")
    if pivot.shape[0] >= 2:
        st, p = stats.friedmanchisquare(*[pivot[c].values for c in pivot.columns])
        print("task=" + task + ": Friedman chi2=" + format(st, ".2f") +
              ", p=" + format(p, ".3g") + " (n_subjects=" + str(pivot.shape[0]) + ", n_models=" + str(pivot.shape[1]) + ")")
        rows.append(dict(task=task, comparison="Friedman_all_models", chi2=float(st), p_value=float(p),
                         n_subjects=int(pivot.shape[0]), n_models=int(pivot.shape[1])))

# Save the stat-tests CSV
df_stats = pd.DataFrame(rows)
out = RESULTS / "comparison_stats.csv"
tmp = Path("/tmp") / "comparison_stats.csv"
df_stats.to_csv(tmp, index=False)
shutil.move(str(tmp), str(out))
print()
print("saved comparison_stats.csv")

# Also save the master combined metrics CSV for figure-generation reuse
out_all = RESULTS / "all_metrics.csv"
tmp = Path("/tmp") / "all_metrics.csv"
df.to_csv(tmp, index=False)
shutil.move(str(tmp), str(out_all))
print("saved all_metrics.csv (" + str(len(df)) + " rows)")

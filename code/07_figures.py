"""Generate publication-ready figures for the Frontiers paper.

Fig 1 - pipeline diagram (drawn in matplotlib).
Fig 2 - per-subject LOSO accuracy bars across all classifiers, separately for weight & surface.
Fig 3 - confusion matrices for the best classical and best neural model on each task (4 panels).
Fig 4 - feature-importance topomap-style summary: top features by EEG channel and frequency band.
Fig 5 - radar/heatmap: classifier-by-task performance grid.
"""
from __future__ import annotations
import shutil
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut

DATA_DIR = Path("/sessions/exciting-admiring-albattani/mnt/Second_dataset")
CACHE = DATA_DIR / "cache_v2"; RESULTS = DATA_DIR / "results"
FIG_DIR = DATA_DIR / "figures"; FIG_DIR.mkdir(exist_ok=True)

EEG_CH = ["Fp1","Fp2","F7","F3","Fz","F4","F8","FC5","FC1","FC2","FC6","T7","C3","Cz","C4","T8","TP9","CP5","CP1","CP2","CP6","TP10","P7","P3","Pz","P4","P8","PO9","O1","Oz","O2","PO10"]
EEG_POS = {  # 2-D layout (rough)
    "Fp1": (-0.3, 1.0), "Fp2": (0.3, 1.0),
    "F7": (-0.85, 0.6), "F3": (-0.4, 0.6), "Fz": (0.0, 0.6), "F4": (0.4, 0.6), "F8": (0.85, 0.6),
    "FC5": (-0.65, 0.3), "FC1": (-0.2, 0.3), "FC2": (0.2, 0.3), "FC6": (0.65, 0.3),
    "T7": (-1.0, 0.0), "C3": (-0.5, 0.0), "Cz": (0.0, 0.0), "C4": (0.5, 0.0), "T8": (1.0, 0.0),
    "TP9": (-1.05, -0.3), "CP5": (-0.65, -0.3), "CP1": (-0.2, -0.3), "CP2": (0.2, -0.3), "CP6": (0.65, -0.3), "TP10": (1.05, -0.3),
    "P7": (-0.85, -0.6), "P3": (-0.4, -0.6), "Pz": (0.0, -0.6), "P4": (0.4, -0.6), "P8": (0.85, -0.6),
    "PO9": (-0.5, -0.85), "O1": (-0.3, -1.0), "Oz": (0.0, -1.0), "O2": (0.3, -1.0), "PO10": (0.5, -0.85)
}

def save(fig, name):
    fig.tight_layout()
    tmp = Path("/tmp") / (name + ".png")
    fig.savefig(tmp, dpi=200, bbox_inches="tight")
    plt.close(fig)
    shutil.move(str(tmp), str(FIG_DIR / (name + ".png")))
    print("saved figures/" + name + ".png", flush=True)

# ----- Fig 2: per-subject LOSO accuracy bars -----
def fig2_perfold():
    cl = pd.read_csv(RESULTS/"classical_baseline_metrics.csv").rename(columns={"target":"task","classifier":"model"})
    nl = pd.read_csv(RESULTS/"neural_metrics.csv")
    df = pd.concat([cl, nl], ignore_index=True)
    order = ["LogReg","LinearSVM","HGBM","RF","MLP_spectral","MLP_graph","MLP_temporal"]
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    colors = plt.cm.tab10(np.linspace(0, 1, len(order)))
    for ax, task in zip(axs, ["weight","surface"]):
        sub = df[df.task == task]
        for j, m in enumerate(order):
            mm = sub[sub.model == m].sort_values("held_out_subject")
            if len(mm) == 0: continue
            ax.plot(mm.held_out_subject.values, mm.balanced_accuracy.values,
                    marker="o", label=m, color=colors[j], lw=1.6, markersize=5)
        ax.axhline(1/3, color="gray", linestyle="--", lw=1, label="chance")
        ax.set_title(task.capitalize() + " decoding")
        ax.set_xlabel("Held-out subject"); ax.set_xticks(range(1, 13))
        ax.set_ylim(0.2, 0.85)
    axs[0].set_ylabel("LOSO balanced accuracy")
    axs[1].legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8)
    save(fig, "fig2_perfold_accuracy")

# ----- Fig 3: confusion matrices -----
def fig3_confusion():
    feats = np.load(CACHE/"features_classical.npz", allow_pickle=True)
    X = feats["X"]; subj = feats["subject"]; y_w = feats["y_weight"]; y_s = feats["y_surface"]
    sc = StandardScaler().fit(X); Xs = sc.transform(X)
    fig, axs = plt.subplots(2, 2, figsize=(8, 8))
    titles = [("HGBM (best classical)", "weight"),
              ("MLP_graph (best neural)", "weight"),
              ("LogReg (best classical)", "surface"),
              ("MLP_graph (best neural)", "surface")]
    classifiers = [
        HistGradientBoostingClassifier(max_iter=200, max_depth=4, learning_rate=0.05, class_weight="balanced", random_state=0),
        MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60, early_stopping=True, random_state=0),
        LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", random_state=0),
        MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60, early_stopping=True, random_state=0),
    ]
    targets = [y_w, y_w, y_s, y_s]
    labels = [["165g","330g","660g"], ["165g","330g","660g"],
              ["sandpaper","suede","silk"], ["sandpaper","suede","silk"]]
    logo = LeaveOneGroupOut()
    for ax, (title, task), clf, y, lbl in zip(axs.ravel(), titles, classifiers, targets, labels):
        all_y, all_yp = [], []
        for tr, te in logo.split(Xs, y, subj):
            clf.fit(Xs[tr], y[tr])
            all_y.append(y[te]); all_yp.append(clf.predict(Xs[te]))
        cm = confusion_matrix(np.concatenate(all_y), np.concatenate(all_yp), normalize="true")
        im = ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, format(cm[i,j], ".2f"), ha="center", va="center", color="black" if cm[i,j] < 0.5 else "white", fontsize=10)
        ax.set_xticks(range(3), lbl); ax.set_yticks(range(3), lbl)
        ax.set_title(task.capitalize() + ": " + title, fontsize=10)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    save(fig, "fig3_confusion")

# ----- Fig 4: feature importance topomap -----
def fig4_importance():
    df = pd.read_csv(RESULTS/"feature_importance_long.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 5))
    for ax, task in zip(axs, ["weight","surface"]):
        sub = df[df.task == task]
        # aggregate importance per electrode (across all bands & coherence pairs that involve that EEG ch)
        eeg = sub[sub["eeg_ch"] != "-"].groupby("eeg_ch")["importance"].sum().to_dict()
        if len(eeg) == 0: continue
        vals = np.array([eeg.get(c, 0) for c in EEG_CH], dtype=float)
        if vals.max() > 0: vals = vals / vals.max()
        ax.scatter([EEG_POS[c][0] for c in EEG_CH], [EEG_POS[c][1] for c in EEG_CH],
                    s=30 + 320*np.clip(vals,0,1), c=vals, cmap="Reds", edgecolors="k")
        for c in EEG_CH:
            ax.annotate(c, EEG_POS[c], fontsize=7, ha="center", va="center")
        ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(task.capitalize() + " - feature importance by electrode (sum of band features)")
    save(fig, "fig4_importance_topo")

# ----- Fig 5: classifier x task heatmap -----
def fig5_heatmap():
    cl = pd.read_csv(RESULTS/"classical_baseline_metrics.csv").rename(columns={"target":"task","classifier":"model"})
    nl = pd.read_csv(RESULTS/"neural_metrics.csv")
    df = pd.concat([cl, nl], ignore_index=True)
    g = df.groupby(["model","task"])["balanced_accuracy"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(11, 3.5))
    im = ax.imshow(g.values, cmap="viridis", vmin=0.30, vmax=0.65, aspect="auto")
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            ax.text(j, i, format(g.values[i,j], ".3f"), ha="center", va="center", color="white" if g.values[i,j] < 0.50 else "black", fontsize=10)
    ax.set_yticks(range(g.shape[0]), g.index)
    ax.set_xticks(range(g.shape[1]), g.columns)
    ax.set_title("Mean LOSO balanced accuracy across 12 subjects")
    plt.colorbar(im, ax=ax, label="balanced accuracy")
    save(fig, "fig5_heatmap")

# ----- Fig 1: pipeline diagram -----
def fig1_pipeline():
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.set_xlim(0, 12); ax.set_ylim(0, 4); ax.axis("off")
    boxes = [
        (0.5, 1.2, 1.7, 1.6, "WAY-EEG-GAL\n12 subj x 9 sess\n3,528 trials"),
        (2.7, 1.2, 1.9, 1.6, "Preprocess\nEEG 1-100 Hz / notch / CAR\nEMG 20-500 Hz / notch / dec."),
        (5.1, 2.5, 2.0, 1.0, "Spectral\n(coh + log-pwr)"),
        (5.1, 1.4, 2.0, 1.0, "Channel-pooled\n(graph)"),
        (5.1, 0.3, 2.0, 1.0, "Raw temporal\n(flattened)"),
        (7.6, 2.0, 2.2, 1.5, "Classical\nLogReg / SVM / RF / HGBM"),
        (7.6, 0.5, 2.2, 1.5, "Neural\nMLP backbone"),
        (10.2, 1.2, 1.7, 1.6, "LOSO eval\n12-fold paired\nWilcoxon, Friedman"),
    ]
    for x, y, w, h, txt in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, fill=True, facecolor="#f0f4f8", edgecolor="#334"))
        ax.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=9)
    arrows = [((2.2, 2.0), (2.7, 2.0)), ((4.6, 2.0), (5.1, 3.0)),
              ((4.6, 2.0), (5.1, 1.9)), ((4.6, 2.0), (5.1, 0.8)),
              ((7.1, 3.0), (7.6, 2.7)), ((7.1, 1.9), (7.6, 1.7)),
              ((7.1, 0.8), (7.6, 1.0)), ((9.8, 1.7), (10.2, 2.0)),
              ((9.8, 2.7), (10.2, 2.0))]
    for a, b in arrows:
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="->", color="#334", lw=1.2,
                                      mutation_scale=12))
    ax.set_title("Pipeline overview", fontsize=11)
    save(fig, "fig1_pipeline")

if __name__ == "__main__":
    fig1_pipeline()
    fig2_perfold()
    fig3_confusion()
    fig4_importance()
    fig5_heatmap()

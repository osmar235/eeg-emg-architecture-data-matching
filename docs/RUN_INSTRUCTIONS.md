# Running the deep models locally in VS Code

This folder is synced via OneDrive, so everything you need is already on your
machine at:

    C:\Users\osmar\OneDrive\Documents\PESQUISAS\EEG_EMG_WAVELET_PAPER2026\Second_dataset\

## One-time setup

Open the project folder in VS Code, then in the integrated terminal:

```powershell
cd "C:\Users\osmar\OneDrive\Documents\PESQUISAS\EEG_EMG_WAVELET_PAPER2026\Second_dataset"
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install torch numpy pandas scikit-learn scipy matplotlib
```

If you have a CUDA GPU (much faster), use:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install numpy pandas scikit-learn scipy matplotlib
```

(Replace `cu121` with the cuda version your driver supports — see pytorch.org.)

## Run

A single command does everything:

```powershell
python code\run_complete_local.py
```

This will:

1. Verify `cache_v2/P1.npz` ... `P12.npz` are present (they are, via OneDrive
   sync). If missing, it regenerates them from the raw `.mat` files in the
   project root.
2. Train `EEGNet`, `Transformer`, and `GAT-style GNN` under leave-one-subject-out
   cross-validation across all 12 participants for both tasks (`weight` and
   `surface`). Resumable: completed (model, task, fold) rows are skipped on
   subsequent runs.
3. Update `results/deep_metrics.csv`.
4. Recompute `results/comparison_stats.csv` and `results/all_metrics.csv`,
   including Friedman tests across all classifiers (classical + neural-MLP +
   the new deep models).
5. Regenerate `figures/fig2_perfold_accuracy.png` and `figures/fig5_heatmap.png`
   so they include the deep-model columns.

## Time budget

| Hardware                        | Per fold | Full sweep (72 folds) |
|---------------------------------|----------|------------------------|
| CPU (modern laptop)             | 1–3 min  | ~60–120 min            |
| GPU (any modern card)           | ~5 s     | ~5–10 min              |

## Useful flags

```powershell
# train one model on one task, one fold (smoke test)
python code\run_complete_local.py --models cnn --tasks weight --folds 1 --epochs 5

# explicit device
python code\run_complete_local.py --device cuda
python code\run_complete_local.py --device cpu --batch-size 32

# different schedule
python code\run_complete_local.py --epochs 40 --lr 5e-4

# delete prior results and start fresh
python code\run_complete_local.py --reset

# skip figure regeneration (just write CSVs)
python code\run_complete_local.py --skip-figures
```

## When it finishes

Send me the contents of `results/deep_metrics.csv` (or just the printed
summary block) and I'll update the manuscript:

- Replace the `MLP_temporal/spectral/graph` rows in Table 1 with the real
  CNN/Transformer/GNN numbers.
- Rewrite the `§3.1` accuracies and the Wilcoxon comparisons in `§3.2-3.4`.
- Retune `§4.1` if the architectures actually beat the classical baselines
  (changes the framing from "classical features remain hard to beat" to
  "proper deep models exceed feature-engineered baselines").
- Refresh figure references.

The rest of the paper structure stays the same.

## Troubleshooting

- **"No module named torch"** — activate the venv first (`.venv\Scripts\activate`).
- **"libcudnn missing" / GPU error** — pass `--device cpu` to fall back. The
  paper just needs the numbers; CPU output is identical, just slower.
- **Out of memory** — pass `--batch-size 32` (or `--batch-size 16` on a small
  GPU). CPU runs need much less RAM.
- **Want to retrain just one architecture** — use `--models cnn` (or
  `transformer`, or `gnn`).

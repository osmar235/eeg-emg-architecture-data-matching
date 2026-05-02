# Architecture-Data Matching for EEG–EMG Decoding

> Compact deep models match classical spectral decoders during grasp-and-lift on the WAY-EEG-GAL dataset.

This repository contains the code, derived results, and figures supporting the manuscript:

> **Pinto Neto, O.** (2026). *Architecture-Data Matching for EEG-EMG Decoding: Compact Deep Models Match Classical Spectral Decoders During Grasp-and-Lift.* Submitted to **Frontiers in Neuroscience** Research Topic *"Artificial intelligence and deep learning for neural data analysis"*.

A leave-one-subject-out (LOSO) benchmark across 12 participants, 3,528 grasp-and-lift trials, comparing four classical spectral decoders (LogReg, Linear SVM, Random Forest, HGBM), three multilayer-perceptron variants, and three deep-learning architectures (a compact EEGNet-style CNN, a from-scratch 4-layer Transformer encoder, and a graph attention network over the 32 EEG + 5 EMG channel graph). Robustness analyses include bandwidth harmonisation in both directions, early-hold versus late-hold decoding, an EEG-only / EMG-only / fused modality ablation, and partial-crossing conditioning.

## Headline result

After Benjamini–Hochberg FDR correction within the primary/robustness family of 18 tests, **no deep-vs-best-classical comparison reached significance**: the GNN led nominally on weight (0.643) and the compact CNN on surface (0.565), neither significantly above HGBM (0.617) or LogReg (0.562). A **two-direction bandwidth control** (both lowpassing deep-model EMG inputs to 95 Hz and extending classical EMG features to 95–245 Hz) showed the GNN's nominal weight advantage was bandwidth-dependent rather than architectural. A **modality ablation** showed both tasks are predominantly peripherally encoded; EEG-only decoding sits at chance for both. A **partial-crossing conditioning analysis** confirmed the within-task accuracies are not artifacts of the unbalanced WAY-EEG-GAL design.

## Dataset

Raw data: **WAY-EEG-GAL** (Luciw, Jarocka, & Edin, 2014, *Sci Data* 1:140047). Publicly available from PhysioNet — not redistributed here. Place the per-session `.mat` files (`HS_P{1..12}_S{1..9}.mat` and `P{1..12}_AllLifts.mat`) at the project root before running `code/01_build_dataset.py`.

The preprocessed per-trial tensor cache (`cache_v2/P{1..12}.npz`, ≈ 240 MB total) is **not** in the repo to keep size reasonable; it is on the Zenodo archive linked above.

## Contents

```
github_release/
├── README.md                ← this file
├── LICENSE                  ← MIT
├── CITATION.cff             ← machine-readable citation
├── requirements.txt         ← Python dependencies
├── .gitignore               ← excludes caches and large files
├── code/
│   ├── 01_build_dataset.py        Preprocessing: .mat → cache_v2/P*.npz
│   ├── 02_classical_baseline.py   Spectral feature extraction (248-dim)
│   ├── 02b_classical_eval.py      Classical LOSO (LogReg, SVM, RF, HGBM)
│   ├── 03_deep_models.py          JAX/Flax CNN/Transformer/GNN (legacy CPU prototype)
│   ├── 04_neural_baselines.py     MLP variants over three input representations
│   ├── 05_compare.py              Friedman + paired Wilcoxon + BH-FDR
│   ├── 06_interpretability.py     HGBM shuffle / LogReg coefficient importance
│   ├── 07_figures.py              Generates the six paper figures
│   ├── regen_fig3.py              Refreshes Fig 4 with deep-model panels
│   ├── revision_ablations.py      All 7 robustness experiments (bandwidth, phase, modality, conformer, conditioning, interpretability, seeds)
│   ├── run_complete_local.py      Main PyTorch script: trains CNN/Transformer/GNN
│   └── run_deep_models_local.py   Earlier PyTorch driver (kept for reproducibility)
├── results/
│   ├── all_metrics.csv                         Master table: every (model, task, fold, BA, F1m)
│   ├── classical_baseline_metrics.csv          Classical decoders only
│   ├── neural_metrics.csv                      MLP variants only
│   ├── deep_metrics.csv                        CNN/Transformer/GNN only
│   ├── comparison_stats.csv                    Friedman + Wilcoxon summary
│   ├── feature_importance_long.csv             Per-feature importance, both tasks
│   ├── feature_importance_summary.json         Aggregated by type/band/electrode
│   ├── bandwidth_harmonisation.csv             95-Hz lowpass on deep-model EMG
│   ├── sym_bw_weight_ext.csv                   Symmetric: extended classical EMG bands (weight)
│   ├── sym_bw_surface_ext.csv                  Symmetric: extended classical EMG bands (surface)
│   ├── earlyhold_vs_latehold.csv               First vs last 500 ms of sustained hold
│   ├── modality_ablation.csv                   EEG-only / EMG-only / fused
│   ├── crossing_conditioning.csv               Within-condition LOSO
│   └── revision_summary.txt                    Group-means digest of robustness analyses
├── figures/
│   ├── fig1_pipeline.png
│   ├── fig2_perfold_accuracy.png
│   ├── fig3_confusion.png
│   ├── fig4_importance_topo.png
│   ├── fig5_heatmap.png
│   └── fig6_architecture_data_matching.png
└── docs/
    └── RUN_INSTRUCTIONS.md     Step-by-step local-machine setup
```

## Quick start

### 1. Setup

```bash
git clone https://github.com/osmar235/eeg-emg-architecture-data-matching.git
cd <this-repo>
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

For a CUDA GPU (recommended; the deep-model sweep finishes in 5–10 min on a 5080 vs 60–120 min on CPU):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy pandas scikit-learn scipy matplotlib jax flax optax
```

### 2. Get the WAY-EEG-GAL .mat files

Download `HS_P{1..12}_S{1..9}.mat` and `P{1..12}_AllLifts.mat` from PhysioNet (Luciw et al. 2014) and place them at the repository root. Or download the preprocessed cache from the Zenodo archive (DOI link in the citation block) and place under `cache_v2/`.

### 3. Reproduce the pipeline

```bash
# 1. Build cache_v2/P*.npz from raw .mat files (skip if you have the Zenodo cache)
python code/01_build_dataset.py

# 2. Spectral features for classical decoders
python code/02_classical_baseline.py

# 3. Classical LOSO (one classifier at a time fits in 30s; see code for splits)
python code/02b_classical_eval.py LogReg
python code/02b_classical_eval.py LinearSVM
python code/02b_classical_eval.py HGBM weight
python code/02b_classical_eval.py HGBM surface
python code/02b_classical_eval.py RF

# 4. Three input-representation MLPs
python code/04_neural_baselines.py spectral both
python code/04_neural_baselines.py graph both
python code/04_neural_baselines.py temporal weight
python code/04_neural_baselines.py temporal surface

# 5. Deep models (CNN/Transformer/GNN). Resumable; ~5-10 min on GPU.
python code/run_complete_local.py

# 6. Statistical comparisons
python code/05_compare.py

# 7. Feature importance and figures
python code/06_interpretability.py
python code/07_figures.py

# 8. Robustness analyses (bandwidth, phase, modality, conditioning, interpretability, seeds, conformer)
python code/revision_ablations.py
```

## Architectures

- **EEGNet (compact CNN, ≈ 4k parameters)** — depthwise-separable convolutions over the 32 EEG + 5 EMG channel × 500-sample tensor; F1=16, D=2, F2=32; dropout 0.4.
- **Transformer encoder (≈ 600k parameters)** — 4 layers × 8 heads × 128 dims, time-tokenised via 20-sample-stride Conv1d patch embedding plus learnable CLS token and positional embedding.
- **Graph attention network (≈ 50k parameters)** — per-channel temporal-CNN stem (Conv1d 1→16→32 with stride-4 kernels + AdaptiveAvgPool), followed by 2-layer all-pairs self-attention over the 37 channel tokens (4 heads × 64 hidden dim).

All deep models trained with AdamW (lr=1e-3, weight decay=1e-4, 30 epochs, batch=64, class-balanced cross-entropy). Single-seed training (seed=0); a 5-seed robustness re-run is provided in `revision_ablations.py exp_seeds`.

## Statistical protocol

- **Per-task omnibus:** Friedman test across all 10 decoders × 12 subjects.
- **Pairwise:** paired Wilcoxon signed-rank tests on selected decoder pairs.
- **Multiple-comparison correction:** Benjamini–Hochberg FDR within two pre-specified families:
  1. **Primary/robustness family** (18 tests): 10 model-comparison + 4 bandwidth + 4 phase contrasts.
  2. **Modality-ablation family** (18 tests): 3 decoders × 2 tasks × 3 pairwise modality comparisons.
- Effect size: Cohen's *dz* on per-subject pair differences.

## Key empirical findings

1. **Compact deep matches but does not significantly exceed classical.** GNN-vs-HGBM weight q = 0.74; CNN-vs-LogReg surface q = 1.00 (BH-FDR within primary/robustness family).
2. **GNN's nominal weight advantage is bandwidth-dependent.** With deep-model EMG lowpassed to 95 Hz: GNN drops 0.643 → 0.568 (q = 0.033). With classical EMG features extended to 95–245 Hz: HGBM rises 0.617 → 0.658, ties GNN (p = 0.38).
3. **Both tasks are predominantly peripherally encoded.** EEG-only decoding sits at chance (0.34–0.38). HGBM EMG-only weight reaches 0.712, the highest in the study.
4. **Adding EEG to EMG hurts HGBM weight (q = 0.007) and CNN surface (q = 0.012); GNN is robust** (q > 0.5), consistent with attention-as-soft-channel-selection.
5. **From-scratch 4-layer Transformer significantly underperforms** at clinical sample size (q = 0.006 both tasks). Compact convolution-attention hybrids (Conformer, MFTNet, EEG-tGAT) likely fare better and are released as a follow-up baseline in `revision_ablations.py exp_conformer`.
6. **Partial-crossing conditioning analysis** confirms the unconditioned accuracies are not artifacts of the unbalanced WAY-EEG-GAL design: GNN surface decoding within 330 g is significantly higher than the unconditioned 3-class result (Δ = +0.063, raw p = 0.009).

## Citation

If you use this repository, please cite both the manuscript and the Zenodo archive:

```bibtex
@article{PintoNeto2026FrontiersAIDL,
  author    = {Pinto Neto, Osmar},
  title     = {Architecture-Data Matching for {EEG}-{EMG} Decoding:
               Compact Deep Models Match Classical Spectral Decoders During Grasp-and-Lift},
  journal   = {Frontiers in Neuroscience},
  year      = {2026},
  note      = {Research Topic: Artificial intelligence and deep learning for neural data analysis}
}

@software{PintoNeto2026Code,
  author    = {Pinto Neto, Osmar},
  title     = {Architecture-Data Matching for EEG-EMG Decoding (code, results, figures)},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.19966634}
}
```

## License

MIT. See `LICENSE`.

## Contact

Osmar Pinto Neto — Anhembi Morumbi University, São Paulo, Brazil
arena235research@gmail.com

# Multi-View Fusion Framework (MVFF) for EEG-Based Epileptic Seizure Detection

Reproducible code accompanying the manuscript:

> **"Multi-View Time–Frequency Feature Fusion for EEG-Based Epileptic Seizure
> Detection: A Systematic Benchmark and Ablation Study"**
> Siddharth Goswami, Department of Biotechnology, Graphic Era Deemed to be
> University, Dehradun, India.
> Target venue: *IEEE Journal of Biomedical and Health Informatics (J-BHI)*.

Every number, table, and figure in the manuscript is produced by the scripts
in this repository, run in order, against the real, public **Epileptic
Seizure Recognition** dataset (Andrzejak et al., 2001; Bonn University /
UCI Machine Learning Repository / Kaggle). No results in the paper are
hand-entered — re-running the pipeline end-to-end regenerates every table
and figure from scratch.

## 1. Dataset

**Source (pick one — both give the identical, verified dataset):**

- **Kaggle** (recommended, requires a free Kaggle account):
  https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition
- **UCI Machine Learning Repository** (no account needed):
  https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition

**Original data collection reference:**
R. G. Andrzejak, K. Lehnertz, C. Rieke, F. Mormann, P. David, and C. E. Elger,
"Indications of nonlinear deterministic and finite-dimensional structures in
time series of brain electrical activity: Dependence on recording region and
brain state," *Physical Review E*, vol. 64, no. 6, p. 061907, 2001.

**Shape:** 11,500 rows × 179 columns (178 EEG samples + 1 label column `y`
with values 1–5). 500 subjects, 5 classes × 2,300 segments each, 1-second
segments sampled at ≈173.61 Hz.

A verified copy of the dataset is included at `data/dataset.csv` in this
package so the pipeline runs immediately with no setup. If you would rather
fetch it yourself, use either script below:

```bash
# Option A: official Kaggle API (requires kaggle.json credentials —
# see https://www.kaggle.com/docs/api for how to generate one)
python3 scripts/download_dataset_kaggle.py

# Option B: no-credentials fallback, downloads the same dataset from its
# public GitHub mirror
python3 scripts/download_dataset_github_mirror.py
```

## 2. Environment setup

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Tested with Python 3.12. Runs entirely on CPU (no GPU required); full
pipeline completes in well under 10 minutes on a single CPU core.

## 3. Reproducing the paper, step by step

Run from the `code/` directory, in order:

| Script | Produces | Paper section |
|---|---|---|
| `01_feature_engineering.py` | Time / frequency / wavelet feature views (`data/X_*.npy`) | III-C, Table 2 |
| `02_train_evaluate.py` | Binary model comparison + view ablation (`results/table4_*.json`, `table5_*.json`) | IV-A, IV-B, Tables 4–5, Figs 9–10 |
| `03_table6_table7.py` | 5-class results + significance tests (`results/table6_*.json`, `table7_*.json`) | IV-C, IV-D, Tables 6–7 |
| `04_holdout_fit_for_figures.py` | ROC data, confusion matrices, training curve, feature importance | IV-E–H, Figs 6–8 |
| `05_generate_figures.py` | All 10 manuscript figures (`figures/fig01`–`fig10`) | Figs 1–10 |
| `06_prepare_paper_data.py` | Formats all results into `results/paper_tables.json` for the manuscript builder | — |
| `07_build_docx.js` | Assembles `output/research_paper.docx` (run with `node`, needs `npm install docx`) | Full manuscript |

```bash
cd code/
python3 01_feature_engineering.py
python3 02_train_evaluate.py
python3 03_table6_table7.py
python3 04_holdout_fit_for_figures.py
python3 05_generate_figures.py
python3 06_prepare_paper_data.py
npm install docx            # one-time
node 07_build_docx.js
```

## 4. Repository layout

```
├── README.md                  <- this file
├── requirements.txt            <- Python dependencies
├── data/
│   ├── dataset.csv              <- the raw dataset (11,500 x 179)
│   ├── X_time.npy, X_freq.npy, X_wave.npy   <- engineered feature views
│   ├── y_binary.npy, y_multiclass.npy       <- targets
│   └── freq_feature_names.json, wave_feature_names.json
├── code/
│   ├── 01_feature_engineering.py
│   ├── 02_train_evaluate.py
│   ├── 03_table6_table7.py
│   ├── 04_holdout_fit_for_figures.py
│   ├── 05_generate_figures.py
│   ├── 06_prepare_paper_data.py
│   └── 07_build_docx.js
├── scripts/
│   ├── download_dataset_kaggle.py
│   └── download_dataset_github_mirror.py
├── results/                    <- every computed metric, as JSON (5-fold CV mean/std, per-fold arrays, significance tests)
├── figures/                    <- fig01_architecture.png … fig10_model_comparison.png
└── output/
    └── research_paper.docx      <- the assembled manuscript
```

## 5. Key results at a glance

| Task | Model | Accuracy | F1 | AUC |
|---|---|---|---|---|
| Binary (seizure vs. rest) | Proposed MVFF-XGB | 98.77% ± 0.16% | 96.91% ± 0.41% | 0.9992 ± 0.0001 |
| 5-class (all physiological states) | Proposed MVFF-XGB | 81.26% ± 1.07% | 81.19% ± 1.07% (macro) | 0.9656 ± 0.0021 (macro) |

All metrics are 5-fold stratified cross-validation, mean ± standard
deviation. See `results/table4_binary_comparison.json` and
`results/table6_multiclass.json` for full per-model breakdowns, and the
manuscript (Section IV) for complete discussion, ablation, significance
testing, and comparison with six previously published studies on this
dataset.

## 6. Reproducibility notes

- All random seeds are fixed (`random_state = 42`) throughout.
- No class balancing / oversampling is applied anywhere in the pipeline.
- Feature standardization statistics are computed within each
  cross-validation training fold only (no leakage into test folds).
- The SVM baseline is trained on a fixed stratified 3,000-segment
  subsample for computational tractability on a single CPU core; this is
  documented in the manuscript (Table 3) and does not affect any other
  model.

## 7. License / attribution

The dataset is redistributed here under the same terms as its public
Kaggle/UCI listing, for research reproducibility. If you use this code or
the accompanying manuscript, please cite the original data source
(Andrzejak et al., 2001) and this repository.

# EEG Motor Imagery Classification Pipeline

A reproducible end-to-end pipeline for EEG-based motor imagery classification using the PhysioNet EEG Motor Movement/Imagery Dataset.

## Overview

This repository demonstrates a structured, reproducible neuroscience data workflow for classifying left-hand versus right-hand motor imagery from 64-channel EEG recordings. The pipeline covers dataset inspection, preprocessing, visualization, and baseline classification using Common Spatial Patterns (CSP) and Linear Discriminant Analysis (LDA).

The primary goal is methodological clarity and reproducibility, not state-of-the-art performance. All preprocessing choices are documented and all results are generated from a single-subject analysis (S001).

## Workflow Summary

The pipeline implements a complete motor imagery classification workflow through the following stages:

1. **Preprocessing** — Bandpass filtering (8–30 Hz), epoch extraction (0–4s post-cue), baseline correction (0–0.5s), and artifact rejection (±400 µV) to isolate motor-related oscillations.
2. **Feature Extraction** — Extraction of oscillatory band power features using spatial filtering techniques optimized for motor imagery signals.
3. **CSP Spatial Filtering** — Application of Common Spatial Patterns (CSP) to maximize variance differences between left-hand and right-hand imagery classes.
4. **LDA Classification** — Training of a Linear Discriminant Analysis (LDA) classifier with automatic shrinkage on the CSP-transformed feature space.
5. **Cross-Validation** — Evaluation of model performance using 5-fold stratified cross-validation for robust accuracy estimation on the single-subject dataset.
6. **Visualization and Report Generation** — Production of topographic maps, time-frequency representations, and a comprehensive scientific report documenting all findings.

## Reproducibility Instructions

### Requirements

- Python 3.10+
- The PhysioNet EEG Motor Movement/Imagery Dataset (see `data/README_data.md` for download instructions)

### Installation

```bash
pip install -r requirements.txt
```

### Configuration

Edit `config.yaml` to set the `dataset_root` path to your local copy of the dataset:

```yaml
dataset_root: "C:/Datasets/EEG_Motor_Movement_Imagery_Dataset"
```

### Running the Pipeline

Execute the full pipeline from the repository root:

```bash
python scripts/run_pipeline.py
```

Individual stages can also be run independently:

```bash
python scripts/01_dataset_inspection.py
python scripts/02_preprocessing.py
python scripts/03_visualization.py
python scripts/04_baseline_modeling.py
```

## Expected Outputs

### Figures

| Figure | Description |
|--------|-------------|
| `01_raw_eeg_sanity_check.png` | Raw EEG traces from central channels (first 30s) |
| `02_psd_sanity_check.png` | Power spectral density of raw data (1-50 Hz) |
| `03_channel_layout.png` | 64-channel electrode montage |
| `04_erp_by_condition.png` | Average ERP at C3/Cz/C4 by condition |
| `05_epoch_image.png` | Trial-by-time heatmap at C3 |
| `06_psd_epochs.png` | PSD of preprocessed epochs by condition |
| `07_topo_power_mu_beta.png` | Topographic power maps (mu and beta bands) |
| `08_tfr_comparison.png` | Time-frequency representations at C3/C4 |
| `09_csp_patterns.png` | CSP spatial filter patterns |
| `10_confusion_matrix.png` | Classification confusion matrix |

### Metrics

Classification performance is saved to `outputs/metrics/baseline_metrics.json`. Expected performance for S001:

- **Mean CV accuracy:** ~84% (±9%)
- **Task:** Left fist vs. right fist motor imagery

### Report

A full scientific report is provided in `docs/EEG_Motor_Imagery_Report.pdf`.

## Assumptions and Scope

- Analysis uses a **single subject** (S001) from the 109-subject dataset
- Results are specific to the left-vs-right fist motor imagery task
- No population-level claims are made from single-subject results
- No advanced artifact correction (ICA) is applied; only amplitude thresholding is used
- This repository demonstrates a methodological workflow, not clinical validity
- No deep learning or hyperparameter optimization is performed

## Project Structure

```
EEG-Motor-Imagery-Pipeline/
├── README.md                    <- This file
├── requirements.txt             <- Python dependencies
├── config.yaml                  <- Runtime configuration (dataset path)
├── .gitignore
├── data/
│   └── README_data.md           <- Dataset download instructions
├── scripts/
│   ├── run_pipeline.py          <- Master script (runs all stages)
│   ├── 01_dataset_inspection.py <- Stage 1: Inspect and validate dataset
│   ├── 02_preprocessing.py      <- Stage 2: Filter, epoch, and clean
│   ├── 03_visualization.py      <- Stage 3: Topomaps, TFR, CSP patterns
│   └── 04_baseline_modeling.py  <- Stage 4: CSP + LDA classification
├── outputs/
│   ├── figures/                 <- Generated figures (empty until pipeline runs)
│   ├── metrics/                 <- Classification metrics JSON
│   └── sample_results/          <- Pre-generated example outputs
└── docs/
    └── EEG_Motor_Imagery_Report.pdf  <- Full scientific report
```

## AI-Assisted Workflow Note

> This pipeline was developed using a structured AI-assisted workflow designed to surface assumptions, enforce reproducibility, and enable rapid iteration. All preprocessing, modeling, and reporting steps were human-supervised and reproducible.

## Citations

Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., Wolpaw, J.R. *BCI2000: A General-Purpose Brain-Computer Interface (BCI) System.* IEEE Transactions on Biomedical Engineering, 51(6):1034-1043, 2004.

Goldberger, A.L., Amaral, L.A.N., Glass, L., Hausdorff, J.M., Ivanov, P.C., Mark, R.G., ... Stanley, H.E. *PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals.* Circulation, 101(23), e215-e220, 2000.

## License

The EEG Motor Movement/Imagery Dataset is released under the [Open Data Commons Attribution License v1.0](https://physionet.org/content/eegmmidb/view-license/1.0.0/).

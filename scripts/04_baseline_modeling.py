"""
04_baseline_modeling.py
=======================
Phase 4: Baseline modeling for motor imagery classification.

Uses the preprocessed epochs to train and evaluate a CSP + LDA pipeline
for left-vs-right fist motor imagery classification.

Task:
- Subject: S001
- Runs: R04, R08, R12 (motor imagery, left vs right fist)
- Labels: T1 (left fist), T2 (right fist)

Pipeline:
- Load preprocessed epochs (.fif)
- CSP feature extraction (6 components)
- LDA classification (shrinkage)
- 5-fold stratified cross-validation

Outputs:
  - outputs/metrics/baseline_metrics.json
  - outputs/figures/10_confusion_matrix.png

Usage:
  python scripts/04_baseline_modeling.py
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline

matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
EPOCHS_PATH = REPO_ROOT / "outputs" / "epochs" / "S001_motor_imagery_epo.fif"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"
METRICS_DIR = REPO_ROOT / "outputs" / "metrics"

for out_dir in (FIGURES_DIR, METRICS_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)

SUBJECT = "S001"
RUNS = ("R04", "R08", "R12")
EXPECTED_EVENT_CODES = {1, 2}
LABEL_ID_TO_NAME = {0: "Left fist (T1)", 1: "Right fist (T2)"}


def _load_preprocessed_epochs(epochs_path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Load preprocessed epochs."""
    if not epochs_path.exists():
        raise FileNotFoundError(
            f"Preprocessed epochs file not found: {epochs_path}. "
            "Run 02_preprocessing.py first."
        )

    epochs = mne.read_epochs(str(epochs_path), preload=False, verbose=False)
    x = epochs.get_data(copy=True)
    event_codes = epochs.events[:, 2]

    bad_codes = sorted(set(int(c) for c in event_codes) - EXPECTED_EVENT_CODES)
    if bad_codes:
        raise ValueError(f"Unexpected event codes: {bad_codes}. Expected only {sorted(EXPECTED_EVENT_CODES)}.")

    y = event_codes - 1  # Map {1,2} -> {0,1}
    details = {
        "n_channels": int(x.shape[1]),
        "n_times": int(x.shape[2]),
    }
    return x, y, details


def _plot_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_labels = [LABEL_ID_TO_NAME[0], LABEL_ID_TO_NAME[1]]
    ax.set_xticks([0, 1], labels=tick_labels, rotation=20, ha="right")
    ax.set_yticks([0, 1], labels=tick_labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("S001 Motor Imagery Baseline (CSP + LDA)\nConfusion Matrix")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    x, y, epoch_details = _load_preprocessed_epochs(EPOCHS_PATH)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    clf = Pipeline(
        steps=[
            ("csp", CSP(n_components=6, log=True, norm_trace=False)),
            ("lda", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
        ]
    )

    fold_scores = cross_val_score(clf, x, y, cv=cv, scoring="accuracy")
    y_pred = cross_val_predict(clf, x, y, cv=cv)

    cm = confusion_matrix(y, y_pred, labels=[0, 1])
    report = classification_report(
        y, y_pred, labels=[0, 1],
        target_names=[LABEL_ID_TO_NAME[0], LABEL_ID_TO_NAME[1]],
        output_dict=True, zero_division=0,
    )

    metrics = {
        "timestamp": datetime.now().isoformat(),
        "subject": SUBJECT,
        "runs": list(RUNS),
        "pipeline": {
            "preprocessing": {
                "filter_hz": [8.0, 30.0],
                "epoch_window_sec": [0.0, 4.0],
                "baseline_window_sec": [0.0, 0.5],
                "artifact_reject_uv_peak_to_peak": 400,
            },
            "features": "CSP (6 components)",
            "classifier": "LDA (lsqr, shrinkage=auto)",
            "cross_validation": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        },
        "n_epochs_total": int(len(y)),
        "n_channels": epoch_details["n_channels"],
        "n_times": epoch_details["n_times"],
        "class_counts": {
            LABEL_ID_TO_NAME[class_id]: int(count)
            for class_id, count in sorted(Counter(y).items())
        },
        "accuracy": {
            "fold_scores": [float(s) for s in fold_scores],
            "mean": float(np.mean(fold_scores)),
            "std": float(np.std(fold_scores)),
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }

    metrics_path = METRICS_DIR / "baseline_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm_path = FIGURES_DIR / "10_confusion_matrix.png"
    _plot_confusion_matrix(cm, cm_path)

    print("Baseline modeling complete.")
    print(f"Metrics: {metrics_path}")
    print(f"Figure:  {cm_path}")
    print(f"Mean CV accuracy: {metrics['accuracy']['mean']:.4f} +/- {metrics['accuracy']['std']:.4f}")


if __name__ == "__main__":
    main()

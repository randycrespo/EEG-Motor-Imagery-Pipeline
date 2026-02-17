"""
03_visualization.py
===================
Phase 3: Advanced visualizations for motor imagery analysis.

Uses the preprocessed epochs to generate:
1. Topographic maps of Mu and Beta power (with colorbars)
2. Time-Frequency Representation (TFR) plots
3. CSP spatial patterns (2x2 grid layout)

Outputs:
  - outputs/figures/07_topo_power_mu_beta.png
  - outputs/figures/08_tfr_comparison.png
  - outputs/figures/09_csp_patterns.png

Usage:
  python scripts/03_visualization.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import mne
import numpy as np
from mne.decoding import CSP

matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
EPOCHS_PATH = REPO_ROOT / "outputs" / "epochs" / "S001_motor_imagery_epo.fif"
FIGURES_DIR = REPO_ROOT / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SUBJECT = "S001"
EVENT_ID = {"T1": 1, "T2": 2}
LABEL_NAMES = {1: "Left fist (T1)", 2: "Right fist (T2)"}


def plot_topomaps_with_colorbars(epochs: mne.Epochs, output_path: Path) -> None:
    """Plot topographic maps for Mu and Beta bands with colorbars."""
    print("Generating topographic maps with colorbars...")
    bands = {"Mu (8\u201313 Hz)": (8, 13), "Beta (13\u201330 Hz)": (13, 30)}

    fig = plt.figure(figsize=(11, 9))
    gs = GridSpec(2, 3, width_ratios=[1, 1, 0.06], wspace=0.3, hspace=0.35, figure=fig)

    for i, (band_name, (fmin, fmax)) in enumerate(bands.items()):
        vmin_row, vmax_row = np.inf, -np.inf
        data_row = []

        for j, (event_name, event_code) in enumerate(EVENT_ID.items()):
            condition = epochs[event_name]
            spectrum = condition.compute_psd(method="welch", fmin=fmin, fmax=fmax, verbose=False)
            psds = spectrum.get_data()
            mean_psd = psds.mean(axis=(0, 2))
            data_row.append(mean_psd)
            vmin_row = min(vmin_row, mean_psd.min())
            vmax_row = max(vmax_row, mean_psd.max())

        im = None
        for j, (event_name, event_code) in enumerate(EVENT_ID.items()):
            ax = fig.add_subplot(gs[i, j])
            im, _ = mne.viz.plot_topomap(
                data_row[j], epochs[event_name].info, axes=ax,
                show=False, vlim=(vmin_row, vmax_row),
            )
            ax.set_title(f"{band_name}\n{LABEL_NAMES[event_code]}", fontsize=11)

        cbar_ax = fig.add_subplot(gs[i, 2])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label("Mean PSD (V\u00b2/Hz)", fontsize=9)

    fig.suptitle(f"Topographic Power Distribution \u2014 {SUBJECT} Motor Imagery", fontsize=13, y=0.98)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_tfr(epochs: mne.Epochs, output_path: Path) -> None:
    """Plot Time-Frequency Representation (TFR) for C3 and C4."""
    print("Generating TFR plots...")
    freqs = np.arange(7, 31, 1)
    n_cycles = freqs / 2.0

    channels = ["C3", "C4"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for i, ch in enumerate(channels):
        for j, (event_name, event_code) in enumerate(EVENT_ID.items()):
            condition = epochs[event_name]
            tfr = mne.time_frequency.tfr_morlet(
                condition, freqs=freqs, n_cycles=n_cycles,
                picks=[ch], return_itc=False, verbose=False
            )
            tfr.plot(
                [0], baseline=(0, 0.5), mode="logratio",
                axes=axes[i, j], show=False, colorbar=True
            )
            axes[i, j].set_title(f"TFR {ch} - {LABEL_NAMES[event_code]}")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_csp_patterns(epochs: mne.Epochs, output_path: Path) -> None:
    """Fit CSP and plot spatial patterns in a 2x2 grid."""
    print("Generating CSP patterns (2x2 layout)...")
    X = epochs.get_data()
    y = epochs.events[:, 2]

    csp = CSP(n_components=4, reg=None, log=True, norm_trace=False)
    csp.fit(X, y)

    fig, axes = plt.subplots(2, 2, figsize=(8, 7))
    axes_flat = axes.flatten()
    patterns = csp.patterns_.T  # (n_channels, n_components)

    for idx in range(4):
        mne.viz.plot_topomap(
            patterns[:, idx], epochs.info,
            axes=axes_flat[idx], show=False,
        )
        axes_flat[idx].set_title(f"CSP Component {idx + 1}", fontsize=11)

    fig.suptitle(f"CSP Spatial Patterns \u2014 {SUBJECT} Motor Imagery", fontsize=13, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def main() -> None:
    if not EPOCHS_PATH.exists():
        print(f"Error: Preprocessed epochs not found at {EPOCHS_PATH}")
        print("Run 02_preprocessing.py first.")
        return

    epochs = mne.read_epochs(str(EPOCHS_PATH), preload=True, verbose=False)

    plot_topomaps_with_colorbars(epochs, FIGURES_DIR / "07_topo_power_mu_beta.png")
    plot_tfr(epochs, FIGURES_DIR / "08_tfr_comparison.png")
    plot_csp_patterns(epochs, FIGURES_DIR / "09_csp_patterns.png")

    print("\nAdvanced visualizations complete.")


if __name__ == "__main__":
    main()

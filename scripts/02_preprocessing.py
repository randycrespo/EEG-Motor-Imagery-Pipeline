"""
02_preprocessing.py
===================
Phase 2: Preprocessing and epoching pipeline for the
EEG Motor Movement/Imagery Dataset.

Subject: S001
Runs: R04, R08, R12 (motor imagery — left fist vs right fist)
Events: T1 = left fist imagery, T2 = right fist imagery

Pipeline:
  1. Load raw EDF files for each run
  2. Clean channel names (strip trailing dots)
  3. Set standard 10-10 montage
  4. Pick EEG channels only
  5. Bandpass filter 8-30 Hz (mu and beta bands)
  6. Extract epochs around T1/T2 events (0.0 to 4.0s post-cue)
  7. Apply baseline correction (mean of first 0.5s subtracted)
  8. Reject epochs exceeding amplitude threshold (±400 µV)
  9. Concatenate across runs
 10. Save cleaned epochs as .fif for downstream reuse

Outputs:
  - outputs/epochs/S001_motor_imagery_epo.fif
  - outputs/reports/02_preprocessing_report.md
  - outputs/figures/04_erp_by_condition.png
  - outputs/figures/05_epoch_image.png
  - outputs/figures/06_psd_epochs.png

Usage:
  python scripts/02_preprocessing.py
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np
import yaml

matplotlib.use("Agg")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"

FIGURES_DIR = REPO_ROOT / "outputs" / "figures"
REPORTS_DIR = REPO_ROOT / "outputs" / "reports"
EPOCHS_DIR = REPO_ROOT / "outputs" / "epochs"

for d in (FIGURES_DIR, REPORTS_DIR, EPOCHS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
SUBJECT = "S001"
RUNS = ["R04", "R08", "R12"]
ANNOTATION_EVENT_ID = {"T1": 1, "T2": 2}
LABEL_NAMES = {1: "Left fist (T1)", 2: "Right fist (T2)"}

FILTER_L_FREQ = 8.0
FILTER_H_FREQ = 30.0
EPOCH_TMIN = 0.0
EPOCH_TMAX = 4.0
BASELINE = (0.0, 0.5)
REJECT_THRESHOLD = 400e-6  # ±400 µV peak-to-peak rejection


def clean_channel_names(raw: mne.io.BaseRaw) -> dict[str, str]:
    """Strip trailing dots and fix case to match standard_1005 montage."""
    PREFIX_MAP = {
        "Fc": "FC", "Cp": "CP", "Af": "AF",
        "Ft": "FT", "Tp": "TP", "Po": "PO",
    }

    rename_map: dict[str, str] = {}
    seen: set[str] = set()
    for old_name in raw.ch_names:
        base = old_name.rstrip(".")
        for wrong, correct in PREFIX_MAP.items():
            if base.startswith(wrong):
                base = correct + base[len(wrong):]
                break
        new_name = base
        suffix = 1
        while new_name in seen:
            suffix += 1
            new_name = f"{base}_{suffix}"
        rename_map[old_name] = new_name
        seen.add(new_name)
    raw.rename_channels(rename_map)
    return rename_map


def set_montage(raw: mne.io.BaseRaw) -> None:
    """Set the standard 10-10 montage for electrode positions."""
    montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="warn")


def load_and_preprocess_run(edf_path: Path) -> mne.Epochs | None:
    """Load a single run, preprocess, and return epochs."""
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
    clean_channel_names(raw)
    set_montage(raw)
    raw.pick("eeg")
    raw.filter(l_freq=FILTER_L_FREQ, h_freq=FILTER_H_FREQ, method="fir", verbose=False)

    events, event_id = mne.events_from_annotations(
        raw, event_id=ANNOTATION_EVENT_ID, verbose=False
    )

    if len(events) == 0:
        print(f"  WARNING: No T1/T2 events found in {edf_path.name}")
        return None

    epochs = mne.Epochs(
        raw, events, event_id=event_id,
        tmin=EPOCH_TMIN, tmax=EPOCH_TMAX,
        baseline=BASELINE, preload=True, picks="eeg",
        reject={"eeg": REJECT_THRESHOLD},
        reject_by_annotation=True, verbose=False,
    )
    return epochs


def plot_erp_by_condition(epochs: mne.Epochs, output_path: Path) -> None:
    """Plot average ERP for each condition at key motor channels."""
    channels = ["C3", "Cz", "C4"]
    available = [ch for ch in channels if ch in epochs.ch_names]
    if not available:
        print("  WARNING: Motor channels C3/Cz/C4 not found, skipping ERP plot")
        return

    fig, axes = plt.subplots(1, len(available), figsize=(5 * len(available), 4))
    if len(available) == 1:
        axes = [axes]

    times = epochs.times
    for ax, ch in zip(axes, available):
        ch_idx = epochs.ch_names.index(ch)
        for event_name, event_code in ANNOTATION_EVENT_ID.items():
            condition_epochs = epochs[event_name]
            data = condition_epochs.get_data(copy=True)[:, ch_idx, :]
            mean = data.mean(axis=0) * 1e6
            sem = (data.std(axis=0) / np.sqrt(data.shape[0])) * 1e6
            label = LABEL_NAMES[event_code]
            line, = ax.plot(times, mean, label=label)
            ax.fill_between(times, mean - sem, mean + sem, alpha=0.2, color=line.get_color())
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Amplitude (µV)")
        ax.set_title(f"Channel {ch}")
        ax.legend(fontsize=8)
        ax.axvline(0, color="k", linestyle="--", alpha=0.5, linewidth=0.8)
        ax.axhline(0, color="k", linestyle="-", alpha=0.3, linewidth=0.5)

    fig.suptitle(f"Average ERP by Condition — {SUBJECT} Motor Imagery", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved ERP plot: {output_path}")


def plot_epoch_image(epochs: mne.Epochs, output_path: Path) -> None:
    """Plot epoch image (trial x time heatmap) for channel C3."""
    ch = "C3"
    if ch not in epochs.ch_names:
        print(f"  WARNING: Channel {ch} not found, skipping epoch image")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (event_name, event_code) in zip(axes, ANNOTATION_EVENT_ID.items()):
        condition = epochs[event_name]
        ch_idx = condition.ch_names.index(ch)
        data = condition.get_data(copy=True)[:, ch_idx, :] * 1e6

        im = ax.imshow(
            data, aspect="auto", origin="lower",
            extent=[epochs.times[0], epochs.times[-1], 0, data.shape[0]],
            cmap="RdBu_r", vmin=-30, vmax=30,
        )
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Trial")
        ax.set_title(f"{LABEL_NAMES[event_code]} — {ch}")
        fig.colorbar(im, ax=ax, label="µV")

    fig.suptitle(f"Epoch Image — {SUBJECT} Motor Imagery", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved epoch image: {output_path}")


def plot_psd_epochs(epochs: mne.Epochs, output_path: Path) -> None:
    """Plot PSD of epochs by condition."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for event_name, event_code in ANNOTATION_EVENT_ID.items():
        condition = epochs[event_name]
        spectrum = condition.compute_psd(method="welch", fmin=1, fmax=45, verbose=False)
        psds = spectrum.get_data()
        freqs = spectrum.freqs
        mean_psd = psds.mean(axis=(0, 1))
        mean_psd_db = 10 * np.log10(mean_psd + 1e-30)
        ax.plot(freqs, mean_psd_db, label=LABEL_NAMES[event_code])

    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power (dB)")
    ax.set_title(f"Power Spectral Density — {SUBJECT} Motor Imagery Epochs")
    ax.legend()
    ax.axvspan(8, 13, alpha=0.1, color="green", label="Mu band")
    ax.axvspan(13, 30, alpha=0.1, color="orange", label="Beta band")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved PSD plot: {output_path}")


def write_report(epochs, run_stats, report_path, epochs_path):
    """Write the preprocessing report."""
    total_before = sum(r["n_before_rejection"] for r in run_stats)
    total_after = len(epochs)
    total_rejected = total_before - total_after
    n_t1 = len(epochs["T1"])
    n_t2 = len(epochs["T2"])

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# Preprocessing & Epoching Report\n\n")
        f.write(f"**Generated:** {datetime.now().isoformat()}\n\n")
        f.write(f"**Subject:** `{SUBJECT}`\n")
        f.write(f"**Runs:** `{', '.join(RUNS)}`\n")
        f.write("**Task:** Left fist vs right fist motor imagery (T1 vs T2)\n\n")
        f.write("## Preprocessing Pipeline\n\n")
        f.write("| Step | Parameter | Value |\n")
        f.write("|------|-----------|-------|\n")
        f.write("| Channel cleaning | Method | Strip trailing dots from names |\n")
        f.write("| Montage | Standard | 10-10 |\n")
        f.write("| Channel selection | Type | EEG only (64 channels) |\n")
        f.write(f"| Bandpass filter | Range | {FILTER_L_FREQ}-{FILTER_H_FREQ} Hz (FIR) |\n")
        f.write(f"| Epoching | Window | {EPOCH_TMIN} to {EPOCH_TMAX}s post-cue |\n")
        f.write(f"| Baseline correction | Window | {BASELINE[0]} to {BASELINE[1]}s (mean subtracted) |\n")
        f.write(f"| Artifact rejection | Threshold | ±{REJECT_THRESHOLD*1e6:.0f} µV |\n\n")
        f.write("## Per-Run Summary\n\n")
        f.write("| Run | Events Found | Before Rejection | After Rejection | Rejected |\n")
        f.write("|-----|-------------|-----------------|----------------|----------|\n")
        for r in run_stats:
            f.write(f"| {r['run']} | {r['n_events']} | {r['n_before_rejection']} "
                    f"| {r['n_after_rejection']} | {r['n_rejected']} |\n")
        f.write(f"| **Total** | **{sum(r['n_events'] for r in run_stats)}** "
                f"| **{total_before}** | **{total_after}** | **{total_rejected}** |\n\n")
        f.write("## Final Epoch Counts\n\n")
        f.write(f"- **Total clean epochs:** {total_after}\n")
        f.write(f"- **Left fist (T1):** {n_t1}\n")
        f.write(f"- **Right fist (T2):** {n_t2}\n")
        f.write(f"- **Rejected:** {total_rejected} ({100*total_rejected/max(total_before,1):.1f}%)\n")

    print(f"  Saved report: {report_path}")


def main() -> None:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    dataset_root = Path(config["dataset_root"])

    print(f"Dataset root: {dataset_root}")
    print(f"Subject: {SUBJECT}")
    print(f"Runs: {RUNS}")
    print(f"Filter: {FILTER_L_FREQ}-{FILTER_H_FREQ} Hz")
    print(f"Epoch window: {EPOCH_TMIN} to {EPOCH_TMAX}s")
    print(f"Baseline correction: {BASELINE[0]} to {BASELINE[1]}s")
    print(f"Artifact rejection: ±{REJECT_THRESHOLD*1e6:.0f} µV")
    print()

    all_epochs = []
    run_stats = []

    for run in RUNS:
        edf_path = dataset_root / SUBJECT / f"{SUBJECT}{run}.edf"
        print(f"Processing {edf_path.name}...")

        if not edf_path.exists():
            print(f"  ERROR: File not found: {edf_path}")
            continue

        epochs = load_and_preprocess_run(edf_path)
        if epochs is None:
            continue

        n_before = len(epochs.drop_log)
        n_after = len(epochs)
        n_rejected = n_before - n_after
        n_t1 = len(epochs["T1"])
        n_t2 = len(epochs["T2"])

        print(f"  Events found: {n_before}")
        print(f"  Epochs after rejection: {n_after} (T1={n_t1}, T2={n_t2})")
        print(f"  Rejected: {n_rejected}")

        run_stats.append({
            "run": run,
            "n_events": n_before,
            "n_before_rejection": n_before,
            "n_after_rejection": n_after,
            "n_rejected": n_rejected,
        })
        all_epochs.append(epochs)

    if not all_epochs:
        print("ERROR: No epochs extracted. Aborting.")
        return

    print("\nConcatenating epochs across runs...")
    combined_epochs = mne.concatenate_epochs(all_epochs)
    print(f"Total epochs: {len(combined_epochs)} (T1={len(combined_epochs['T1'])}, T2={len(combined_epochs['T2'])})")

    epochs_path = EPOCHS_DIR / f"{SUBJECT}_motor_imagery_epo.fif"
    combined_epochs.save(str(epochs_path), overwrite=True, verbose=False)
    print(f"Saved epochs: {epochs_path}")

    print("\nGenerating visualizations...")
    plot_erp_by_condition(combined_epochs, FIGURES_DIR / "04_erp_by_condition.png")
    plot_epoch_image(combined_epochs, FIGURES_DIR / "05_epoch_image.png")
    plot_psd_epochs(combined_epochs, FIGURES_DIR / "06_psd_epochs.png")

    print("\nWriting report...")
    write_report(combined_epochs, run_stats, REPORTS_DIR / "02_preprocessing_report.md", epochs_path)

    print("\nPreprocessing complete!")


if __name__ == "__main__":
    main()

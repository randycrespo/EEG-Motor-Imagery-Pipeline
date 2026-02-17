"""
run_pipeline.py
===============
Master script that executes the full EEG motor imagery analysis pipeline.

Stages:
  1. Dataset inspection and validation
  2. Preprocessing and epoching
  3. Advanced visualization
  4. Baseline classification modeling

Usage:
  python scripts/run_pipeline.py

All outputs are written to the outputs/ directory.
"""

import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent


def run_stage(script_name: str, description: str) -> None:
    """Run a pipeline stage script and check for errors."""
    script_path = SCRIPTS_DIR / script_name
    print()
    print("=" * 70)
    print(f"STAGE: {description}")
    print(f"Script: {script_name}")
    print("=" * 70)
    print()

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(SCRIPTS_DIR.parent),
    )

    if result.returncode != 0:
        print(f"\nERROR: {script_name} exited with code {result.returncode}")
        sys.exit(result.returncode)

    print(f"\n--- {description} complete ---")


def main() -> None:
    print("EEG Motor Imagery Analysis Pipeline")
    print("=" * 70)
    print("This script runs the full pipeline end-to-end.")
    print("Outputs will be written to the outputs/ directory.")
    print()

    stages = [
        ("01_dataset_inspection.py", "Dataset Inspection & Validation"),
        ("02_preprocessing.py", "Preprocessing & Epoching"),
        ("03_visualization.py", "Advanced Visualization"),
        ("04_baseline_modeling.py", "Baseline Classification Modeling"),
    ]

    for script_name, description in stages:
        run_stage(script_name, description)

    print()
    print("=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print()
    print("Generated outputs:")
    print("  Figures:  outputs/figures/")
    print("  Epochs:   outputs/epochs/")
    print("  Metrics:  outputs/metrics/")
    print("  Reports:  outputs/reports/")


if __name__ == "__main__":
    main()

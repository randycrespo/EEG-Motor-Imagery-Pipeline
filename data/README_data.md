# Dataset Information

## EEG Motor Movement/Imagery Dataset

This pipeline uses the **EEG Motor Movement/Imagery Dataset** from PhysioNet.

### How to Obtain the Dataset

1. Visit the PhysioNet dataset page:
   https://physionet.org/content/eegmmidb/1.0.0/

2. Download the full dataset. You can use the PhysioNet command-line tools:
   ```
   wget -r -N -c -np https://physionet.org/files/eegmmidb/1.0.0/
   ```
   Or download manually from the web interface.

3. Extract the dataset to a local directory.

4. Update the `dataset_root` path in `config.yaml` at the repository root to point to your extracted dataset location.

### Dataset Overview

- **Subjects:** 109
- **Runs per subject:** 14
- **Channels:** 64 EEG channels (10-10 system)
- **Sampling rate:** 160 Hz
- **File format:** EDF (European Data Format)
- **Tasks:** Baseline (eyes open/closed), motor execution, and motor imagery for left fist, right fist, both fists, and both feet

### Runs Used in This Pipeline

This pipeline analyzes **Subject S001**, motor imagery runs only:

| Run | Task |
|-----|------|
| R04 | Motor imagery: left fist (T1) vs right fist (T2) |
| R08 | Motor imagery: left fist (T1) vs right fist (T2) |
| R12 | Motor imagery: left fist (T1) vs right fist (T2) |

### License

This dataset is released under the **Open Data Commons Attribution License v1.0**.

### Required Citations

Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., Wolpaw, J.R.
*BCI2000: A General-Purpose Brain-Computer Interface (BCI) System.*
IEEE Transactions on Biomedical Engineering, 51(6):1034-1043, 2004.

Goldberger, A.L., Amaral, L.A.N., Glass, L., Hausdorff, J.M., Ivanov, P.C., Mark, R.G., ... Stanley, H.E.
*PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals.*
Circulation, 101(23), e215-e220, 2000.

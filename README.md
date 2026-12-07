# FMCAD

Code for *Frequency-Selective Mamba with Patch-Wise Channel Modeling for Multivariate Time Series Anomaly Detection*.

## Setup

Use Linux x86-64, Python 3.10 and an NVIDIA GPU compatible with CUDA 11.8.

```bash
git clone https://github.com/Mesili0506/FMCAD-TSAD.git
cd FMCAD-TSAD
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.4.0
python -m pip install -r requirements.txt
python -m pip install "mamba-ssm @ https://github.com/state-spaces/mamba/releases/download/v2.2.3/mamba_ssm-2.2.3%2Bcu11torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
curl -fL https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/3da9a2e9792adadef58e292ada348d8dc5ae506d/omni_anomaly/spot.py -o spot.py
```

## Data

Place the preprocessed files under `dataset/`. Use binary labels where `1` indicates an anomaly.

| Directory | Required files |
| --- | --- |
| `PSM` | `train.csv`, `test.csv`, `test_label.csv` |
| `MSL` | `MSL_train.npy`, `MSL_test.npy`, `MSL_test_label.npy` |
| `SWaT` | `swat_train2.csv`, `swat2.csv` |

PSM CSVs start with a timestamp or index column. SWaT CSVs end with a label column. SWaT data are provided by iTrust, Centre for Research in Cyber Security, Singapore University of Technology and Design. [Time-Series-Library datasets](https://github.com/thuml/Time-Series-Library#datasets) · [DCdetector](https://github.com/DAMO-DI-ML/KDD2023-DCdetector) · [iTrust datasets](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/)

## Train and evaluate

```bash
bash scripts/anomaly_detection/MSL/FMCAD.sh --output ./runs/MSL
```

Choose the launcher for your dataset in `scripts/anomaly_detection/`. Use `--data-root` and `--spot-script` to override the default paths, and `--gpus` to select the number of visible CUDA devices to use. See the presets in [`configs/paper.json`](configs/paper.json). The output directory contains the resolved configuration, checkpoint, scores and metrics.

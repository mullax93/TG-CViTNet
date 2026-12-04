# Run locally with Python

Author: Mustafa Mulla  
Last Update: 4 December 2026

Download/clone the entire repository, not only this folder. `local/run.py` uses the shared `../src/` implementation. No notebook, browser, Colab runtime, mounted Google Drive or dataset API token is needed. Data can still download automatically from the official public Figshare record. Everything is stored on the disk path supplied by `--workspace`.

## Install

Use **Python 3.12**. Run the commands below from the repository root. Dependencies stay in a virtual environment; the runner does not install or change system packages automatically.

### Linux or Windows with WSL2 and an NVIDIA GPU

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r local/requirements-gpu.txt
python local/run.py --workspace "$HOME/tgcvitnet_runs" --mode check
python local/run.py --workspace "$HOME/tgcvitnet_runs" --experiments original
```

For WSL2, a local Windows disk is accessible as a path such as `/mnt/e/TG_CViTNet_Runs`. A Linux filesystem path may provide faster small-file I/O. Use your own local folder in place of the example.

The original protocol requires a compatible GPU for full training/profiling. TensorFlow 2.20 does not support NVIDIA GPU training on native Windows; use Linux/WSL2. macOS/native Windows can run data preparation, reports and development smoke on CPU if the pinned packages are available. We do not substitute an older TensorFlow or a different accelerator backend. Consult the [official TensorFlow installation guide](https://www.tensorflow.org/install/pip) for driver/platform setup.

### Native Windows: CPU setup and data/reporting

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r local/requirements.txt
.\.venv\Scripts\python.exe local/run.py --workspace "E:\TG_CViTNet_Runs" --mode check
.\.venv\Scripts\python.exe local/run.py --workspace "E:\TG_CViTNet_Runs" --mode data
```

For macOS/CPU, create/activate a Python 3.12 environment and install `local/requirements.txt`. Full training remains GPU-gated to preserve the existing runners' policy. GPU availability is checked before downloading the cohort in full-training mode.

For **data preparation only**, TensorFlow is unnecessary: install `local/requirements-data.txt` and use `--mode data`. The runner validates the pinned NumPy/OpenCV/h5py versions. OpenCV 4.11.0.86 is necessary for exact original interpolation bytes.

## Choose a workflow

All commands use the same `--workspace` path; data/checkpoints/results are reused only when identity checks pass.

```bash
# Preview stages only: no download, training or files written.
python local/run.py --workspace /path/to/local_runs --dry-run

# Download the official data, prepare and verify all five cache hashes.
python local/run.py --workspace /path/to/local_runs --mode data

# Original six-model ablations: 30 fits. Four-model core: 20 fits.
python local/run.py --workspace /path/to/local_runs --experiments original
python local/run.py --workspace /path/to/local_runs --experiments original --core-only

# Pick experiments; all full runners use the original validation selection.
python local/run.py --workspace /path/to/local_runs --experiments lambda decoder
python local/run.py --workspace /path/to/local_runs --experiments baselines
python local/run.py --workspace /path/to/local_runs --experiments resnet
python local/run.py --workspace /path/to/local_runs --experiments resources

# All training experiments: 95 fits, plus resource profiling.
python local/run.py --workspace /path/to/local_runs --experiments all

# Development checks: first fold, one epoch, development images only.
python local/run.py --workspace /path/to/local_runs --mode smoke --experiments original --core-only

# Recreate reports from existing predictions; no fitting.
python local/run.py --workspace /path/to/local_runs --mode reports --experiments original
```

`--no-localization` skips additional original-model spatial inference. It also allows classification-only report generation without MRI cache preparation. `--mode reports --experiments resources` exports already measured resource JSONs rather than measuring again. The resource table must contain one hardware/precision environment.

To use existing original Figshare ZIP/MAT downloads instead of the network, add `--raw-dir /path/to/original_data`. The cache still passes the original identity checks; reordered, edited or incomplete raw data are not accepted.

For own-model predictions:

```bash
python local/run.py --workspace /path/to/local_runs --mode reports \
  --experiments original --candidate /path/to/my_model --candidate-name my_model \
  --no-localization
```

The [candidate result format](../docs/RESULT_REPRODUCTION.md) requires actual probabilities for the same test patients/folds. It does not accept five manually typed accuracies. Optional `--imagewise /path/to/fold_metrics.csv` adds Figure2/Table2 when that separate experiment's actual fold outputs exist. This local workflow performs patient-disjoint training, not image-wise training.

## Where files go

```text
your_workspace/
  raw_figshare/                  # Verified official public downloads
  data_cache/                    # Images, masks, labels, patients, metadata
  source/<source_identity>/      # Immutable snapshot of shared src code
  logs/data/execution.log
  results/
    original_models/             # Fold best weights/predictions/history
    lambda_sensitivity/
    decoder_control/
    contemporary_baselines/
    resnet_guidance/
    resource_profile/
    local_runs/<launch>/         # Stage status and output index
```

Each completed experiment automatically writes figures and CSV/LaTeX/Markdown tables under its own `figures/` directory. `LATEST_FIGURES.json` identifies the latest output. See `tables/ALL_TABLES.md` and the table/figure manifests for generated and unavailable estimates. No data or weights are written into the repository by default commands; keep the workspace separate from the checkout to avoid accidental sharing.

The wrapper snapshots the shared implementation instead of editing `src/`. It preserves the original frozen split JSON bytes and normalizes Python line endings. Training model definitions, augmentation, optimizer, scheduler and selection are unchanged. For model development, edit repository `src/`, then use a fresh workspace/results folder; a new source identity is created. Changed protocols are rejected in existing output folders. Completed compatible folds resume; incomplete interrupted fits restart, not mid-epoch.

## Validation and practical limits

The launcher is checked for all mode/experiment combinations, paths with spaces, source snapshot identity, fail-fast execution, and the actual local data preparation/verification subprocess route. Existing source/data/report modules are reused; full GPU training is not rerun to add the local entry point. Hardware and package changes can alter training scores or latency, so matching the paper's exact decimals is not guaranteed. The raw cache preparation itself is hash-verified on Windows and Linux.

Figure1 is excluded; Table7 is a cited literature table. Spatial output is undefined for classifiers without a spatial head and is never replaced with zero. All same-cohort comparisons remain exploratory. Data terms and project/third-party notices are unchanged; see the repository README and NOTICE.

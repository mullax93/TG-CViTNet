# TG-CViTNet — patient-disjoint MRI classification

**Author:** Mustafa Mulla  
**Public release:** 4 December 2026  
**Last Update:** 5 December 2026

Source code for *TG-CViTNet: A Tumor-Guided CNN-Vision Transformer Fusion Network for Patient-Disjoint Brain Tumor MRI Classification*, Medical Engineering & Physics (2026).

- **DOI:** [10.1088/1873-4030/aec885](https://doi.org/10.1088/1873-4030/aec885)
- **Article:** [IOPscience](https://iopscience.iop.org/article/10.1088/1873-4030/aec885)

## Start with the main notebook

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mullax93/TG-CViTNet/blob/main/notebooks/TG_CViTNet_All_in_One.ipynb)

Open **[TG_CViTNet_All_in_One.ipynb](notebooks/TG_CViTNet_All_in_One.ipynb)**, select a GPU runtime, choose the experiments in the first settings cell, and select **Runtime → Run all**. Connect your own Google Drive when prompted. The notebook automatically downloads and verifies the official Figshare data, prepares the cache, runs the selected experiments, and generates figures plus CSV/LaTeX tables from your own results.

The `notebooks/` folder contains only two files:

| Notebook | When to use it |
|---|---|
| [TG_CViTNet_All_in_One.ipynb](notebooks/TG_CViTNet_All_in_One.ipynb) | Main workflow: data → training → figures and tables. Experiment selections are checkboxes; shared setup cells are collapsed. |
| [Publication_Figures.ipynb](notebooks/Publication_Figures.ipynb) | Optional: regenerate figures and tables from a completed run, without training again. |

No separate experiment notebooks need to be run first. The main notebook already generates the reports; `Publication_Figures` is useful for later replotting. Shared implementations remain readable under `src/`. Earlier separate notebooks remain in Git history.

## Run on your own computer

Use **[local/run.py](local/run.py)** instead of Colab. It can automatically download the same Figshare data and stores downloads, cache, checkpoints, figures and tables under a local disk folder selected with `--workspace`. No Google Drive mounting or notebook is required.

```bash
python local/run.py --workspace /path/to/local_runs --experiments original
```

See **[local installation and usage](local/README.md)** for Python 3.12 setup, Windows paths, CPU data/reporting, Linux/WSL2 GPU training and own-model comparison. Full GPU training with TensorFlow2.20 on Windows uses WSL2, not native Windows CUDA. The local launcher uses the same shared `src/` training/report code as Colab.

## Choose experiments

The default runs the six original architectures, including two historical cross-attention ablations (**30 fits**). Disable `INCLUDE_HISTORICAL_ABLATIONS` for the four-model core (**20 fits**).

| Optional selection | Additional fits |
|---|---:|
| Lambda sensitivity: 0, 0.10, 0.30, 0.50 | 20 |
| Matched residual-guidance / auxiliary-decoder control | 10 |
| ResNet50, EfficientNet-B0, ConvNeXt-Tiny, ViT-B/16, Swin-Tiny, MobileViT-XXS | 30 |
| ResNet-guidance adaptation | 5 |

Selecting every training experiment schedules **95 fits**. Resource profiling is a separate optional measurement. The notebook also provides **Reports only**, **Development smoke**, and **Verify data only** modes. Smoke checks are development checks, not manuscript results. See the [main workflow guide](docs/MASTER_NOTEBOOK_GUIDE.md).

## Data and training protocol

Data come from the [original public Figshare record](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427/8), DOI [10.6084/m9.figshare.1512427.v8](https://doi.org/10.6084/m9.figshare.1512427.v8). The source download is approximately 0.88 GB. No Figshare API key, Kaggle account or GitHub token is required. Dataset access/license terms remain with the provider; Drive sign-in is for the user's own storage.

Verified downloads and the prepared cache persist in Drive. The data step restores the exact original ordering and checks all five cache hashes, **3,064 slices, 233 patients**, class labels, zero train/validation/test patient overlap, and one held-out test assignment per slice. MRI and mask arrays are uint8, shape `(3064,224,224)`; masks are binary. Cache labels 1/2/3 mean meningioma/glioma/pituitary and are converted to 0/1/2 for classification. Do not combine the frozen indices with reordered or differently prepared data. NumPy 2.0.2, h5py 3.14.0 and OpenCV 4.11.0.86 are pinned; later OpenCV versions change border-pixel rounding. [Data validation record](docs/DATA_PREPARATION_VALIDATION.json).

Training uses five frozen patient-disjoint folds, seeds 42–46 (one seed per fold), random initialization, batch 8, Adam 1e-4, at most 50 epochs, best validation classification-accuracy checkpoint, early stopping patience 10, and ReduceLROnPlateau on validation loss (factor 0.5, patience 5, minimum 1e-7). Patient predictions average slice probability vectors before argmax. Classification inference requires only the MRI. Lambda is locked from validation patient macro F1 before test evaluation; the decoder control matches initial tensors within each fold.

Compatible completed folds are reused. Interrupted incomplete fits restart; mid-epoch recovery is not promised. Changed code/protocol identities require a new project/results folder. The main notebook downloads an immutable, checksum-verified source revision and preserves the same frozen split bytes as the earlier Colab notebooks.

## Outputs and your own model

The final cells show compact figure and patient-table previews. Separate PDFs/PNGs, full-precision CSVs, LaTeX snippets, `ALL_TABLES.md` and coverage manifests are saved in the run's output folder. Values come from the user's own predictions; missing experiments are never filled with the paper's values. Localization includes additional best-checkpoint inference and spatial calculations, without fitting the model again.

Set `CUSTOM_RESULT_DIR` and `CUSTOM_MODEL_NAME` to compare a completed own-model run. Data/split hashes, slice indices, patients, labels and held-out folds are checked before comparison. This imports predictions; it does not train arbitrary custom architectures automatically. See [result/table coverage and custom-model format](docs/RESULT_REPRODUCTION.md) and [figure definitions](docs/FIGURE_REPRODUCTION.md).

Figure1 is an architecture schematic and is excluded. Figure2/Table2 require separately trained image-wise fold outputs; the main workflow performs patient-disjoint training. Table7 is a cited literature comparison, not a training result. Resource timing requires the profiling option on the same GPU. Original archived checkpoints/predictions are not bundled; new training supplies its own checkpoints and predictions.

## Recorded execution environment

Training and GPU inference were performed in **Google Colab**, using Google Drive for persistent data/results and `/content` for runtime-local data. Recorded revision training and parameter/GFLOPs/latency comparisons used **NVIDIA A100-SXM4-40GB**; frozen-checkpoint localization follow-up also used **NVIDIA L4**, reported separately. Local Windows checks were preparation/postprocessing, not full GPU experiments.

The recorded A100 environment used **Python 3.12.3, TensorFlow 2.20.0, Keras 3.13.2**, float32 and requested deterministic operations. The reproduction environment pins Python 3.12, NumPy 2.0.2, scikit-learn 1.6.1, SciPy 1.16.3 and the dependencies in `requirements.txt`. Resource comparisons use the same GPU/runtime, 20 warm-up calls and 100 timed repetitions. A100 and L4 timings must not be combined into one hardware ranking.

Fixed seeds and partitions do not guarantee identical historical decimal scores across software/hardware. Architecture development and follow-up analyses reused this cohort; their estimates remain exploratory and do not establish statistical superiority or external clinical generalization. Full GPU training was not repeated to package the compact notebook. [Workflow validation record](docs/MASTER_NOTEBOOK_VALIDATION.json).

No MRI arrays, masks, patient-level prediction records, weights, private Drive links, manuscript files or conversation exports are committed. See [NOTICE.md](NOTICE.md) for project/third-party licensing information.

Colab setup automatically creates an isolated Python 3.12 environment when the notebook kernel uses a different Python version. The kernel itself is not replaced; training dependencies and experiment subprocesses use the verified Python 3.12 environment. Reopen the current notebook from GitHub if an older copy stops at a kernel-version assertion.

Colab setup uses the non-interactive `Agg` backend in training/report subprocesses, avoiding inheritance of the notebook kernel's inline backend. On an NVIDIA runtime, it installs TensorFlow 2.20.0 CUDA dependencies into the isolated Python 3.12 environment. Full training stops before data download when no NVIDIA runtime is connected; TensorFlow import errors are printed in full.

Exact data preparation also checks the loaded package versions and cubic-resize backend before downloading. It restores the verified OpenCV IPP settings and saves detailed diagnostics on a cache mismatch. See [preprocessing diagnosis and recovery](docs/PREPROCESSING_TROUBLESHOOTING.md).

Preprocessing explicitly pins the IPP CPU path to **AVX2 before importing OpenCV**. A fresh Full experiments run on a T4 host reproduced a five-pixel AVX-512 rounding difference with the same package versions; AVX2 restored every original cache hash. The active IPP path is now verified in addition to the procedural resize probe.

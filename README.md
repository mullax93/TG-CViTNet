# TG-CViTNet — patient-disjoint Colab experiments


**Author:** Mustafa Mulla  
**Prepared:** 18 November 2026  
**Public release:** 4 December 2026  
**Last Update:** 4 December 2026  
**Repository status:** public code release following manuscript acceptance.


Source code for *TG-CViTNet: A Tumor-Guided CNN-Vision Transformer Fusion Network for Patient-Disjoint Brain Tumor MRI Classification*.


## Publication

Mustafa Mulla. *TG-CViTNet: A Tumor-Guided CNN-Vision Transformer Fusion Network for Patient-Disjoint Brain Tumor MRI Classification*. Medical Engineering & Physics (2026).

- **DOI:** [10.1088/1873-4030/aec885](https://doi.org/10.1088/1873-4030/aec885)
- **Publisher page:** [Read the article on IOPscience](https://iopscience.iop.org/article/10.1088/1873-4030/aec885)

## Start here — one Colab notebook

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mullax93/TG-CViTNet/blob/main/TG_CViTNet_All_in_One.ipynb)

Open **[TG_CViTNet_All_in_One.ipynb](TG_CViTNet_All_in_One.ipynb)**, choose the experiments in the first settings cell, select a Python 3.12 GPU runtime, and use **Runtime → Run all**. The notebook loads the reviewed implementation, downloads/prepares/verifies the official Figshare data if needed, trains the selected models, and produces figures plus CSV/LaTeX tables from your own results. Connect your own Google Drive when prompted so data, checkpoints and reports persist.

The default is the original six-model ablation experiment (30 fits). Disable historical ablations for the four-model core (20 fits). Lambda sensitivity, decoder control, contemporary baselines, ResNet guidance and resource profiling are optional checkboxes. Every training experiment together requires 95 fits; do not select all unless you intend to run them. **Reports only**, **Development smoke**, and **Verify data only** modes are also available.

The main notebook has 14 cells, with shared setup/orchestration code collapsed for readability. It downloads an immutable, checksum-verified source revision; it does not follow unreviewed changes to the repository's default branch. [Workflow and output guide](docs/MASTER_NOTEBOOK_GUIDE.md). Separate notebooks below remain optional for focused experiments.

## Where the experiments were run


The model-training and GPU-inference experiments were run in **Google Colab**. Data and checkpoints were kept on Google Drive; the prepared data cache was copied to the Colab runtime's `/content` storage for execution, and results were saved back to Drive.


| Work | Recorded execution environment |
|---|---|
| Matched decoder-control and ResNet-guidance revision training | NVIDIA **A100-SXM4-40GB** in Google Colab |
| Reported parameter/GFLOPs/latency benchmark comparisons | NVIDIA **A100-SXM4-40GB**, float32, 20 warm-up calls and 100 timed repetitions |
| Frozen-checkpoint localization/inference follow-up | NVIDIA **L4** in Google Colab; reported separately from the original archived predictions |
| Repository preparation, CPU checks and reporting/postprocessing | A local **Windows workstation**; these checks are not full GPU-training results |


The recorded A100 runs used **Python 3.12.3, TensorFlow 2.20.0 and Keras 3.13.2** with float32 computation and deterministic TensorFlow operations requested. The reproduction notebooks target Python 3.12 and pin NumPy 2.0.2, scikit-learn 1.6.1 and SciPy 1.16.3 in addition to TensorFlow/Keras. These pins describe the supplied reproduction environment; separate historical postprocessing records can use different analysis-library versions.


Colab GPU availability varies. Keep every model in a resource-comparison run on the same GPU/runtime; A100 timings and L4 timings should not be combined into one hardware ranking. A fixed seed and frozen patient splits do not guarantee bitwise-identical outputs across GPU types or software versions.


## Optional separate notebooks


Download a notebook, open it in Google Colab, select a Python 3.12 GPU runtime, and run its numbered setup/source/validation cells. Each notebook is self-contained: readable source cells recreate the same support modules as `src/`, so no GitHub token is required inside Colab. Review the Drive paths in Cell4. Missing data are downloaded/prepared automatically in Cell5. Set `RUN_FULL_EXPERIMENT=True` only when ready to run the named experiment. The optional development smoke check uses one epoch on six development images; it is not a manuscript result.


- [00 — Verify Data and Patient Splits](notebooks/00_Verify_Data_and_Patient_Splits.ipynb): Verify the prepared MRI cache, class mapping and all patient-disjoint partitions. No training.
- [01 — Original Models Patient Disjoint](notebooks/01_Original_Models_Patient_Disjoint.ipynb): Train the four core models and, by default, both historical cross-attention ablations (six models / 30 fits). Disable INCLUDE_HISTORICAL_ABLATIONS for the four-model / 20-fit core. Figures and CSV/LaTeX tables are generated automatically.
- [02 — Lambda Sensitivity](notebooks/02_Lambda_Sensitivity.ipynb): Evaluate λ=0, 0.10, 0.30 and 0.50 (20 fits). Lock the choice using mean validation patient macro F1 before the test evaluations. At λ=0 the decoder and modulation remain.
- [03 — Matched Decoder Control](notebooks/03_Matched_Decoder_Control.ipynb): Compare residual guidance with the same decoder without modulation (10 fits). Shared initial tensors are matched within each fold; λ=0.30 is fixed.
- [04 — Contemporary Baselines](notebooks/04_Contemporary_Baselines.ipynb): Train ResNet50, EfficientNet-B0, ConvNeXt-Tiny, ViT-B/16, Swin-Tiny and MobileViT-XXS on the same frozen partitions (30 fits).
- [05 — Calibration and Paired Statistics](notebooks/05_Calibration_and_Paired_Statistics.ipynb): Recompute patient-level Brier/ECE, reliability plots, paired accuracy bootstrap intervals and exact McNemar tests from completed out-of-fold predictions. No training.
- [06 — Localization Diagnostics](notebooks/06_Localization_Diagnostics.ipynb): Evaluate original attention maps at thresholds 0.30–0.70 with class-wise and patient-weighted overlap, precision, sensitivity and penalized pixel boundary distances. Original checkpoints and OOF reference CSV are supplied privately by the user.
- [07 — Resource Profiling](notebooks/07_Resource_Profiling.ipynb): Measure total parameters, registered inference GFLOPs and synchronized latency. Use the same GPU, float32, 20 warm-up calls and 100 repetitions for every model.
- [08 — ResNet Guidance Adaptation](notebooks/08_ResNet_Guidance_Adaptation.ipynb): Run the exploratory ResNet50 encoder adaptation with the original ViT, residual guidance, λ=0.30 and a decoder adapted to its native 7×7 bottleneck. This does not isolate guidance from other component changes.


- [09 — Replot Your Training Results](notebooks/09_Publication_Figures.ipynb): Optional regeneration of plots from completed runs. Training notebooks 01–04 and 08 already create a compact overview and PDF/PNG figures automatically. Every score comes from your own run; no preset manuscript values. See [automatic figures and required inputs](docs/FIGURE_REPRODUCTION.md).

Open a notebook in Colab using its public GitHub URL, or download it and use Colab **Upload notebook**. No repository access token is required.


## Automatic tables and your own model

Training notebooks generate compact previews, full-precision CSVs, LaTeX snippets and a combined report from the user's own completed folds. Notebooks05–07 also export their calibration, localization and resource tables. Set CUSTOM_RESULT_DIR in Notebook01, Notebook04 or Notebook09 to compare your model after data/split and held-out prediction checks. See [the complete result/table guide and candidate format](docs/RESULT_REPRODUCTION.md).

No paper result values are used as fallback inputs. Table2 needs a separate image-wise experiment; Table7 is a cited literature comparison, not a training output. Full training is not guaranteed to reproduce historical decimals across hardware/software.

## Data input and frozen splits


The data notebooks automatically download the original [public Figshare files](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427/8) if the verified cache is absent. Downloads resume and are checksum-checked; the original numeric MAT order, MRI/mask processing and all five cache SHA256 values are validated before training. No Figshare API key or Kaggle account is required. The resulting cache is: `images.npy`, `masks.npy`, `labels.npy`, `patient_ids.npy`, and `metadata.csv`. It validates the exact cached file hashes before using the frozen numeric indices in `src/original_protocol_splits.json`. Images and masks are uint8 arrays of shape `(3064,224,224)`; masks are binary, labels are 1/2/3 (meningioma/glioma/pituitary), and patient identifiers define the grouping unit. Classification uses labels converted to 0/1/2. Use the same slice ordering; a newly prepared or reordered cache must not be combined with these indices. Raw-MAT-to-cache conversion is supplied in `src/prepare_figshare_cache.py`; keep NumPy 2.0.2, h5py 3.14.0 and OpenCV 4.11.0.86. Later OpenCV interpolation versions can change border-pixel rounding and fail the exact cache check.


MRI data originate from the public Cheng/Figshare brain-tumor dataset (DOI `10.6084/m9.figshare.1512427`). Dataset access and license terms remain with its provider. No MRI data, masks, patient identifiers, prediction CSVs, trained weights, private Drive links, manuscript files or conversation exports are committed here. Notebook06 needs privately supplied original weights/OOF CSV in addition to the cache.


## Training and evaluation policy


Five frozen patient-disjoint folds; seeds 42–46 (one seed per fold). MRI-only classification at inference. Training uses random initialization, batch 8, Adam 1e-4, at most 50 epochs, best validation classification-accuracy checkpoint, early stopping patience 10, and ReduceLROnPlateau on validation loss (factor 0.5, patience 5, minimum 1e-7). New fits are separate from archived manuscript estimates; matching a seed does not guarantee bitwise equality across software/hardware.


All test folds are patient-disjoint within the recorded five-fold protocol. Patient predictions average slice probability vectors before argmax. Follow-up training and diagnostics remain exploratory on the existing cohort. The lambda study locks its weight from validation patient macro F1 before test evaluation. The decoder control uses identical initial tensors within each fold. Code/data/protocol hashes guard reuse of completed folds; incomplete fits restart from scratch. New output folders are required if code or settings change. Same-seed runs on different hardware/software are not guaranteed to reproduce archived decimal values exactly.

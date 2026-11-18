# TG-CViTNet — patient-disjoint Colab experiments

**Author:** Mustafa Mulla  
**Prepared:** 18 November 2026  
**Repository status:** private research preparation; publication will be a separate decision.

Source code for *TG-CViTNet: A Tumor-Guided CNN-Vision Transformer Fusion Network for Patient-Disjoint Brain Tumor MRI Classification*.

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

## Notebook guide

Download a notebook, open it in Google Colab, select a Python 3.12 GPU runtime, and run its numbered setup/source/validation cells. Each notebook is self-contained: readable source cells recreate the same support modules as `src/`, so no GitHub token is required inside Colab. Review the Drive paths in Cell4. Set `RUN_FULL_EXPERIMENT=True` only when ready to run the named experiment. The optional development smoke check uses one epoch on six development images; it is not a manuscript result.

- [00 — Verify Data and Patient Splits](notebooks/00_Verify_Data_and_Patient_Splits.ipynb): Verify the prepared MRI cache, class mapping and all patient-disjoint partitions. No training.
- [01 — Original Models Patient Disjoint](notebooks/01_Original_Models_Patient_Disjoint.ipynb): Train the original VGG16, standalone small ViT, direct CNN–ViT fusion and TG-CViTNet. The small original ViT is distinct from contemporary ViT-B/16.
- [02 — Lambda Sensitivity](notebooks/02_Lambda_Sensitivity.ipynb): Evaluate λ=0, 0.10, 0.30 and 0.50 (20 fits). Lock the choice using mean validation patient macro F1 before the test evaluations. At λ=0 the decoder and modulation remain.
- [03 — Matched Decoder Control](notebooks/03_Matched_Decoder_Control.ipynb): Compare residual guidance with the same decoder without modulation (10 fits). Shared initial tensors are matched within each fold; λ=0.30 is fixed.
- [04 — Contemporary Baselines](notebooks/04_Contemporary_Baselines.ipynb): Train ResNet50, EfficientNet-B0, ConvNeXt-Tiny, ViT-B/16, Swin-Tiny and MobileViT-XXS on the same frozen partitions (30 fits).
- [05 — Calibration and Paired Statistics](notebooks/05_Calibration_and_Paired_Statistics.ipynb): Recompute patient-level Brier/ECE, reliability plots, paired accuracy bootstrap intervals and exact McNemar tests from completed out-of-fold predictions. No training.
- [06 — Localization Diagnostics](notebooks/06_Localization_Diagnostics.ipynb): Evaluate original attention maps at thresholds 0.30–0.70 with class-wise and patient-weighted overlap, precision, sensitivity and penalized pixel boundary distances. Original checkpoints and OOF reference CSV are supplied privately by the user.
- [07 — Resource Profiling](notebooks/07_Resource_Profiling.ipynb): Measure total parameters, registered inference GFLOPs and synchronized latency. Use the same GPU, float32, 20 warm-up calls and 100 repetitions for every model.
- [08 — ResNet Guidance Adaptation](notebooks/08_ResNet_Guidance_Adaptation.ipynb): Run the exploratory ResNet50 encoder adaptation with the original ViT, residual guidance, λ=0.30 and a decoder adapted to its native 7×7 bottleneck. This does not isolate guidance from other component changes.

Private-repository notebooks can also be opened through Colab after signing in to the GitHub account with access. If that authorization is unavailable, download the notebook and use Colab **Upload notebook**.

## Data input and frozen splits

This private preparation version expects the original preprocessed cache: `images.npy`, `masks.npy`, `labels.npy`, `patient_ids.npy`, and `metadata.csv`. It validates the exact cached file hashes before using the frozen numeric indices in `src/original_protocol_splits.json`. Images and masks are uint8 arrays of shape `(3064,224,224)`; masks are binary, labels are 1/2/3 (meningioma/glioma/pituitary), and patient identifiers define the grouping unit. Classification uses labels converted to 0/1/2. Use the same slice ordering; a newly prepared or reordered cache must not be combined with these indices. Raw-MAT-to-cache conversion is not supplied by this preparation version.

MRI data originate from the public Cheng/Figshare brain-tumor dataset (DOI `10.6084/m9.figshare.1512427`). Dataset access and license terms remain with its provider. No MRI data, masks, patient identifiers, prediction CSVs, trained weights, private Drive links, manuscript files or conversation exports are committed here. Notebook06 needs privately supplied original weights/OOF CSV in addition to the cache.

## Training and evaluation policy

Five frozen patient-disjoint folds; seeds 42–46 (one seed per fold). MRI-only classification at inference. Training uses random initialization, batch 8, Adam 1e-4, at most 50 epochs, best validation classification-accuracy checkpoint, early stopping patience 10, and ReduceLROnPlateau on validation loss (factor 0.5, patience 5, minimum 1e-7). New fits are separate from archived manuscript estimates; matching a seed does not guarantee bitwise equality across software/hardware.

All test folds are patient-disjoint within the recorded five-fold protocol. Patient predictions average slice probability vectors before argmax. Follow-up training and diagnostics remain exploratory on the existing cohort. The lambda study locks its weight from validation patient macro F1 before test evaluation. The decoder control uses identical initial tensors within each fold. Code/data/protocol hashes guard reuse of completed folds; incomplete fits restart from scratch. New output folders are required if code or settings change. Same-seed runs on different hardware/software are not guaranteed to reproduce archived decimal values exactly.

## Source layout and provenance

`src/` contains readable source modules, numeric split indices and the vendored Swin license. `docs/SOURCE_PROVENANCE.json` records original source hashes and packaging changes. Training logic is drawn from the recorded experiment packages; the packaging adds a named registry for the original small ViT and direct fusion, makes archived-reference comparisons optional, and supplies an OOF plotting wrapper. Local validation checks are recorded separately. No new full GPU experiment was run while preparing this repository.

## Saved outputs

Histories, best validation checkpoints, per-slice probabilities, patient averages, environment details and summaries are saved to the configured Drive directory. Accuracy, macro precision/sensitivity/specificity/F1/AUC, Brier/ECE, paired tests, localization and resource measurements are implemented in the corresponding notebooks. Boundary distances use the resized pixel grid, not millimetres; empty maps receive the documented diagonal penalty. Registered GFLOPs can omit unregistered/fused operations and are distinct from synchronized measured latency. Third-party license notices are retained in `NOTICE.md` and `src/vendor/LICENSE`.

## Compact split storage

The notebooks store consecutive frozen indices as inclusive ranges, so the long per-image index listings no longer fill their cells. Each notebook expands those ranges and verifies that the restored runtime JSON is byte-for-byte identical to the original (SHA256 checked). The canonical JSON under `src/` uses compact whitespace. Every train/validation/test index and its order is unchanged; splits are never regenerated from a seed during this operation. Training modules and hyperparameters are unchanged.


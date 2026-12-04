# Reproducing Figures 2–9

Author: Mustafa Mulla  
Date: 4 December 2026  
Article: [10.1088/1873-4030/aec885](https://doi.org/10.1088/1873-4030/aec885)

Use `notebooks/09_Publication_Figures.ipynb`. Figure 1 is a schematic and is intentionally excluded. Nothing in this notebook trains a model or selects hyperparameters. Outputs are vector PDF, 300 dpi PNG, and a JSON manifest identifying inputs, hashes, calculations and missing figures. Typography may differ from the published artwork; this is a numerical/analytical reproduction, not a byte-identical copy of the publisher's figures.

## What is actually reproduced

| Figure | Source and calculation | Required inputs |
|---|---|---|
| 2 | Slice accuracy under image-wise and patient-disjoint protocols, with fold sample SD | Explicit aggregate summary JSON |
| 3 | Patient accuracy for the six initial screening architectures | Explicit aggregate summary JSON |
| 4 | Fold-mean slice class sensitivities for VGG16 and TG-CViTNet | Explicit aggregate summary JSON |
| 5 | Pooled slice confusion matrix, row-normalized; counts also shown | TG-CViTNet slice OOF predictions |
| 6 | Pooled slice one-vs-rest ROC and interpolated macro ROC | TG-CViTNet slice OOF probabilities |
| 7 | Correct-slice Dice quantiles 0.90/0.50 and incorrect-slice quantile 0.10; closest example to each target | TG-CViTNet slice OOF predictions with Dice, exact MRI cache, held-out attention maps or original checkpoints |
| 8 | Mean slice Dice per patient, grouped by correctness of averaged patient probabilities; paired patient resampling | TG-CViTNet slice OOF probabilities and Dice |
| 9 | Top-label and one-vs-rest reliability; ten equal-width bins; empty bins omitted | TG-CViTNet, VGG16 and direct-fusion OOF slice probabilities |

`src/published_figure_summaries.json` contains rounded aggregate values from accepted Tables 2–4. It makes Figures 2–4 plottable without private artifacts. These values are explicitly transcribed manuscript summaries: plotting them is **not** an independent reproduction of their training runs. In particular, it does not recover the original image-wise fold outputs. For new experiments, supply a separate summary JSON using the same schema and describe its provenance. Omitting `--summary` skips these three figures. Published summaries are never silently recomputed from, or substituted for, new results.

Figure 3 uses **patient accuracy**, not the slice accuracy in the earlier chat's first plotting draft. Figure 4 uses slice sensitivities. Figure 6 is pooled across slices, so its macro ROC area differs from a mean of five fold AUCs.

## Original prediction CSV inputs

Supply a local/Drive directory containing:

- `TG_CViTNet_All_OOF_Slice_Predictions.csv`
- `VGG16_Baseline_All_OOF_Slice_Predictions.csv`
- `CNN_ViT_Concat_All_OOF_Slice_Predictions.csv`

Required columns: `Fold`, `Dataset_Index`, `Patient_ID`, `True_Label`, `Predicted_Label`, `Probability_Meningioma`, `Probability_Glioma`, `Probability_Pituitary`. TG-CViTNet also needs `Attention_Dice` for Figures 7–8. Labels are zero-based in these files: meningioma=0, glioma=1, pituitary=2. `Dataset_Index` must cover 0–3063 exactly once. Each of the 233 patients must appear in only one test fold and have one true class. Probability rows must be finite, sum to one and agree with the stored predicted class.

Figure 8 independently averages slice probabilities before deciding patient correctness. It does not use majority voting or slice correctness. Bootstrap: 10,000 resamples of the 233 patient records, seed 2029, percentile interval. This reproduces the original patient-localization bootstrap, which differs from the seed-2028 slice-cluster analysis pasted earlier in the development chat.

These prediction files and patient records are not bundled in the public repository. Obtain the original research artifacts from the author, or generate your own predictions. Do not upload MRI arrays, patient records or checkpoints to GitHub when using this notebook.

## Figure 7: two supported input routes

1. Provide the exact prepared cache and a directory with `foldN/attention.npz`. Each NPZ contains `dataset_index` and `attention` (float32, N×224×224); optionally `probabilities`. Notebook06 writes this format. Selection uses the archived slice Dice; displayed Dice and IoU are calculated again from the supplied maps. Input hashes and any Dice discrepancy are recorded. Maps must come from the corresponding held-out fold; a map from another fold must never be substituted.
2. Provide the exact prepared cache and the original `TumorGuided_Concat_Fold_N.weights.h5` files. The notebook optionally installs TensorFlow 2.20.0 / Keras 3.13.2 and infers only the three selected examples using the original architecture. This does not train a model. Only checkpoints for the selected folds are loaded. The original published selections require folds 3 and 1.

Cache inputs: `images.npy`, `masks.npy`, `labels.npy`, `patient_ids.npy`, `metadata.csv`. The supplied hash manifest verifies the exact cache ordering before accessing numeric dataset indices. A reordered or newly preprocessed cache is rejected. Displayed class predictions refer to the supplied OOF record; a newly inferred prediction, when available, is separately recorded in the manifest. The model's spatial maps may vary slightly across software/hardware. No claim of bitwise reproduction is made.

## New Notebook01 training outputs

Instead of `--archive`, use `--results` pointing to the `original_models` output directory. The script reads all five `model/foldN/result.json` files for each of `tgcvit_original`, `vgg16_original` and `direct_fusion`. It rejects partial and development-smoke results. This route calculates Figures 5, 6 and 9 from **new** fits. These files do not save attention Dice, so Figures 7–8 require separate compatible OOF exports including localization. Do not combine a new classification run with archived Dice from different weights.

## Command-line example

```bash
python src/publication_figures.py \
  --summary src/published_figure_summaries.json \
  --archive /path/to/original_oof \
  --data /path/to/original_cache \
  --attention /path/to/held_out_maps \
  --output /path/to/new_figure_folder \
  --require-all
```

Replace `--attention` with `--checkpoints /path/to/original_weights` for selected-example inference. Use a fresh output directory for each run. Without `--require-all`, missing inputs are explicitly listed in `figure_manifest.json` and the available figures are produced. With `--require-all`, the run fails if any of Figures 2–9 is missing. Figure 1 is never requested or generated.

## Validation on 4 December 2026

The author-side validation produced all eight figures using the original archived OOF CSVs, exact cache and stored held-out maps. Checks included 3,064 unique slices, 233 patients, five test folds, no patient overlap, and numerical checks against the accepted manuscript:

- Figure 5 confusion matrix: `[[561,73,74],[56,1342,28],[24,20,886]]`.
- Figure 6 class AUC: 0.966842, 0.986205, 0.986468; interpolated macro ROC AUC 0.980062.
- Figure 8: 211 correct / 22 incorrect patients; mean Dice 0.591074 / 0.409464; difference 0.181610; bootstrap CI [0.042921, 0.316522].
- Figure 7's three selected examples reproduced the archived displayed overlap to the shown precision.

The PNG previews were visually checked. This validation used existing artifacts and did not rerun training or make those artifacts public.

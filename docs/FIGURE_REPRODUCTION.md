# Automatic figures from your training run

Author: Mustafa Mulla  
Date: 4 December 2026  
Article: [10.1088/1873-4030/aec885](https://doi.org/10.1088/1873-4030/aec885)

## Normal use: train, then inspect the figures

The **main all-in-one notebook** calls the shared plotting module automatically after full training completes. Choose `MODE="Full experiments"` and the desired experiment checkboxes, then run all cells. The same run cell first waits for successful training and then renders the plots. No accuracy, F1, Dice, sensitivity or other score needs to be typed into plotting code. No manuscript result values are supplied as plot inputs.

Each run saves a compact `overview.png`, separate 300 dpi PNGs, vector PDFs and `figure_manifest.json` under its own `figures/` directory. `LATEST_FIGURES.json` points to the newest plot folder. The final notebook cell displays the compact overview. The shared plot implementation cells are collapsed for readability. All original training/model/optimizer/scheduler code remains unchanged.

The plotter rejects incomplete folds, development-smoke results, inconsistent experiment identities, duplicate slice indices and patients appearing in multiple test folds. It computes classification metrics again from the actual probabilities. New output folders are used when plotting is repeated, so partial or stale plots are not silently presented as current results.

## Which figures are generated

| Main notebook selection | Automatic output |
|---|---|
| Original models | Patient-accuracy comparison (Figure 3), class sensitivity (Figure 4), pooled confusion matrix (Figure 5), ROC (Figure 6), localization examples (Figure 7), patient Dice/correctness (Figure 8), reliability (Figure 9), plus a compact classification comparison |
| Lambda sensitivity | Four-panel patient/slice accuracy and F1 comparison of all tested loss weights; the existing validation-only lambda selection is recorded and never changed from test plots |
| Decoder control | Four-panel classification comparison of residual guidance and auxiliary decoder, using their own five-fold predictions |
| Contemporary baselines | Four-panel classification comparison of the baselines actually trained in that run |
| ResNet guidance | Four-panel patient/slice accuracy and F1 summary of the completed adaptation |

Figure 1 is intentionally excluded. Figure 3 contains only architectures actually trained in the supplied run. the main notebook's original-model experiment can train all six original ablations; INCLUDE_HISTORICAL_ABLATIONS=False limits the experiment to the four-model core. No architecture is filled with old scores. Figure styles follow the article, while axes and bar counts accommodate the user's results. Exact publisher typography or identical image bytes are not guaranteed.

**Figure 2 cannot be calculated from patient-disjoint training alone.** If actual image-wise training results are available, supply `--imagewise path/to/imagewise_fold_metrics.csv` when calling the plotting module (or use the optional Publication_Figures.ipynb field). This CSV must contain `model,fold,accuracy`, with five actual fold rows for each of `vgg16_original` and `tgcvit_original`; accuracy is a fraction in [0,1]. These are machine-exported fold metrics, not a manually entered paper mean/SD. The plotter calculates both mean and sample SD. Without this input Figure 2 is explicitly marked unavailable; no published values are substituted.

## Localization after original-model training

The original comparison runner saves classification probabilities and best weights but not per-slice attention Dice. After training, the plotter loads each saved best TG-CViTNet checkpoint and runs held-out inference to calculate Dice. It checks the recorded checkpoint hash and compares the new probabilities and class calls to **that same run's** saved predictions before using the spatial results. Probability tolerance is 5e-4; class calls must agree exactly. If they disagree, the script stops rather than combining different runs.

This step performs no model fitting, optimizer updates, hyperparameter selection or test-based checkpoint selection. It uses only the checkpoint already selected by validation accuracy. Per-fold Dice is written to separate sidecars; training records and resume identities are not edited. A GPU is recommended for this additional inference; it is much shorter than training but is not instantaneous.

Figure 7 selects the nearest slice to correct-slice Dice quantiles 0.90 and 0.50 and incorrect-slice quantile 0.10. It reloads the relevant best checkpoints for three example maps; classes are labeled from the same run's OOF predictions and displayed Dice/IoU are recalculated from those maps. If no incorrect slices exist, this particular three-case layout is undefined and must be reported as unavailable. MRI/cache ordering is checked against the exact original cache hashes before accessing numeric indices. The cached data are never added to GitHub.

Figure 8 averages Dice within each patient and determines patient correctness from the mean slice probability vector, not majority vote or individual slice correctness. It resamples patient records 10,000 times with seed 2029. If one correctness group is empty, the contrast is undefined. Figure 9 uses equally weighted patients, ten equal-width probability bins, and omits empty bins. Figure 6 pools slices and uses an interpolated macro ROC; this differs from averaging five fold AUCs.

## Replot completed results without training again

**Publication_Figures.ipynb** is optional: it calls the same module on an existing completed output directory. Alternatively:

```bash
python src/post_training_figures.py --kind original --results /path/to/original_models --data /path/to/original_cache
```

Other `--kind` values are `baselines`, `lambda`, `decoder`, and `resnet`. Omit `--data` if only classification plots are needed; missing localization inputs are recorded. With already available Dice and matching held-out maps, `--attention /path/to/maps` supports the `foldN/attention.npz` format. Never attach maps/Dice from different weights to a new classification run.

The public repository contains code and data hashes, not MRI arrays, patient records, predictions, maps or weights. A separate raw-archive helper remains for Figures 5–9, but the normal workflow is integrated with training and requires no published-score JSON.

## Validation scope

Integration is checked with real archived probabilities converted to the current training-result schema as test fixtures, plus invalid-input checks. Those fixtures are explicitly test adapters, not new training results, and are not uploaded. The shared inference aggregation is also checked with a deterministic model fixture. Full GPU training is not rerun merely to add plotting. Training source files are checked against the preceding release to ensure that this change adds postprocessing only.

## Automatic tables

The same post-training step now also exports CSV, LaTeX and Markdown tables. See [result and own-model comparison guide](RESULT_REPRODUCTION.md). Original-model localization inference also computes IoU, mask area, all five attention thresholds and failure-inclusive boundary distances. This adds postprocessing time but no training.

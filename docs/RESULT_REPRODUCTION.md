# Training, tables and comparison with your own model

Author: Mustafa Mulla  
Updated: 4 December 2026

## What Run all produces

After the full five-fold experiment, the main all-in-one notebook automatically runs the shared figure and table exporter. No manuscript accuracy, F1, Dice or other result is entered into this exporter. It recalculates metrics from the user's saved held-out probabilities and localization outputs. The notebook displays one compact figure overview and a patient-classification table. The output folder contains:

- Vector PDFs and PNG figures.
- Numeric CSVs with full-precision values and explicitly named aggregation levels.
- Compact formatted CSV/Markdown tables, LaTeX snippets, and `tables/ALL_TABLES.md`.
- Input/checkpoint/code hashes and manifests explaining incomplete or inapplicable outputs.

`LATEST_FIGURES.json` identifies the latest figure/report directory. Every table is based on the supplied run; missing experiments are never filled with the published numbers. Output order or bold formatting must not be used to select architectures using the test folds. The studies remain exploratory on the development cohort.

## Experiment and table coverage

| Accepted table | Where its values come from |
|---|---|
| 1 — configuration | The run's saved protocol; an accompanying configuration table is exported |
| 2 — image-wise | Optional separately trained image-wise fold CSV; only supplied metrics are exported |
| 3 — original comparison | the main notebook's original-model experiment raw probabilities, summarized over five held-out folds |
| 4 — ablations | the main notebook's original-model experiment core models plus optional historical cross-attention models |
| 5 — paired statistics | Same-patient OOF predictions: patient-cluster slice bootstrap, patient bootstrap, exact McNemar, and separately labeled Holm correction |
| 6 — localization associations | Same-run Dice/IoU, patient correctness, mean/median Dice, patient bootstrap, and mean-mask-area Spearman correlations |
| 7 — literature | Not a model-training output; published comparator values require their original citations and manual source assessment |
| 8 — calibration | Actual OOF probabilities, at slice/patient level and one-vs-rest; also exported by the main notebook's automatic calibration reporting |
| 9 — class/size localization | Mean slice overlap within each patient, then class and patient mean-area tertiles |
| 10 — lambda | the main notebook's lambda experiment test metrics/localization and the already locked validation-only selection |
| 11–12 — modern comparisons | the main notebook's contemporary-baseline experiment; completed TG-CViTNet/VGG16 anchors in the sibling `original_models` directory are included only after data/split checks |
| 13 — resources | the main notebook's resource-profiling option measured JSONs; same hardware/precision required; ConvNeXt FLOPs use its checked equivalent graph while timing uses the original graph |
| 14–15 — threshold/class localization | the main notebook's original-model experiment post-training inference at the five specified thresholds, or the archived-checkpoint CLI in src/localization_followup.py's completed archived-map analysis |
| 16 — matched decoder | the main notebook's decoder-control experiment raw predictions plus per-fold Dice/IoU |

For all six original ablations, leave `INCLUDE_HISTORICAL_ABLATIONS=True` in the main notebook's original-model experiment. This runs **30 fits** (six models × five folds). Setting it to False runs the four-model core (20 fits) and reports only those architectures. The two added graph builders come from the original code archive and passed forward/minibatch compatibility checks; no complete GPU retraining is claimed as part of packaging this code. Existing core model factories, augmentation, optimizer, scheduler and checkpoint selection are preserved.

Tables are generated per experiment rather than pooling unrelated runs. A lambda model's localization must not be attached to a different classification model. Direct fusion has no supervised spatial output: its missing Dice is not zero. Missing FLOP measurements likewise remain missing, not zero.

## Aggregation and uncertainty

`classification_numeric.csv` stores fractions and AUC, fold mean, sample SD (`ddof=1`) and pooled estimates separately. Compact classification tables convert accuracy/precision/sensitivity/specificity/F1 to percent while retaining AUC on [0,1]. Patient predictions are arithmetic means of the slice probability vectors before argmax. Patient and slice weighting are not interchangeable.

The paired statistics exporter retains the original analysis-code sampling: 5,000 multinomial patient-cluster resamples for slice metrics (seed 2026) and 10,000 paired patient resamples for patient metrics (seed 2027). It preserves the fold/patient ordering used in that code. Every row records the actual sample count. Bootstrap-mean differences and observed pooled differences are distinct columns. Exact McNemar p-values and Holm-adjusted p-values are separately labeled; slice McNemar is supplementary because it ignores within-patient dependence. The localization correctness contrast uses 10,000 patient resamples, seed 2029. None of these intervals establishes independent external generalization.

Patient localization first averages the slice scores within each patient. Mask area is foreground pixel count on the resized 224×224 grid, not physical tumor volume. Size strata use the 1/3 and 2/3 patient mean-area quantiles with `searchsorted(..., side='right')`; ties are kept together, so group sizes may differ. All thresholds 0.30–0.70 are reported descriptively; none is selected from test performance. Empty predicted masks have overlap/precision/sensitivity zero and penalized boundary distances equal to the image-grid diagonal. Distances are pixels, not millimetres.

The new Table5 exporter follows the archived analysis code's sample counts rather than assuming that a general manuscript caption describes every historical bootstrap identically. Original archived data reproduce the reported rounded bootstrap differences/intervals under these explicit settings. A new fit is not expected to reproduce the manuscript's exact decimal values.

## Add your own model without changing our training code

Train your model on the same recorded train/validation partitions. Choose its checkpoint using validation only, then export its held-out predictions. A model implemented in PyTorch or another framework can use the same result interface; it does not have to be a Keras model.

Set `CUSTOM_RESULT_DIR` and `CUSTOM_MODEL_NAME` in the main notebook or optional Publication_Figures notebook. No manual metric values are supplied. The exporter checks cache/split identity and the exact mapping of slice index → patient, true class and test fold before comparing predictions. Candidate model identities may differ from the reference model, but its own five folds must have one consistent experiment identity. Different methods or initialization histories remain an exploratory comparison, not a causal isolation of architectural changes.

Expected directory:

```text
my_model/
  protocol.json
  fold1/result.json
  fold2/result.json
  fold3/result.json
  fold4/result.json
  fold5/result.json
```

The candidate's `protocol.json` must include its real training description, `smoke: false`, and the same `data_sha256` and `splits_sha256` as the original run. These identify the data and frozen split file, not the model code. Use the actual IDs, labels and probabilities from evaluation to write each result, for example:

```python
record = {
    'fold': fold_number,
    'identity': your_consistent_experiment_hash,
    'scope': 'held-out outer test',
    'slice_predictions': {
        'dataset_index': test_indices.tolist(),
        'patient_id': patient_ids[test_indices].astype(str).tolist(),
        'truth': zero_based_labels[test_indices].tolist(),
        'probabilities': predicted_probabilities.tolist(),
    },
}
```

Probabilities must be N×3, finite, nonnegative, sum to one, and follow meningioma/glioma/pituitary order. Use zero-based labels 0/1/2 here; the original cache labels.npy uses 1/2/3. Across the five folds all 3,064 slice indices must occur exactly once and all 233 patients must be disjoint between test folds. A comparison cannot be made from five accuracy numbers alone. Localization is optional for custom classifiers; absent attention predictions are not invented.

The optional Publication_Figures.ipynb rerenders these completed outputs without training again. CLI equivalent:

```bash
python src/post_training_figures.py --kind original \
  --results /path/to/original_models \
  --candidate /path/to/my_model --candidate-name my_model
```

## Inputs and practical limits

Training uses the exact original preprocessed cache described in the README. Cell5 now downloads the original public Figshare ZIPs automatically when that cache is absent, verifies the source checksums, prepares the arrays in numeric MAT order and verifies all five original cache SHA256 values. The preprocessing environment is pinned to NumPy 2.0.2, h5py 3.14.0 and OpenCV 4.11.0.86; OpenCV 4.12 changes nine boundary pixels in this cohort and is intentionally not used. Prepared files and downloads are kept in the user's Drive for subsequent notebooks; no dataset account or API key is required. Original checkpoints and archived patient predictions are not uploaded. The supplied notebooks can train new models once the required cache is provided; fixed seeds cannot guarantee identical historical scores across hardware/software. The repository's NOTICE describes licensing; public visibility alone is not a project-wide open-source license.

No training or table-generation script contains a fallback to the paper's result values. The literature table and experiments not run by the user remain explicitly outside that run's generated estimates.

The reconstructed cache was checked in both Windows and Linux: all five original SHA256 values match. The download/resume/checksum path was tested against the live official Figshare endpoint; already verified cached data are reused without re-downloading. See [data preparation checks](DATA_PREPARATION_VALIDATION.json).

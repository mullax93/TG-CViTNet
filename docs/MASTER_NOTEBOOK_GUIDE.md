# One notebook: data, training, figures and tables

Author: Mustafa Mulla  
Last Update: 4 December 2026

Start with [TG_CViTNet_All_in_One.ipynb](../notebooks/TG_CViTNet_All_in_One.ipynb), or [open it directly in Colab](https://colab.research.google.com/github/mullax93/TG-CViTNet/blob/main/notebooks/TG_CViTNet_All_in_One.ipynb).

1. Select a GPU runtime for training.
2. Choose the experiments using the first cell's checkboxes and set your own Drive output folder.
3. Select **Runtime → Run all**. Connect your own Google Drive when prompted.
4. Inspect the compact previews at the end. PDFs, PNGs, CSVs and LaTeX tables remain in the printed Drive output folders.

No separate notebook or manual code-copying is required. The notebook has 14 cells. The longer support cells are collapsed; model implementations remain readable in `src/` and are downloaded from an immutable source revision with individual SHA256 checks.

## Modes

| Mode | Behavior |
|---|---|
| Full experiments | Train the selected experiments and generate their reports |
| Development smoke | One fold, one epoch on development examples; no manuscript result estimates |
| Reports only | Generate reports from already completed selected experiments; no fitting |
| Verify data only | Download, prepare and verify the Figshare cache; no TensorFlow installation or training |

The default selects the six original architectures, 30 fits. Disabling historical ablations leaves four architectures, 20 fits. Optional experiments add 20 lambda fits, 10 decoder-control fits, 30 contemporary-baseline fits, and 5 ResNet-guidance fits. All training options together schedule **95 fits**, each up to 50 epochs with validation early stopping. Resource profiling is an additional optional measurement, not training.

The workflow uses the previously validated data, training and report modules. It does not modify their model definitions, augmentation, optimizer, scheduler, validation selection or patient partitions. It restores the same frozen split JSON bytes as the separate Colab notebooks so saved run identities remain compatible. To change selected models or implementation after starting an experiment, choose a fresh project folder.

## Automatic data preparation

If a verified cache is absent, the notebook downloads the original public Figshare files, checks source checksums, prepares the original ordered arrays and verifies all five original cache SHA256 values before training. The source download is approximately 0.88 GB. No GitHub token, dataset account or API key is needed. Drive login is only for reading/saving the user's own research files. The matching OpenCV version is pinned to 4.11.0.86.

Downloads, cache, best checkpoints and completed fold records persist in Drive. Colab runtime-local files can disappear on disconnect. Rerunning the same settings reuses compatible completed folds; an interrupted incomplete fit restarts from its beginning. The wrapper records the status of every stage under `results/master_runs/<launch>/stages.json`. A failed stage stops subsequent stages and is never recorded as completed. This does not promise mid-epoch recovery or indefinite unattended Colab availability.

## Reports and optional inputs

Figures and tables come from the user's own held-out predictions. The final cell shows a compact overview and a patient-classification table. Each experiment's `LATEST_FIGURES.json` points to the latest reports. `tables/ALL_TABLES.md`, full-precision numeric CSVs and LaTeX snippets are saved alongside figure PDFs/PNGs. The master launch also writes a `result_index.json` with the output folders.

`INCLUDE_LOCALIZATION=True` adds best-checkpoint inference for original-model spatial analyses. This is postprocessing, not additional training. Resource profiling, if selected, runs on the same GPU before training so later reports can link its table. Reports-only mode reads existing resource files rather than profiling them again.

`CUSTOM_RESULT_DIR` imports completed predictions from an own model after the data/split/held-out-patient checks described in the [result comparison guide](RESULT_REPRODUCTION.md). It does not train an arbitrary custom architecture automatically. For model development, edit the downloaded code before training and use a new project/results folder. Re-running the source setup restores the pinned implementation.

Figure2/Table2 require separately trained image-wise fold outputs through `IMAGEWISE_FOLD_RESULTS`; this master notebook does not perform image-wise training. Figure1 is an architecture schematic and is excluded. Table7 is a cited literature comparison, not a model-training output. Optional the archived-checkpoint CLI in src/localization_followup.py supports the author's original archived checkpoints; same-run localization is already integrated in this workflow. Missing inputs are reported, never replaced with paper values.

## Source version and checks

The notebook pins source commit `dda2ca39cd1e89da4f24a586905007c87207dda6` and checks 35 source/requirements/notice files before running. A later README or notebook-only change does not silently change the loaded training code. Future implementation updates require a new reviewed source pin and digest list.

Validation covered the live public source download, exact source hashes, restoration of the original runtime split bytes, all 1,024 mode/selection combinations, rejection of altered source files, own-model/image-wise argument forwarding, and stopping after a simulated failed stage. See [validation record](MASTER_NOTEBOOK_VALIDATION.json). The complete GPU experiments were not rerun to add this wrapper; historical bitwise scores are not guaranteed across hardware/software.

The notebooks folder contains only the main workflow and optional Publication_Figures.ipynb. Previous separate notebooks remain in Git history.

Colab setup automatically creates an isolated Python 3.12 environment when the notebook kernel uses a different Python version. The kernel itself is not replaced; training dependencies and experiment subprocesses use the verified Python 3.12 environment. Reopen the current notebook from GitHub if an older copy stops at a kernel-version assertion.

Colab setup uses the non-interactive `Agg` backend in training/report subprocesses, avoiding inheritance of the notebook kernel's inline backend. On an NVIDIA runtime, it installs TensorFlow 2.20.0 CUDA dependencies into the isolated Python 3.12 environment. Full training stops before data download when no NVIDIA runtime is connected; TensorFlow import errors are printed in full.

Before a data-dependent stage, Cell 3 checks the pinned preprocessing versions and a deterministic cubic-resize fixture. Preparation restores the frozen IPP settings; cache hashes remain mandatory. See [preprocessing recovery](PREPROCESSING_TROUBLESHOOTING.md). Setup streams pip output explicitly so progress remains visible in Colab.

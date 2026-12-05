# Exact Figshare cache preparation

Updated: 5 December 2026

The frozen folds require the original five cache SHA-256 values. A successful download does not guarantee identical preprocessing: cubic interpolation can differ between OpenCV releases and execution backends.

## Reproduced causes

Controlled reconstruction of all 3,064 images from the same original MAT files, using NumPy 2.0.2 and h5py 3.14.0:

| OpenCV and resize configuration | Different pixels from the frozen images | Different slices |
|---|---:|---:|
| 4.11.0, optimized IPP enabled | 0 | 0 |
| 4.11.0, IPP disabled | 2,314,012 | 3,064 |
| 4.11.0, optimizations disabled | 2,314,012 | 3,064 |
| 4.12.0, default optimized IPP | 9 | 9 |

These are reproduced failure mechanisms, not proof of the cause of an earlier unrecorded runtime failure. The original Drive execution log was located and checked: official raw-download checks passed, then all images were prepared before images.npy failed its final identity check. It did not record its actual hash, loaded package versions/paths or backend settings, so it cannot be retrospectively assigned to one row. The later Drive log confirms verified-cache reuse, rather than a new reconstruction. A subsequent clean Colab run matched all five original cache hashes.

## Prevention and recovery

Preparation now checks the loaded NumPy/OpenCV/h5py versions, explicitly enables optimized IPP with non-exact IPP operations disabled, and checks a procedural 512-to-224 cubic-resize fixture. The fixture contains no MRI or patient data. This preflight runs before a large download when preprocessing is needed. A valid existing Drive cache continues to be verified and reused.

If setup reports incompatible versions, reopen the current notebook and rerun setup cells 2 and 3 in a fresh runtime. Local users should install the recorded requirements in a fresh Python 3.12 environment. The expected OpenCV wheel is opencv-python-headless==4.11.0.86. Installing another OpenCV distribution into the same environment can replace the cv2 module; the loaded module path is recorded for diagnosis.

If the resize probe fails with correct versions, inspect PREPROCESSING_ENVIRONMENT. Use an x86-64 official-wheel runtime with IPP available. Do not disable hash checks or replace the frozen expected hashes.

A completed reconstruction writes preprocessing_environment.json and preprocessing_diagnostics.json beside the cache. A mismatch records every expected/actual hash, loaded package paths, CPU capabilities, OpenCV build fingerprint and relevant environment overrides. Pending files are retained for diagnosis and no new cache files are promoted. Training remains blocked until all original checks pass. These reports can include local filesystem paths; review them before sharing publicly.

The training architectures, frozen folds, labels, expected cache hashes and hyperparameters have not changed.

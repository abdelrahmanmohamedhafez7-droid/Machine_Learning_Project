# A3 image track — handoff and Windows CPU runbook

## Status and blockers
This is a development checkpoint, not a trained classifier. Oxford's host is outside this Arena environment's permitted outbound hosts; no official dataset was acquired. ImageNet weights are also not cached here and TensorFlow's usual weights host is outside the allowlist. No actual dataset counts, trained artifacts, test metrics, learning curves, licensed external-image predictions, or model hashes exist. The notebook was schema-validated, not executed. TensorFlow runs on the sandbox CPU; no CUDA GPU was detected. No dataset replacement was used. Do not report synthetic test outcomes as real model performance.

## Full Windows CMD procedure
Run from a clean checkout on a Windows machine with **64-bit Python 3.11**, sufficient RAM/disk space, Internet access to Oxford and TensorFlow's pretrained weights, and permissions to use the data. Allow substantial CPU time (SVM grid and MobileNetV2 training can be slow). These are CMD, not PowerShell, commands. Replace example paths. Do not type the `REM` comments as commands if copying individual lines.

```cmd
cd /d C:\path\to\Machine_Learning_Project
py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r docs\A3\requirements.txt
python -m pip check
python -m src.image_classification environment

REM Either use the official automatic download:
python -m src.image_classification download
REM Or put the two official archives in one directory and use instead:
REM python -m src.image_classification download --archive-dir "C:\path\to\official-archives"
python -m src.image_classification verify
python -m pytest -q tests\test_image_classification.py

REM Full training and all-model evaluation (pretrained weights may download):
python -m src.image_classification train
REM After interruption, or for a safe rerun, use instead:
REM python -m src.image_classification train --resume
python -m src.image_classification verify-models

REM Execute the notebook without retraining completed verified models:
python -c "import nbformat; from nbclient import NotebookClient; p='notebooks/03_Image_Classification.ipynb'; n=nbformat.read(p,as_version=4); NotebookClient(n,timeout=None,kernel_name='python3').execute(); nbformat.write(n,'data/images/cache/03_executed.ipynb')"
python -m src.image_classification verify-models

REM Test separately licensed local images; supply their true labels and attribution:
python -m src.image_classification external "C:\photos\cat.jpg" "C:\photos\dog.jpg" --truth Cat Dog --source "Photographer and source URL" --license "Applicable license" --output reports\images\external_predictions.json
```

Automatic or manual archives are in `data/images/raw/` by default; manual archives may be elsewhere. Extracted originals are in `data/images/extracted/`; extraction hashes in `data/images/extraction_manifest.json`; HOG and executed notebook in `data/images/cache/`. Trained models and completed checkpoint metadata are in `models/images/`. Reports, gallery and model hash manifest are in `reports/images/`. `external` overwrites its output file; choose a new `--output` to keep multiple batches, include truth labels to mark failures, and record individual source/license details if they differ. Never include arbitrary private photos in Git. External outputs are not official test results.

Resume verifies the dataset/split, full source hash, pinned package versions and artifact SHA-256 before loading each completed model. HOG cache keys include ordered image hashes and source, and cached files have checksums. An interrupted **incomplete** model is restarted from scratch; the remaining completed models are reused. MobileNet's interim best file is not treated as a completed checkpoint. `train` without `--resume` deliberately retrains; any new workflow clears old final metrics/charts/manifest before work, so an interrupted run cannot present old reports as current. The notebook uses the same stages and `resume=True`; it re-evaluates but does not retrain verified complete checkpoints. If source, data or dependencies change, checkpoints are intentionally invalidated. Training may differ across hardware despite seed 42 and deterministic-op request.

## Design and reports
The official test partition is held aside; trainval is stratified 80/20. Exact decoded RGB-pixel duplicates are removed, with test taking priority. Near-duplicate detection is not provided. RGB is resized to 128×128. HOG scales intensity to [0,1], converts to grayscale and computes 9 orientation bins, 8×8 cells and 2×2 blocks with L2-Hys. Scaling is inside each CV fold. KNN and an uncalibrated SVM use bounded three-fold training-only macro-F1 search. After SVM hyperparameters are selected, probability calibration uses training folds only. MobileNetV2 uses an ImageNet frozen backbone, training-only augmentation, a simple binary head, correct internal normalization, early stopping and a best validation-loss checkpoint. No backbone fine-tuning is done.

The three finished models are frozen and SHA-256 recorded; validation macro F1 chooses the best before **all three** are evaluated on the same official test rows. Test scores never select hyperparameters. `metrics.json` contains all three test and validation metrics. `charts.json` contains all three test confusion matrices, training class distribution, per-partition breed counts/dimensions, measured MobileNet epoch records (`epoch`, `train_accuracy`, `val_accuracy`, `train_loss`, `val_loss`), classical CV tuning results, training gallery metadata and correct/incorrect test examples. `evaluation.json` contains all test classification reports and per-image predictions. Dataset-local `image_path` values are filesystem-relative metadata, not publicly served URLs; A4 must explicitly and safely serve permitted images or show a not-ready state. The model IDs and `predict(PIL.Image.Image, model_id)` contract remain unchanged. Joblib/Keras files must only be loaded from trusted sources. The model is a binary in-distribution classifier, not an arbitrary-animal detector.

## Artifact delivery
Do not commit raw archives, original images, HOG cache, `.keras` or `.joblib` binaries to normal Git. After training, run `verify-models`, then separately deliver the three `models/images/` binaries, their `.checkpoint.json` metadata, `reports/images/artifact_sha256.json`, reports, dataset/exclusion report, archive hash manifest, and applicable attribution/license notices through an approved artifact store or physical submission. Preserve the directory layout and original source code and pinned dependencies. On the receiving machine restore files into the same paths, install the pinned requirements, then run `python -m src.image_classification verify-models` and a local inference smoke test. Hashes check integrity, not trust or authenticity. Check license/photograph rights before including data or external examples. Do not put an external predictions file containing private paths or unlicensed images into a public repo.

## Arena verification
`TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q` passed 18 synthetic tests with one TensorFlow/NumPy deprecation warning. The pinned environment check and `pip check` passed on Linux CPU. NumPy 1.26.4 and Keras 3.16.0 failed Keras model serialization in two tests, so Keras is explicitly pinned to 3.11.3; both serialization tests pass with that pin. PyPI metadata was checked for compatible CPython 3.11 Windows x86-64 wheels for every direct pin, including the universal Keras wheel; this is not a Windows installation or execution test. Source and dependency changes invalidate earlier completed checkpoints, so resume will retrain them rather than silently reuse incompatible artifacts. Notebook schema and all 15 section headings were validated; the notebook was not executed. These tests and an untrained MobileNetV2 serialization check do not establish dataset quality or classifier accuracy. Dataset acquisition, actual training and evaluation, notebook execution, independent licensed photo tests, Windows execution and artifact delivery remain to be performed locally.

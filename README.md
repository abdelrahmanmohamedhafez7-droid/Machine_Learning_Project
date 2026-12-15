# ML Studio — Interactive Machine Learning Lab

An undergraduate machine learning project that trains, evaluates and **serves** three
different kinds of supervised models behind one Flask web application. Every number
shown in the interface comes from a committed report file that was produced by an
actual run; nothing is invented, and nothing is trained while the app is serving
requests.

- **Track A1 — regression** on UCI Auto MPG (six models).
- **Track A2 — structured classification** on Palmer Penguins (six models).
- **Track A3 — image classification** on Oxford-IIIT Pet, cat vs dog (three models).
- **Track A4** built the Flask application and the offline charting front end.
- **Track A5** (this branch) integrated the four tracks, unified the environment,
  added the owner-artifact installer, the combined test suite and this README.

Status of this checkout: the regression and classification models are committed and
ready. The image models were trained on the project owner's Windows computer and are
delivered as a separately verified ZIP; until that ZIP is installed the Image Lab page
honestly reports "not ready" instead of showing placeholder numbers.

---

## 1. The three tasks and all fifteen models

| Task | Dataset | Target | Held-out test rows | Model IDs |
| --- | --- | --- | --- | --- |
| Regression | UCI Auto MPG | `mpg` (miles per gallon) | 80 | `linear`, `polynomial`, `knn`, `tree`, `forest`, `svr` |
| Classification | Palmer Penguins | `species` (Adelie / Chinstrap / Gentoo) | 69 | `logistic`, `knn`, `tree`, `forest`, `naive_bayes`, `svm` |
| Image classification | Oxford-IIIT Pet | `Cat` / `Dog` | 3 668 (owner-local run) | `hog_knn`, `hog_svm`, `mobilenetv2` |

Fifteen model IDs in total, all exposed through the same JSON API and the same UI.

**Regression inputs** (units): `cylinders` (count), `displacement` (cu. in.),
`horsepower` (hp), `weight` (lb), `acceleration` (0–60 mph seconds), `model_year`
(two-digit year), `origin` (1 = USA, 2 = Europe, 3 = Japan). `car_name` is excluded by
the project contract. Output unit is MPG.

**Classification inputs** (units): `bill_length_mm`, `bill_depth_mm`,
`flipper_length_mm` (mm), `body_mass_g` (g). Output is a species label plus the
class probabilities returned by the fitted pipeline.

**Image inputs**: a JPG/PNG/WebP upload (≤ 8 MB, 16–8000 px per side). Output is
`Cat` or `Dog` plus the model's own probabilities. This is a binary in-distribution
classifier, not a general animal detector.

---

## 2. Dataset sources and licenses

| Dataset | Source | License / attribution |
| --- | --- | --- |
| UCI Auto MPG | <https://archive.ics.uci.edu/dataset/9/auto-mpg> | CC BY 4.0 (UCI Machine Learning Repository) |
| Palmer Penguins | <https://allisonhorst.github.io/palmerpenguins/> | CC0 (Horst, Hill & Gorman) |
| Oxford-IIIT Pet | <https://www.robots.ox.ac.uk/~vgg/data/pets/> | CC BY-SA 4.0 per the project contract; see `data/images/README.md` for the caveat that the photographs originate from the web — verify individual rights before redistribution |

Citation used for Oxford-IIIT Pet: Parkhi, Vedaldi, Zisserman, Jawahar, *Cats and Dogs*,
CVPR 2012.

Committed datasets are the normalized CSVs that the models were fitted on
(`data/regression/auto_mpg.csv`, `data/classification/penguins.csv`), plus the raw UCI
`auto-mpg.data` / `auto-mpg.names` and the raw penguins CSV. **Raw Oxford images are
never committed** (`.gitignore` excludes `data/images/raw/`, `data/images/cache/`,
`data/images/extracted/`).

---

## 3. Evaluation methodology (honest version)

Every task uses seed 42, fits preprocessing on training data only, tunes on training
data only, and keeps one untouched held-out test partition that is reported once.

- **A1 regression.** 80/20 train/test split of 398 rows. Five-fold cross-validation on
  the training split chooses the best pipeline by **CV RMSE**. Preprocessing (imputation,
  scaling, one-hot encoding of `origin`, polynomial expansion) lives inside each
  scikit-learn `Pipeline`, so no test information leaks into fitting. Reported metrics:
  MAE, MSE, RMSE, R².
- **A2 classification.** Stratified 80/20 split of 342 usable rows (two of the original 344 rows with missing
  feature values are documented and excluded), giving 273 training rows and 69 test rows.
  The model is chosen by **mean stratified 5-fold CV macro F1 on the training split**.
  Reported metrics: accuracy, macro precision/recall/F1 and confusion matrices.
  Tuning comparisons are CV-vs-CV only; they are never mixed with test scores.
- **A3 image classification.** The official Oxford `trainval`/`test` split is respected:
  2 941 train, 736 validation (stratified 80/20 of trainval) and 3 668 official test
  images, 7 345 retained after four documented exclusions. Hyperparameters are tuned on
  training folds; all three frozen models are then evaluated on the same test rows, and
  the final model is selected by **validation macro F1**. MobileNetV2 uses a frozen
  ImageNet backbone with a small trained binary head.

R² is a regression statistic and is always labelled as such; it is never presented as
accuracy. Cross-validation, validation and held-out test numbers are labelled
separately in the UI and are not compared across different tuning protocols.

---

## 4. Real measured results

### Regression — held-out test set (n = 80), selected by training CV RMSE

| Model | R² | RMSE (MPG) | MAE (MPG) |
| --- | --- | --- | --- |
| Linear Regression | 0.8449 | 2.8877 | 2.2882 |
| Polynomial Regression | 0.8936 | 2.3920 | 1.6643 |
| KNN Regression | 0.9126 | 2.1682 | 1.7179 |
| Decision Tree | 0.8580 | 2.7634 | 2.0308 |
| Random Forest | 0.9141 | 2.1489 | 1.5806 |
| **SVR (selected)** | **0.9272** | **1.9790** | **1.5780** |

### Classification — held-out test set (n = 69), selected by training CV macro F1

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | --- | --- | --- | --- |
| Logistic Regression | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| **KNN (selected)** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| Decision Tree | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Naive Bayes | 0.9855 | 0.9892 | 0.9762 | 0.9822 |
| SVM | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

### Image classification — owner-local Windows run, official test set (n = 3 668)

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
| --- | --- | --- | --- | --- |
| HOG + KNN | 0.6720 | — | — | 0.4962 |
| HOG + SVM | 0.7552 | — | — | 0.6977 |
| **MobileNetV2 (selected by validation macro F1)** | **0.9820** | **0.9815** | **0.9772** | **0.9793** |

The complete image metrics file, charts and notebook arrive with the handoff ZIP
(§7). These figures are **owner-local execution evidence**, not a re-run inside Arena,
and they are not guaranteed accuracy on new photographs.

### Limitations to state in the discussion

- The penguin dataset is small (344 rows) and very separable; 1.0 test accuracy on 69
  rows means "all 69 rows were classified correctly", not "this model is perfect on
  unseen real-world penguins".
- The Auto MPG rows are 1970s–1980s US-market cars; MPG predictions outside that
  engineering range are extrapolation.
- Everything was trained on CPUs with fixed seeds; retraining on another machine can
  produce slightly different numbers.
- HOG + KNN/SVM are classical baselines; MobileNetV2 is far stronger but is a frozen
  ImageNet backbone, so its head has only seen this cat/dog distribution.
- Hashes prove integrity, not authenticity, and no model is a substitute for
  human verification of a photograph.

---

## 5. Architecture and folder structure

```
Machine_Learning_Project/
├─ app.py                     Flask app: 7 pages + JSON API (no training code)
├─ requirements.txt           Unified Python 3.11 dependency set (track A5)
├─ src/
│  ├─ regression.py           A1: data, pipelines, CV tuning, evaluate, predict()
│  ├─ classification.py       A2: data, pipelines, CV tuning, evaluate, predict()
│  └─ image_classification.py A3: download, HOG, MobileNetV2, train, evaluate, predict()
├─ data/
│  ├─ regression/             auto_mpg.csv (+ raw UCI files, metadata.json)
│  ├─ classification/         penguins.csv, raw CSV, LICENSE.md
│  └─ images/                 README + ignores; raw/extracted data stays local
├─ models/
│  ├─ regression/*.joblib     6 fitted pipelines + metadata.json (committed)
│  ├─ classification/*.joblib 6 fitted pipelines (committed)
│  └─ images/                 owner-local .joblib/.keras, installed from the ZIP
├─ reports/
│  ├─ regression/             metrics.json, charts.json, eda_summary.json, figures/
│  ├─ classification/         metrics.json, charts.json, reports, hashes, figures
│  └─ images/                 installed from the owner handoff ZIP
├─ notebooks/                 01_Regression, 02_Classification, 03_Image_Classification
├─ templates/                 7 pages + error page (Jinja2)
├─ static/
│  ├─ css/  js/               design system, page controllers, adapters
│  ├─ vendor/                 offline Chart.js, zoom, boxplot, matrix, fonts + licenses
│  └─ assets/samples/         4 external demo images (not test data)
├─ tests/                     track tests + combined integration + installer tests
├─ scripts/                   install_image_artifacts.py, verify_install.py, *.bat
└─ docs/                      PROJECT_CONTRACT.md, A1–A4 handoffs, A5/HANDOFF.md
```

### HTTP interface

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Home |
| GET | `/regression` | Regression lab |
| GET | `/classification` | Classification lab |
| GET | `/images` | Image Lab |
| GET | `/comparison` | Model Comparison (all three tasks) |
| GET | `/explorer` | Dataset Explorer |
| GET | `/about` | About / methodology |
| POST | `/api/predict/regression` | `{"model_id": "svr", "features": {...}}` |
| POST | `/api/predict/classification` | `{"model_id": "knn", "features": {...}}` |
| POST | `/api/predict/images` | multipart `image` + `model_id` |
| GET | `/api/metrics/<task>` | real `metrics.json` passthrough or explicit not-ready |
| GET | `/api/charts/<task>` | real `charts.json` passthrough or explicit not-ready |
| GET | `/api/status` | per-model readiness (not ready / partially / artifacts present / verified) |
| GET | `/api/metadata` | task and model catalog |
| GET | `/api/dataset/<task>` | dataset explorer payload (filter, histogram, correlation, box plots) |
| GET | `/api/samples/images` | demo sample list |
| GET | `/api/image-asset/<path>` | safely served dataset/report images |

The API never fabricates a prediction, probability, metric or chart. Missing or corrupt
artifacts produce `503 not_ready` / `invalid_artifact` with a message, and the UI renders
an empty or error state.

### What each chart is reading

| Chart | Source field | Scope |
| --- | --- | --- |
| Before/after tuning, regression | `reports/regression/charts.json` → `tuning_comparison` list (`before_rmse`/`after_rmse`, …) | Training 5-fold CV, cross-checked against `metrics.json` `baseline_cv_metrics`/`cv_metrics` before it is plotted |
| Before/after tuning, classification | `reports/classification/charts.json` → `tuning_comparison` object keyed by model id (`before`/`after` per metric, `partition`, `protocol`, `seed`) | Training stratified 5-fold CV |
| Tuning candidates, image lab | `reports/images/charts.json` → `tuning_comparison[model]` records (`parameters`, `mean_cv_f1_macro`, `std_cv_f1_macro`) | Training CV candidates; A3 supplies no matched baseline, so no before/after pair is drawn |
| Confusion matrices, learning curves | `charts.json` → `confusion_matrices`, `learning_curves` | Held-out test matrices; measured MobileNetV2 epoch history (A1/A2 have no epoch history, so that card is hidden) |
| Dataset splits, class/breed counts, dimensions, exclusions | `reports/images/dataset.json` → `retained_counts`, `class_distribution`, `breed_distribution`, `dimensions`, `exclusions` | Per split, with an "All retained" option; the Cat/Dog chart states its scope in the subtitle |
| Gallery and prediction examples | `charts.json` → `gallery`, `prediction_examples[model]` | Genuine training gallery entries and held-out test correct/incorrect predictions |

Tuning charts are never plotted against test scores: an entry is shown only when metric,
partition and cross-validation protocol all match, and the card states the training-CV
scope in its badge and subtitle.

---

## 6. Windows setup (Python 3.11)

### 6.1 Automated (recommended)

```cmd
git clone https://github.com/abdelrahmanmohamedhafez7-droid/Machine_Learning_Project.git
cd Machine_Learning_Project
scripts\setup_windows.bat
```

`setup_windows.bat` creates `.venv`, installs `requirements.txt`, runs `pip check` and
then `scripts\verify_install.py`.

### 6.2 Manual

```cmd
cd /d C:\path\to\Machine_Learning_Project
py -3.11 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python scripts\verify_install.py
```

Python **3.11 64-bit** is required (TensorFlow 2.19.1 and the pinned wheels are built
for it). Install TensorFlow's CPU build only — no GPU is needed.

Key pins: `numpy==1.26.4`, `pandas==2.2.3`, `scikit-learn==1.6.1`, `scipy==1.15.3`,
`joblib==1.4.2`, `matplotlib==3.9.4`, `seaborn==0.13.2`, `Pillow==11.3.0`,
`scikit-image==0.25.2`, `tensorflow==2.19.1`, `keras==3.11.3`, `pytest==8.4.2`,
`Flask==3.1.3`. The reasoning behind the two deliberate conflict decisions (Pillow and
pytest) is recorded in `requirements.txt` and `docs/A5/HANDOFF.md`.

---

## 7. Installing the verified image handoff ZIP

The three image models are **not** in Git. They travel as
`A3-Verified-Handoff.zip` from the owner's Windows machine. The installer verifies it and
copies the files, without retraining. The archive contains exactly fourteen members:

```
models/images/hog_knn.joblib                 models/images/hog_knn.checkpoint.json
models/images/hog_svm.joblib                 models/images/hog_svm.checkpoint.json
models/images/mobilenetv2.keras              models/images/mobilenetv2.checkpoint.json
reports/images/artifact_sha256.json          reports/images/charts.json
reports/images/dataset.json                  reports/images/evaluation.json
reports/images/gallery.png                   reports/images/metrics.json
notebooks/03_Image_Classification.ipynb      SOURCE_COMMIT.txt
```

Example owner-local location (use your own path):

```cmd
REM optional: audit the archive before installing anything
python scripts\install_image_artifacts.py --list E:\ML-Studio-Local\A3-Verified-Handoff.zip

REM verify + install
python scripts\install_image_artifacts.py E:\ML-Studio-Local\A3-Verified-Handoff.zip

REM owner-local acceptance: fails unless all fifteen models and the notebook verify
python scripts\verify_install.py --strict
```

The installer checks the exact archive size (198 151 566 bytes) and SHA-256
(`08da343c…fb952b`), ZIP integrity, the member-path policy, no traversal/duplicate
members, symlink members, the embedded `SOURCE_COMMIT.txt` (must name `54120e2a…`), and
the SHA-256 of each of the three model files. It also validates, **before anything is
copied**:

- each `.checkpoint.json` against its own model digest plus the metadata the training
  code writes (`fingerprint`, and `tuning`/`best_parameters` or `learning_curves`);
- `reports/images/artifact_sha256.json` against the three pinned model digests;
- every report JSON (parse) and `gallery.png` (PNG signature);
- the executed notebook: 15 code cells, all executed without error, and cell sources and
  order identical to the accepted source notebook.

Files are staged first, then copied atomically and re-verified, and a receipt is printed.

### The notebook is safely upgraded, not blindly overwritten

A clean checkout ships the **unexecuted** source notebook. The handoff carries the
**executed** one at the same path. The installer recognises this single expected
replacement:

- if the local notebook is the accepted source notebook (or a previously installed
  executed copy), it is replaced, and the original is first copied to
  `notebooks\.notebook-backups\<name>.<timestamp>.<sha8>.ipynb` (git-ignored) — it also
  stays in Git history;
- if the local notebook was edited by hand, the run stops and names the file. Pass
  `--replace-notebook` only if you really intend to overwrite that local work;
- every other file with different content still requires an explicit `--force`;
- re-running the installer when everything is already installed is a no-op (verified
  identical, nothing copied, no extra backup).

Then open <http://127.0.0.1:5000/images> and classify one of the four demo samples.

## 8. Reusing an existing local Oxford dataset (no re-download)

Installing the ZIP gives you the trained models and reports, so **prediction works
without the dataset**. The raw images are only needed for the Dataset Explorer gallery
thumbnails and for re-running training.

If the dataset was already extracted during the earlier training run (for example at
`E:\ML-Studio-Local\A3-Training\data\images\extracted` with
`extraction_manifest.json` beside it), reuse it instead of downloading ~800 MB again:

```cmd
REM copy the already-extracted dataset into this checkout
robocopy "E:\ML-Studio-Local\A3-Training\data\images\extracted" "data\images\extracted" /E
copy "E:\ML-Studio-Local\A3-Training\data\images\extraction_manifest.json" "data\images\"
```

or, to avoid duplicating the files, create a directory junction:

```cmd
mklink /J "data\images\extracted" "E:\ML-Studio-Local\A3-Training\data\images\extracted"
copy "E:\ML-Studio-Local\A3-Training\data\images\extraction_manifest.json" "data\images\"
```

`python -m src.image_classification verify` re-checks the extraction against
`extraction_manifest.json` and reuses it when the hashes still match. The official
archives `images.tar.gz` / `annotations.tar.gz` can likewise be placed in
`data\images\raw\` (or passed with `--archive-dir`) and are then used without any
download.

**Gallery paths stay valid on Windows** because the application always resolves gallery
entries relative to the repository root: the reports store paths such as
`data/images/extracted/images/Abyssinian_1.jpg`, and `/api/image-asset/...` accepts both
`/` and `\` separators while refusing anything outside `data/images/` and
`reports/images/`. Never copy the dataset to another drive and expect absolute `E:\...`
paths to render — either copy it to `data\images\extracted` or create the junction shown
above, so the relative path still resolves inside the checkout.

**The handoff ZIP does not contain the raw images.** Missing gallery images are not an
error: the explorer shows an empty state and the rest of the application keeps working.
When `reports/images/dataset.json` is present the explorer shows the retained split counts,
total retained images, exclusions and per-split class/breed/dimension statistics read from
that report — none of those numbers are hardcoded.

## 9. Notebooks

| Notebook | What it does | Re-running it |
| --- | --- | --- |
| `notebooks/01_Regression.ipynb` | Full A1 EDA → preprocessing → CV tuning → test evaluation → charts | would retrain; the committed artifacts already exist, so only do this deliberately |
| `notebooks/02_Classification.ipynb` | Full A2 pipeline and report generation | same caveat |
| `notebooks/03_Image_Classification.ipynb` | A3 stages with `resume=True`; re-evaluates without retraining verified checkpoints | needs the dataset; the executed copy arrives with the ZIP |

Execute a notebook without leaving the checkout:

```cmd
python -m nbconvert --to notebook --execute notebooks\01_Regression.ipynb --output-dir data\regression\cache
```

After installing the image ZIP, `python -m src.image_classification verify-models`
re-checks the three saved hashes and confirms the checkpoints are intact.

---

## 10. Testing

```cmd
scripts\verify_windows.bat
```

which is equivalent to:

```cmd
python -m pytest tests -q
python scripts\verify_install.py
```

The suite covers the A1/A2/A3 track tests, the A4 web tests, the A5 combined
integration tests (`tests/test_integration.py`), the artifact-installer security tests
(`tests/test_install_image_artifacts.py`) and the verification-script tests
(`tests/test_verify_install.py`). Integration tests use the **real** committed models;
synthetic fixtures appear only where a real artifact cannot exist inside the sandbox
(image models, mock image files) and are labelled as such in the test names and
docstrings. If Node.js is present, the front-end adapters and every shipped script are
also executed/syntax-checked.

The suite is written to pass in **both** installation states:

| State | Meaning | What happens |
| --- | --- | --- |
| STATE_A | clean integrated checkout, no A3 artifacts | absence scenarios run against isolated temporary roots; the five real-image acceptance tests are reported as **skipped/pending** |
| STATE_B | verified A3 handoff installed | the real-image acceptance tests run for real (pinned hashes, model loading, HTTP-vs-direct parity, report schemas, no training/network); absence scenarios still pass because they are isolated |

`python scripts\verify_install.py` reports `Models ready: 12/15` on a clean checkout and
`15/15` once the handoff is installed and verified. `--strict` turns any missing or
invalid image artifact into a failure, which is what the owner-local acceptance run
should use.

---

## 11. Running the application

```cmd
scripts\start_app.bat
```
or
```cmd
call .venv\Scripts\activate.bat
python app.py
```

Open <http://127.0.0.1:5000>. The app binds to `127.0.0.1` by default; set
`FLASK_HOST=0.0.0.0` only when you deliberately want a network-visible instance, and
`FLASK_PORT` to change the port. `FLASK_DEBUG=1` enables the debugger for development
only. Starting the app performs **no training and no downloads**.

---

## 12. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'src'` | run commands from the repository root, or use the `.bat` scripts which `cd` there for you |
| `pip check` reports broken requirements | you mixed environments; recreate `.venv` and install `requirements.txt` only |
| `tensorflow` import error on Python 3.12 | use Python 3.11 64-bit; TensorFlow 2.19.1 is pinned for it |
| Image Lab shows "not ready" | the A3 ZIP is not installed — see §7; this is expected and honest |
| `metrics_ready` false for images after installing | `reports/images/metrics.json` was not installed; re-run the installer with `--list` to audit the archive |
| Installer refuses the archive | size/SHA mismatch, missing `SOURCE_COMMIT.txt`, a missing checkpoint/report member, or an unexpected member — read the message; never bypass it by copying files by hand |
| Installer says the notebook has "local modifications" | you edited `notebooks/03_Image_Classification.ipynb`; keep your work (commit or copy it) and re-run with `--replace-notebook`, or restore the notebook with `git checkout -- notebooks/03_Image_Classification.ipynb` |
| `metrics_ready` false for images after installing | `reports/images/metrics.json` was not installed; re-run the installer with `--list` to audit the archive |
| Strict verification fails with 12/15 models | the A3 handoff ZIP is not installed yet (or a model hash differs); see §7 |
| `OSError: [Errno 98] Address already in use` | another server holds the port; set `FLASK_PORT=5001` |
| Charts blank but metrics fine | a browser extension blocked local assets; the vendor bundle is in `static/vendor/` and needs no internet |
| `zipfile.BadZipFile` when installing | the download was truncated; copy the ZIP again and check its SHA-256 |
| Predictions look odd for extreme inputs | you are extrapolating outside the training range (see §4 limitations) |

---

## 13. Distribution and repository restrictions

- No raw Oxford archives, extracted images, HOG caches, `.keras` or `.joblib` image
  binaries in ordinary Git — they are git-ignored and delivered separately with
  licenses and attribution.
- The committed A1/A2 model files are small (≈5 MB total) and are required for the
  application to work offline.
- Do not commit private photographs, credentials, or `external_predictions*.json`
  produced from personal images.
- Keep `static/vendor/licenses/` with the vendored chart libraries (Chart.js, zoom,
  boxplot, matrix, Hammer.js, Inter, JetBrains Mono, Space Grotesk).
- Hashes documented here prove integrity, not authorship; review licenses before any
  redistribution or public demo.

---

## 14. Further documentation

- `docs/PROJECT_CONTRACT.md` — the agreed scope and rules for all tracks.
- `docs/A1/HANDOFF.md`, `docs/A2/HANDOFF.md`, `docs/A3/HANDOFF.md`,
  `docs/A4/HANDOFF.md` — per-track evidence, commands and limitations.
- `docs/A5/HANDOFF.md` — integration record: source commits, ancestry, environment,
  tests actually executed, browser status and the remaining owner-local acceptance steps.

## 15. Final owner-local acceptance (A5-R3)

**Accepted executable revision:** `43854f99be7180b3e8d48af480827142491024eb`  
**Tree:** `b283c71672c5c9b1d93bd532ae3a5357a27047e9`

The owner-provided Windows execution log records Python 3.11.9, 269 passed,
zero failed and zero skipped (22 warnings, 41.02 seconds), strict installation
verification with 15/15 models ready, all three pinned image-model digests
matching, and 15 executed image notebook code cells with unchanged source.
Owner-provided browser screenshots show all seven pages, predictions from
the three tracks, model comparisons, training-CV tuning charts, confusion
matrices, MobileNetV2 epoch curves, and the Oxford dataset explorer with real
gallery and prediction examples. This is owner-local test and visual evidence
reviewed by the central reviewer, not a fresh Arena or reviewer execution.

The owner-local `reports/images/dataset.json` records 2,941 training,
736 validation and 3,668 test images (7,345 retained). All four exclusions
have reason `invalid image` and detail `Unexpected format PNG`:
Abyssinian_5 (test), Egyptian_Mau_14, Egyptian_Mau_156 and Egyptian_Mau_186
(trainval). Earlier synthetic-fixture exclusion breakdowns are not production
dataset facts. No model, metric, dataset, notebook source or application code
is changed by this documentation clarification.

The verified local A3 handoff remains a separate 198,151,566-byte archive
(SHA-256 `08da343c0dca2b0a2a2d092c7ba18f8eb5111698c80156b71890456815fb952b`).
It is not included in the ordinary Git repository. Preserve the immutable
source history (the notebook identity tests use it), obtain image artifacts
through an approved channel, and obtain the Oxford images from the official
source subject to applicable rights. A source checkout alone is not a fully
installed 15-model runtime. Final source merge and distribution are separate
release actions.

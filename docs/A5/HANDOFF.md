# A5 — Central integration handoff

Central integration record for ML Studio. Everything below is either an executed
command in the Arena sandbox or an explicitly labelled owner-local result. Nothing here
is a deployment claim: the application runs locally and still needs the owner's Windows
acceptance pass.

---

## 1. Entry identity

| Item | Value |
| --- | --- |
| Repository | `abdelrahmanmohamedhafez7-droid/Machine_Learning_Project` |
| Base branch | `central/integration` |
| Expected base HEAD | `deefee66731b6261150770f6f8c74a421268a250` — **verified** |
| Expected base tree | `fe9c6c03685e75586a6d65cc488d6f3f51c52973` — **verified** |
| Executed integration branch | `arena/afc806eb-machine-learning-project` |
| Entry HEAD of that branch | `deefee66731b6261150770f6f8c74a421268a250` (clean worktree) |
| Protected refs at entry | `origin/main` = `origin/central/integration` = `deefee66…` |

Verification commands and results:

```text
$ git status --porcelain          -> (empty, clean worktree)
$ git rev-parse HEAD              -> deefee66731b6261150770f6f8c74a421268a250
$ git rev-parse HEAD^{tree}       -> fe9c6c03685e75586a6d65cc488d6f3f51c52973
$ git rev-parse origin/main       -> deefee66731b6261150770f6f8c74a421268a250
$ git rev-parse origin/central/integration -> deefee66731b6261150770f6f8c74a421268a250
```

---

## 2. Integrated sources (exact accepted commits)

| Track | Branch | Accepted HEAD | Tree | PR | Verified |
| --- | --- | --- | --- | --- | --- |
| A1 regression | `arena/d90576f5-machine-learning-project` | `1f01103b525a3fe0306d895cc7a151033e04cd4c` | `d80fc309e6120a5ca9bcf1c030c97db8b400d2f2` | #3 | exact commit fetched, base is ancestor |
| A2 classification | `arena/ac5b33a2-machine-learning-project` | `48088386fc92ed1e027a8e25daba604a42893462` | `80ed99bc1e654c70ef56365b84ebb5441f68f140` | #4 | exact commit fetched, base is ancestor |
| A3 image classification | `arena/d4d8cd51-machine-learning-project` | `54120e2a73c10b9a1747a8c0034c696daaf2cffc` | `0d7732a229e424a7ccd8fa1136a5c87bbbef4ead` | #1 | exact commit fetched, base is ancestor |
| A4 interactive GUI | `arena/ec9a95ec-machine-learning-project` | `7b85acf3702a44286b694c4a08f2ac9545fa9e3c` | `c7af16a3d43d45c300dbf5708ec19a4ed757f16e` | #2 | exact commit fetched, base is ancestor |

No branch head was substituted. `git cat-file -t` returned `commit` for all four SHAs,
and `git merge-base --is-ancestor deefee66… <sha>` returned true for all four.

### Changed-path scope verification

```text
A1: 26 files  data/regression/**, docs/A1/**, models/regression/**, notebooks/01_*,
              reports/regression/**, src/regression.py, tests/test_regression.py
A2: 36 files  data/classification/**, docs/A2/**, models/classification/**, notebooks/02_*,
              reports/classification/**, src/classification.py, tests/test_classification.py
A3: 11 files  data/images/{.gitignore,README.md}, docs/A3/**, models/images/{.gitignore,README.md},
              notebooks/03_*, reports/images/{.gitignore,README.md}, src/image_classification.py,
              tests/test_image_classification.py
A4: 55 files  app.py, docs/A4/**, static/**, templates/**, tests/test_web{_api,_routes}.py
```

Intersection of the four changed-path sets: **empty**. Each track stayed inside its
contract scope (no cross-track edits, no dataset or model substitution, no changes to
`requirements.txt` at the base).

---

## 3. Integration commits and ancestry

Sequential `--no-ff` merges were used so every source commit is a first-class ancestor
of the integrated candidate:

| # | Commit | Kind | Resulting tree |
| --- | --- | --- | --- |
| 1 | `d783f9092ba5af6c149a1921dac0618e69dbf2d3` | merge A1 `1f01103b…` | `d80fc309e6120a5ca9bcf1c030c97db8b400d2f2` |
| 2 | `9da75e8b30ceb9996633fc5e77e1e574a54bf761` | merge A2 `48088386…` | `331d8c3d9ce1a359d1e5f5bb2598fee5149505fb` |
| 3 | `a66576ed45c2d9e9bf7533621fb59d06032625b2` | merge A3 `54120e2a…` | `28da98a67db03bcc742aeda78e649f1d70c10311` |
| 4 | `37d1ba26b91083004f3df530cb1553aadbb547d0` | merge A4 `7b85acf…` | `0b86fa548b6e901ed48e4d80fee0d894bca2f28b` |

Ancestry verification after the four merges:

```text
$ for c in 1f01103b… 48088386… 54120e2a… 7b85acf3…; do
      git merge-base --is-ancestor $c HEAD && echo YES; done
YES
YES
YES
YES
```

A5 integration commits on top of these are listed in §13.

---

## 4. Unified Python environment

`requirements.txt` at the repository root is the single dependency record for Python
3.11. The four per-track records remain in `docs/A{A1,A2,A3,A4}/requirements.txt` for
history and were not edited.

### Conflict resolutions

| Package | A4 standalone pin | Shared ML pin | Resolved to | Why | Evidence |
| --- | --- | --- | --- | --- | --- |
| Pillow | `13.0.0` | `11.3.0` (A2/A3, constrained by matplotlib, scikit-image, TensorFlow) | **11.3.0** | An A4-only venv happened to resolve the newest Pillow; the shared stack requires the accepted 11.3.0 | all 22 A4 API tests and 12 route tests pass under 11.3.0, including image upload/decode/preview paths |
| pytest | `9.2.0` | `8.4.2` (A1/A2/A3) | **8.4.2** | One test runner for the combined suite; the shared version has the accepted history | the full 211-test suite runs on 8.4.2 |
| Flask stack | Flask 3.1.3, Werkzeug 3.1.9, Jinja2 3.1.6, MarkupSafe 3.0.4, itsdangerous 2.2.0, click 8.5.1, blinker 1.9.0 | — (A4-only) | kept | independent of the ML stack, no shared constraint | `pip check` clean |

`docs/A2/compare_environments.py` and `docs/A2/execute_notebook.py` remain the
authoritative A2 environment-comparison tools; they are untouched.

### Installed environment (executed in Arena)

```text
$ python3 -m venv .venv
$ .venv/bin/python -m pip install --upgrade pip     -> pip 26.3.1
$ .venv/bin/python -m pip install -r requirements.txt
Successfully installed ... (105 distributions)
$ .venv/bin/python -m pip check
No broken requirements found.
```

Verified versions (`importlib.metadata`):

```text
numpy==1.26.4        pandas==2.2.3        scikit-learn==1.6.1  scipy==1.15.3
joblib==1.4.2        matplotlib==3.9.4    seaborn==0.13.2      pytest==8.4.2
nbformat==5.11.1     ipykernel==6.31.0    nbconvert==7.18.0    nbclient==0.10.2
Pillow==11.3.0       scikit-image==0.25.2 tensorflow==2.19.1   keras==3.11.3
Flask==3.1.3         Werkzeug==3.1.9      Jinja2==3.1.6        MarkupSafe==3.0.4
itsdangerous==2.2.0  click==8.5.1         blinker==1.9.0
```

Python: `3.11.2` (Linux x86-64 CPU). TensorFlow runs on CPU; no GPU is required by
this project.

---

## 5. Regression and classification verification (real artifacts)

Artifacts committed and verified: six regression pipelines, six classification
pipelines, `models/regression/metadata.json`, both `metrics.json` / `charts.json` pairs,
EDA and figure PNGs, and `reports/classification/artifact_hashes.json`.

### Artifact hashes

- `reports/classification/artifact_hashes.json` lists 35 files (both data CSVs, license,
  A2 docs, `src/classification.py`, `tests/test_classification.py`, the six fitted
  pipelines, the notebook, all reports and figures).
  `scripts/verify_install.py` recomputes all 35 SHA-256 digests:
  `[ OK ] A2 artifact manifest verified: 35/35 files unchanged`.
- A1 does not publish a hash manifest; its model files are verified by loading them and
  by the regression test suite, and `models/regression/metadata.json` records the
  library versions used to fit them.

### Genuine inference, direct vs HTTP parity

All twelve tabular models were loaded from disk and executed. Example direct call and
HTTP response for the same feature row (Auto MPG sample: 4 cylinders, 97 cu. in.,
52 hp, 2130 lb, 24.6 s, model year 82, origin 2 = Europe):

| Model | Direct `src.regression.predict()` | `POST /api/predict/regression` |
| --- | --- | --- |
| linear | 35.9703 | 35.9703 |
| polynomial | 55.9715 | 55.9715 |
| knn | 36.8100 | 36.8100 |
| tree | 31.8400 | 31.8400 |
| forest | 37.9600 | 37.9600 |
| svr | 42.4902 | 42.4902 |

(Values as printed by `python scripts/verify_install.py`; the API rounds to 4 decimals
and the equivalence is asserted per model in `tests/test_integration.py`.)

Classification sample (bill 39.1 mm, depth 18.7 mm, flipper 181 mm, mass 3750 g) — all
six models return `Adelie` with probabilities summing to 1.0; the API label always
equals the arg-max of the returned probability map, and the map always equals the
direct Python result. A Gentoo-sized row (48 mm / 15 mm / 220 mm / 5200 g) returns
`Gentoo` with a different probability vector, which demonstrates the models are really
being consulted rather than echoed.

### Accepted evaluation results (unchanged, re-read from the committed reports)

- Regression: selected model `svr` (lowest 5-fold CV RMSE on the training split);
  held-out test (n = 80) R² = 0.9272, RMSE = 1.9790, MAE = 1.5780.
- Classification: selected model `knn` (highest mean stratified 5-fold training CV macro
  F1); held-out test has 69 observations; KNN test accuracy 1.0. The report keeps CV,
  validation and held-out test numbers in separate fields, and the UI never presents R²
  as accuracy.

### No retraining, no network

`tests/test_integration.py` asserts, at runtime, that predictions still succeed when
`sklearn.pipeline.Pipeline.fit` raises and when `socket.socket.connect`,
`socket.create_connection`, `urllib.request.urlopen` and `urlretrieve` raise. It also
hashes every tabular model file before and after predictions to prove the checkpoints
are read-only, and statically asserts that no `predict()` implementation references
`fit(`, `urlopen`, `urlretrieve` or `download`, and that `app.py` imports no network
client library.

---

## 6. A3 owner-local evidence and the artifact installer

### CP04 — owner-local training evidence (NOT executed in Arena)

The owner trained on Windows. These are owner-reported results, quoted unchanged, and
were **not** re-executed or re-measured inside Arena:

- Dataset: Oxford-IIIT Pet; train 2 941, validation 736, test 3 668, retained 7 345,
  four excluded images documented in the dataset metadata.
- HOG + KNN: accuracy `0.6720283533260633`, macro F1 `0.49618232232496245`.
- HOG + SVM: accuracy `0.7551799345692476`, macro F1 `0.6976504246654007`.
- MobileNetV2: accuracy `0.9820065430752454`, macro precision `0.9815238608063539`,
  macro recall `0.9771845856253565`, macro F1 `0.9793109247834078`.
- Selected model: `mobilenetv2` by validation macro F1.
- Verified artifact SHA-256:
  - `hog_knn.joblib` `53850ba4c82970125f9a7f6655c28cec938a783ebb1759b0ba56e2b5fbc25e87`
  - `hog_svm.joblib` `664677f9fafcf5b0edd4229d7bd6c190ed8d32aef95a4239e706c5d99811b18a`
  - `mobilenetv2.keras` `e0e7611a6010a54867e12018386ccf4076dc0ec4a4eea6d953415674837e7016`
- Handoff ZIP: `A3-Verified-Handoff.zip`, 198 151 566 bytes, 14 entries, SHA-256
  `08da343c0dca2b0a2a2d092c7ba18f8eb5111698c80156b71890456815fb952b`.
- The owner also reported: official dataset extraction and verification, all three models
  trained, validation-based selection, evaluation on 3 668 held-out images, saved-model
  hash verification, all 15 notebook code cells executed, hashes still identical after
  notebook execution, and ZIP integrity verified locally.

**The ZIP is not available inside Arena, and no image training was repeated here.** The
A3 branch in this repository therefore still contains only code, notebooks and ignores —
no `.keras`/`.joblib` image binaries and no image reports. `src/image_classification.py`
was not modified by A5, so its source digest still participates in the owner's
checkpoint verification.

### CP04 — installer implemented and tested

`scripts/install_image_artifacts.py` (Windows-compatible, standard library only):

1. Takes the local ZIP path as a command-line argument (`--repo-root`, `--force`,
   `--list`, `--dry-run` also supported).
2. Verifies exact size and SHA-256 of the archive.
3. Verifies ZIP integrity (CRC) before reading members.
4. Rejects traversal (`..`), absolute paths, drive letters, backslashes, symlinks,
   encrypted members, case-insensitive duplicates, and any member outside the declared
   destination policy (three pinned model paths, `reports/images/*.json|png|md|txt`,
   `notebooks/03_Image_Classification.ipynb`, root metadata files). **Superseded by
   §R2.1 (D01):** the production handoff also carries three `.checkpoint.json` metadata
   files, which are now required, digest-validated members of the fourteen-member layout.
5. Requires and verifies `SOURCE_COMMIT.txt` against `54120e2a…`.
6. Validates all three model SHA-256 digests in a private staging directory **before**
   any file reaches the repository.
7. Copies atomically (temp file + `os.replace`).
8. Installs checkpoints, reports and the executed notebook; never trains.
9. Refuses to overwrite a differing file without `--force`; identical files are skipped,
   so repeated runs are safe.
10. Re-hashes every installed file and prints a full installation receipt, including a
    reminder that the metrics are owner-local and not a guarantee.

Verification executed in Arena: `tests/test_install_image_artifacts.py` — **36 passed**.
Coverage includes a valid synthetic install, idempotent re-run, dry run, size/hash
tampering, corrupted ZIP, six unsafe path shapes, duplicate and case-insensitive
duplicate members, symlink member, five unexpected-member shapes, missing required
member, member-count mismatch, missing/wrong `SOURCE_COMMIT.txt`, non-silent overwrite
protection, `--force`, directory-at-file-path, bad report structure, CLI exit codes,
`--list`, optional top-level folder stripping, and a check that the pinned owner
identity constants are exactly as reported.

**A3_ACTUAL_ARENA_ARTIFACT_INSTALLATION = NOT PERFORMED** — the owner ZIP is unavailable
in this sandbox. Only explicitly synthetic fixtures were installed, in pytest temporary
directories. The real installation remains an owner-local step (§10).

### Making the local Oxford dataset available without re-downloading

Documented in `README.md` §8:

- Prediction only needs the three models + reports from the ZIP; the raw images are
  needed only for gallery thumbnails and retraining.
- Reuse existing extraction:
  `robocopy "D:\old\data\images\extracted" "…\data\images\extracted" /E` plus
  `copy "D:\old\data\images\extraction_manifest.json" "data\images\"`, or save ~800 MB
  with `mklink /J "…\data\images\extracted" "D:\old\data\images\extracted"`.
- `python -m src.image_classification verify` re-validates the extraction against
  `extraction_manifest.json` and reuses it when hashes match.
- Official archives can be dropped into `data\images\raw\` and are used with no download.
- Missing gallery images degrade gracefully (empty state), not an error.

---

## 7. GUI integration results

The polished A4 interface was kept as-is (no static dashboard rewrite). Verified content
and behaviour:

| Requirement | Status | Evidence |
| --- | --- | --- |
| Seven pages (Home, Regression, Classification, Image Lab, Comparison, Dataset Explorer, About) | PASS | 7 httptest + 7 live-HTTP requests, all `200` with real markup |
| Fifteen model IDs | PASS | `/api/metadata` returns 6 + 6 + 3 = 15 ids; asserted |
| Genuine single-model prediction | PASS | 12 models direct-vs-HTTP parity asserted |
| Genuine multi-model comparison | PASS | Comparison page compares per-task models from real `metrics.json`; image cards driven by `/api/predict/images` |
| Interactive numeric inputs + validation | PASS | 400 responses for missing/typed-wrong/unknown-model payloads |
| Image upload + preview | PASS (server side) | multipart decode, EXIF transpose, RGB conversion, 8 MB / 16–8000 px limits; preview is client-side `URL.createObjectURL` |
| Cat/Dog predictions | PARTIAL — code path proven with synthetic fixture | real weights absent; `tests/test_integration.py` drives the real Flask→`src.image_classification.predict` path with a synthetic HOG+KNN model and a synthetic `.keras` model |
| Confidence bars only for genuine probabilities | PASS | bars render only from returned `probabilities`; `N/A`/`—` otherwise; asserted on real classification output and on the synthetic image fixture |
| Dataset filtering | PASS | `filter_col`/`filter_val` (e.g. Gentoo) reduces 344 → 119 rows, returned rows all Gentoo |
| Scatter, histogram, box plots, correlation | PASS | `/api/dataset/<task>` returns histogram edges/counts, per-feature distributions, correlation cells, grouped boxplot stats |
| Actual-vs-predicted and residual plots | PASS | `charts.json` has `actual_vs_predicted` and `residuals` for all six regression models |
| Confusion matrices + model/metric selectors | PASS | 3×3 matrices for all six classifiers, labels in report order; JS adapters select model/metric |
| Chart zoom, reset, tooltips, export | PASS (bundle + adapters) | `chartjs-plugin-zoom` + Hammer local, reset handled in `charts.js`, PNG export via canvas download; adapter behaviour covered by the Node test |
| MobileNetV2 learning curves | PASS (schema path) | `learning_curves.mobilenetv2` epoch records `epoch/train_accuracy/val_accuracy/train_loss/val_loss` normalised by `normalizeLearningCurves` (Node test) and passed through by `/api/charts/images` (A3-schema passthrough test) |
| Dark/light mode | PASS | `data-theme` attribute + `themeToggleBtn`, persisted client-side |
| Motion + reduced motion | PASS | CSS transitions in `base.css`/`components.css`/`tokens.css`; `@media (prefers-reduced-motion: reduce)` block disables animations |
| Responsive layouts | PASS (CSS review) | fluid grid/`clamp()` tokens across `tokens.css`/`pages.css` |
| Offline chart assets | PASS | `static/vendor/` Chart.js, zoom, boxplot, matrix, Hammer + fonts and licenses; no template references any CDN (asserted) |
| Loading / empty / error / unavailable states | PASS | `renderEmptyState`, skeleton loaders, explicit `not_ready`/`invalid_artifact` messaging |
| A3 chart schemas (`confusion_matrices`, `class_distribution`, `breed_distribution`, `image_dimension_statistics`, `learning_curves`, `tuning_comparison`, `gallery`, `prediction_examples`) | PASS | synthetic A3-schema reports pass through unchanged; explorer maps class counts, breed counts, gallery items and filters |
| Model readiness from required artifacts | PASS | readiness counts real model files per model id (`hog_knn` vs `knn` token boundary respected); reports alone never yield `verified_ready`; verified only after a genuine successful prediction |
| CV vs validation vs test separation | PASS | overview cards label partition/protocol; tuning comparisons are rejected by the JS guard when partitions or protocols differ |
| No fabricated metrics when image artifacts are absent | PASS | Image Lab and Comparison show "not ready"/waiting states; `/api/metrics/images` returns `ready: false`, `models: []` |
| No machine-specific absolute paths | PASS | static assertion over `app.py` and `src/*.py` |

Live HTTP smoke test in Arena (Flask dev server on `0.0.0.0:8000`, `curl`):

```text
/              200  17648 B      /regression    200  27353 B
/classification 200  23983 B     /images        200  20597 B
/comparison    200  29574 B       /explorer     200  31334 B
/about         200  18193 B
/static/vendor/chart.umd.js 200  206670 B   /static/assets/samples/demo-cat-1.jpg 200 29916 B
POST /api/predict/regression    {"status":"ok","model_id":"svr","prediction":42.4902,"unit":"MPG"}
POST /api/predict/classification {"status":"ok","model_id":"knn","prediction":"Gentoo",
                                  "probabilities":{"Adelie":0.0,"Chinstrap":0.0,"Gentoo":1.0}}
POST /api/predict/images (model_id=mobilenetv2, demo-cat-1.jpg)
       503 {"status":"not_ready","code":"model_not_ready",
            "image_meta":{"width":640,"height":480,"format":"JPEG","mode_converted":"RGB"}}
GET /api/status after those calls:
       regression artifacts_present 1/6 · classification artifacts_present 1/6 ·
       images not_ready 0/3
```

---

## 8. Combined test results (actually executed in Arena)

Command: `.venv/bin/python -m pytest tests -q`

```text
211 passed, 16 warnings in 23.52s
```

Per file:

| File | Tests | Result |
| --- | --- | --- |
| `tests/test_regression.py` | 15 | passed |
| `tests/test_classification.py` | 51 | passed |
| `tests/test_image_classification.py` | 18 | passed |
| `tests/test_web_api.py` | 22 | passed |
| `tests/test_web_routes.py` | 12 | passed |
| `tests/test_integration.py` (A5, new) | 57 | passed |
| `tests/test_install_image_artifacts.py` (A5, new) | 36 | passed |

`tests/test_integration.py` adds, on top of the track suites:

- direct-vs-HTTP parity for all six regression and all six classification models;
- probability map validity (labels, order, sum = 1, arg-max = label) and sensitivity to
  input changes;
- report schema and accepted-result checks (R²/RMSE for SVR, 69-row classification test
  partition, CV-based selection basis, 3×3 confusion matrices);
- A2 artifact-hash manifest verification (35/35);
- real CSV explorer checks (398 / 344 rows, filtering, histogram, correlation, grouped
  box plot);
- all fifteen model ids and all seven pages, offline assets, demo samples;
- honest image-track not-ready behaviour with real state, plus upload validation;
- synthetic-fixture end-to-end image prediction through Flask and the real A3 code;
- synthetic A3 report-schema passthrough, gallery/class-count mapping, and readiness
  accounting (reports alone ⇒ not ready; placeholder model files ⇒ artifacts present);
- corrupt/empty artifact handling;
- runtime guards for "no `fit()` at inference", "no network at inference", read-only
  checkpoints and repository-relative paths;
- Node.js syntax check of all shipped JS and a no-CDN template assertion.

Integration change to an accepted test, with rationale: the A4 test
`test_web_api.py::test_missing_models_return_503_not_ready` assumed no predictor module
existed anywhere (true on the A4 branch alone). On the integrated branch the real A1/A2
modules exist, so the test now simulates the missing-module condition by patching the
lazy loader. The genuine artifacts-absent scenario for the image track is asserted
against the real repository state in `tests/test_integration.py`. No assertion was
weakened: both the 503 branch and the real-artifact branch are covered.

---

## 9. Browser verification status

**BROWSER_ACCEPTANCE = NOT EXECUTED (blocked in this sandbox).**

Attempted evidence and the exact blockers:

```text
$ which chromium chromium-browser google-chrome firefox msedge
(none found)
$ apt-get install -s chromium
E: Unable to locate package chromium
$ curl -sSI https://cdn.playwright.dev
curl: (35) OpenSSL SSL_connect: SSL_ERROR_SYSCALL
$ curl -sSI https://storage.googleapis.com
curl: (35) OpenSSL SSL_connect: SSL_ERROR_SYSCALL
```

So no browser binary is installed, no browser is available from the package manager, and
browser-binary downloads are blocked by the sandbox egress policy (TLS reset even though
TCP connects). No browser test is claimed as passing.

Substitute evidence actually obtained: (a) all seven pages and every static asset served
over real HTTP by the running Flask server; (b) every shipped JavaScript file
syntax-checked with Node 22; (c) the chart/learning-curve/tuning adapters executed in a
real JS engine with assertions; (d) templates asserted to contain no CDN references.

### Reproducible Windows browser acceptance procedure

1. `scripts\setup_windows.bat`
2. `python scripts\install_image_artifacts.py C:\downloads\A3-Verified-Handoff.zip`
3. `scripts\start_app.bat`, then open <http://127.0.0.1:5000>
4. Home: three task cards, readiness badges, no invented metrics.
5. Regression: pick `svr`, submit the default row, expect ≈ 42.49 MPG; change `weight`
   to 4000 and confirm the prediction drops; check the validation message for a blank
   field; confirm the actual-vs-predicted and residual charts render, tooltips show
   units, zoom with the wheel, reset, and export a PNG.
6. Classification: pick `knn`, use the Gentoo row (48 / 15 / 220 / 5200) → Expect
   `Gentoo` with confidence bars summing to 100 %; switch to `naive_bayes` and confirm
   bars change.
7. Image Lab: upload `static\assets\samples\demo-dog-1.jpg`, preview appears, run
   `mobilenetv2` → `Dog` with confidence bars; run "compare all three" and confirm the
   three cards show the three models' own outputs; upload a `.txt` file renamed to `.jpg`
   and confirm the error state.
8. Model Comparison: switch task tabs; confirmation that image learning curves render
   the five series (`train/val accuracy`, `train/val loss`, epoch axis) and that tuning
   deltas are CV-only (no CV-vs-test comparison offered).
9. Dataset Explorer: filter penguins by `species = Gentoo`, change the feature selector,
   confirm histogram/scatter/box plot redraw, and check the image tab shows class and
   breed counts with gallery thumbnails (or the empty state if images are absent).
10. About: methodology text, licenses, limitations.
11. Toggle dark/light, resize to a phone width, and enable OS "reduce motion" — layout
    must stay usable and animations must stop.
12. Open DevTools console: no errors, and the Network tab shows only `127.0.0.1`
    requests (no external hosts).

Record screenshots plus the DevTools console output with the acceptance result.

---

## 10. Remaining owner-local acceptance steps

1. Install the real handoff ZIP with `scripts\install_image_artifacts.py` and confirm the
   printed receipt (three model hashes, `test_count`, `best_model_id`).
2. Run `python scripts\verify_install.py` → expect the image section to become `[ OK ]`
   for all three hashes and both reports.
3. Run `scripts\verify_windows.bat` on Windows (full suite + verification) and archive the
   log.
4. Perform the browser acceptance procedure in §9 and record screenshots/console output.
5. Confirm the installed `reports/images/artifact_sha256.json` matches the owner's
   recorded hashes, and that `metrics.json` still reports the owner-local numbers.
6. Decide on the dataset distribution: keep raw images out of Git, submit them (with
   license notices) through the approved channel, or reuse a local extraction (§6).
7. Owner review of this branch, then (and only then) a merge decision for
   `central/integration`.

---

## 11. Unresolved issues

- A3 artifacts and image reports are absent in Git by design; Image Lab prediction is
  therefore not demonstrable inside Arena without the owner ZIP.
- The real Oxford dataset is not in Arena, so the dataset-derived gallery and the
  learning-curve charts cannot be rendered from real A3 reports here; only the schema
  path and the synthetic fixtures are verified.
- Browser-level acceptance (DOM behaviour, real Chart.js rendering, zoom/export clicks)
  is unverified in this sandbox — see §9.
- The classification task reaches 1.0 test accuracy on 69 rows; this is a property of a
  very separable dataset and must not be presented as a generalisation claim.
- `A3-Verified-Handoff.zip` internal entry names could not be inspected here. The
  installer enforces a documented destination policy and fails closed on anything
  unexpected; if the owner's archive contains a member outside that policy the installer
  will refuse and name it (use `--list` first to audit). This is intentional, not a bug.
- Optional production WSGI servers (waitress/gunicorn) are documented but not part of the
  pinned requirements; the development server is what this project runs locally.

---

## 12. Exact local setup and run instructions

```cmd
REM 1. clone and enter the repository
git clone https://github.com/abdelrahmanmohamedhafez7-droid/Machine_Learning_Project.git
cd Machine_Learning_Project
git checkout arena/afc806eb-machine-learning-project

REM 2. environment (Python 3.11 64-bit)
scripts\setup_windows.bat
REM   equivalent manual steps:
REM   py -3.11 -m venv .venv
REM   call .venv\Scripts\activate.bat
REM   python -m pip install --upgrade pip
REM   python -m pip install -r requirements.txt
REM   python -m pip check

REM 3. verify the committed tabular artifacts
python scripts\verify_install.py

REM 4. install the owner-local image handoff (only if you have the ZIP)
python scripts\install_image_artifacts.py --list C:\downloads\A3-Verified-Handoff.zip
python scripts\install_image_artifacts.py C:\downloads\A3-Verified-Handoff.zip
python scripts\verify_install.py

REM 5. tests
scripts\verify_windows.bat
REM   equivalent: python -m pytest tests -q  (and)  python scripts\verify_install.py

REM 6. run the application (no training, no downloads)
scripts\start_app.bat
REM   equivalent: python app.py
REM   browse http://127.0.0.1:5000

REM 7. optional: reuse an existing local dataset instead of downloading
REM   robocopy "D:\old\data\images\extracted" "data\images\extracted" /E
REM   copy "D:\old\data\images\extraction_manifest.json" "data\images\"
REM   python -m src.image_classification verify
```

Reproducing the models from scratch (only if deliberately retraining; this replaces the
committed checkpoints and is not required to run the application):

```cmd
python -m src.regression train          REM A1: retrains + rewrites reports/regression
python -m src.classification train      REM A2: retrains + rewrites reports/classification
python -m src.image_classification download
python -m src.image_classification verify
python -m src.image_classification train
python -m src.image_classification verify-models
```

---

## 13. Publication record

- Integration merge commits: `d783f90`, `9da75e8`, `a66576e`, `37d1ba2` (§3).
- A5 commit and tree identities: recorded in the "Publication record (final)" section
  appended below by the publication commit, so that this document never states a commit
  hash that it cannot itself contain. They are also echoed in the final response and can
  be re-read at any time with `git rev-parse HEAD HEAD^{tree}`.
- The A5-added or A5-modified paths are:
  `requirements.txt`, `README.md`, `scripts/install_image_artifacts.py`,
  `scripts/verify_install.py`, `scripts/setup_windows.bat`, `scripts/start_app.bat`,
  `scripts/verify_windows.bat`, `tests/test_integration.py`,
  `tests/test_install_image_artifacts.py`, `tests/test_web_api.py` (one integration fix),
  `docs/A5/HANDOFF.md`.
- Protected refs (`main`, `central/integration`) were never written to; nothing was
  merged into them and no existing PR was merged.

---

## 14. Publication record (final)

Appended by the publication commit so that the identities below are read from `git`
rather than asserted by hand.

| Item | Value |
| --- | --- |
| A5 integration/content commit | `24ae714966628b5f62bc2c68e1c9b3612540f733` (tree `f315d0f024e4a5f4cdb44eeecf514b4a9e43cf92`) |
| Base / protected refs | `main` = `central/integration` = `deefee66731b6261150770f6f8c74a421268a250` (unchanged) |
| Executed branch | `arena/afc806eb-machine-learning-project` |
| Draft PR target | `central/integration` (draft; not merged) |
| Worktree | clean before the publication commit; no untracked artifacts |

The content commit above contains every integration file listed in §13 plus the
integration merges from §3, and the combined suite reported 211 passed at that point.
The commit that publishes this section is one commit later and changes only this
document; its SHA and tree are reported in the final response and are the branch's
published HEAD.

Final disposition: the integrated candidate is published and awaits owner-local
acceptance (real handoff ZIP installation, Windows test run and browser acceptance).
No deployment, merge or project-level acceptance is claimed.

---

# A5-R2 — Bounded local installation acceptance corrections

Central review accepted the source integration but identified three installation
defects found by independent inspection and reproduction. All three are corrected on the
same execution branch and draft PR #5. No model was retrained, no model binary, metric or
dependency changed, and `src/image_classification.py` was not touched.

## R2.0 Entry identity

| Item | Value |
| --- | --- |
| Entry HEAD | `45c27b860aa47fa58684d756a53381230cb6d09b` (verified) |
| Entry tree | `22f27d97927155e7ef7a43f677b1820ab96aacc5` (verified) |
| Branch | `arena/afc806eb-machine-learning-project`, clean worktree |
| Protected refs | `main` = `central/integration` = `deefee667…` (unchanged throughout) |

## R2.1 D01 — the fourteen-member production archive is now accepted

**Reproduced defect.** The destination policy accepted the three model binaries but
raised `InstallError: Unexpected archive member 'models/images/hog_knn.checkpoint.json'`,
so the real owner archive could not be installed at all.

**Correction.** `scripts/install_image_artifacts.py` now models the actual handoff:

- `REQUIRED_MEMBERS` lists the thirteen installed members (three models, three
  checkpoints, six reports, the notebook); `SOURCE_COMMIT.txt` remains the fourteenth,
  required member.
- `EXPECTED.checkpoints` maps each checkpoint metadata file to its model file and
  `_destination_for()` accepts exactly those six paths under `models/images/` — any other
  member there is still rejected (`Unexpected model member`).
- New staged validations run **before any copy**:
  - `validate_staged_checkpoints()` — each checkpoint must be a JSON object whose
    `sha256` equals its own model file's digest, with a non-empty `fingerprint`, plus
    `tuning` (non-empty list) and `best_parameters` (object) for the classical models or
    `learning_curves` (list) for MobileNetV2 — exactly the keys `_checkpoint()` writes and
    `_restore()` reads;
  - `validate_staged_report_manifest()` — `reports/images/artifact_sha256.json` must list
    exactly the three model filenames and its values must equal both the pinned digests
    and the archive's own model digests;
  - `validate_staged_reports()` — every report JSON parses and `gallery.png` starts with
    the PNG signature.
- The production identity is unchanged and still enforced: archive size `198151566`,
  archive SHA-256 `08da343c…fb952b`, source commit `54120e2a…`, member count 14, and the
  three pinned model digests.

**Regression fixture.** `tests/test_install_image_artifacts.py` now builds the **exact
fourteen entry names**, including `dataset.json`, `evaluation.json`, `gallery.png` and the
three checkpoints. `test_d01_old_policy_rejection_is_reproduced_and_now_accepted()`
re-implements the old binary-only rule, shows it raising the reported
`Unexpected archive member` error for `models/images/hog_knn.checkpoint.json`, and then
shows `check_members()` and `install()` accepting it. Additional D01 tests cover a
checkpoint digest mismatch, missing `sha256`/`fingerprint`, empty classical `tuning`,
missing MobileNetV2 `learning_curves`, a missing checkpoint member, an unknown extra
`checkpoint.json`, a manifest with only two models, and a manifest digest that disagrees
with the pinned value.

## R2.2 D02 — the executed notebook safely replaces the source notebook

**Defect.** A clean checkout ships the unexecuted
`notebooks/03_Image_Classification.ipynb`; the archive ships the executed file at the same
path, and the default installation refused the conflict (or forced a broad `--force`).

**Correction** (narrow and verified, in the installer only):

1. The accepted source notebook identity is pinned as constants:
   `ACCEPTED_SOURCE_NOTEBOOK_SHA256` (whole file,
   `3bf6e252…f98617`) and `ACCEPTED_SOURCE_NOTEBOOK_SIGNATURE`
   (`c8e37729…3c9a`, a digest of cell types + cell sources in order, which ignores
   outputs, execution counts and normal execution metadata). A test asserts both still
   match the committed notebook.
2. `validate_staged_notebook()` validates the incoming notebook **before copying**:
   nbformat 4, exactly 15 code cells, signature equal to the accepted source, every code
   cell with an integer `execution_count`, and no `output_type: "error"` outputs.
3. Replacement is allowed only for that one destination and only when the existing file
   is the accepted source notebook or an executed copy of it (signature match). The
   original is copied to `notebooks/.notebook-backups/<name>.<UTC stamp>.<sha8>.ipynb`
   (git-ignored) before the atomic replace; it also remains in Git history.
4. A locally edited notebook stops the run with a message naming the file; only the
   explicit `--replace-notebook` flag allows replacing it (and then the local version is
   backed up first). `--force` is **not** required for a clean accepted checkout.
5. Every other conflicting file keeps the previous behaviour: refuse unless `--force`.
6. Repeated installation with the executed notebook already in place is a no-op.

**Tests.** `test_d02_clean_checkout_notebook_is_replaced_and_preserved`,
`test_d02_install_into_a_checkout_without_a_notebook`,
`test_d02_repeated_installation_keeps_the_executed_notebook`,
`test_d02_locally_modified_notebook_is_refused_without_authorization`,
`test_d02_authorized_replacement_of_a_modified_notebook`,
`test_d02_incoming_notebook_with_modified_code_is_refused`,
`test_d02_incoming_notebook_with_unexecuted_cell_is_refused` (three cell positions),
`test_d02_incoming_notebook_with_error_output_is_refused`,
`test_d02_incoming_notebook_with_wrong_cell_count_is_refused`,
`test_d02_unrelated_other_conflicts_still_require_force`, and the CLI flag test.

**Demonstrated end to end** (synthetic fourteen-member archive, temporary checkout, real
accepted source notebook seeded at the destination):

```text
=== DEMO RUN 1 (clean checkout, original notebook present) ===
A3 IMAGE ARTIFACT INSTALLATION RECEIPT
Installed files:
  + models/images/hog_knn.joblib / hog_knn.checkpoint.json
  + models/images/hog_svm.joblib / hog_svm.checkpoint.json
  + models/images/mobilenetv2.keras / mobilenetv2.checkpoint.json
  + reports/images/{artifact_sha256,charts,dataset,evaluation,metrics}.json + gallery.png
  + notebooks/03_Image_Classification.ipynb
Verified model hashes:           OK x3
Verified checkpoint metadata:    OK x3 (fingerprint recorded)
Verified artifact_sha256.json against pinned model digests.
Notebook          : 15 code cells executed, source cells match the accepted notebook
                    (replace_source_notebook)
report test_count : 17   best model: mobilenetv2
exit code run 1 = 0
=== DEMO RUN 2 (repeat) ===
Already identical (skipped): all 13 files, notebook included
exit code run 2 = 0
backup: notebooks/.notebook-backups/03_Image_Classification.<stamp>.3bf6e252.ipynb
        (byte-identical to the original source notebook)
```

## R2.3 D03 — tests now pass in both installation states

**Defect.** `test_image_artifacts_are_absent_so_the_task_stays_not_ready` and
`test_image_prediction_without_artifacts_is_not_ready` (three parameters) asserted that
the **real** checkout has no image artifacts, so they would fail for a healthy
application after the owner installs the handoff.

**Correction.**

- Both scenarios now run against isolated temporary roots
  (`test_isolated_image_task_is_not_ready_without_artifacts`,
  `test_isolated_image_prediction_without_artifacts_is_not_ready`) with
  `src.image_classification.MODELS` monkeypatched to an empty directory. All negative
  assertions are preserved: `not_ready`, `artifact_ready_count == 0`, `predictor_ready`
  false, missing model list, `metrics`/`charts` not ready, `503` with no
  `prediction`/`probabilities`, and RGB upload metadata.
- `test_repository_image_readiness_matches_artifact_presence` replaces the old
  absence-only assumption and passes in STATE_A, STATE_B and a half-installed checkout.
- STATE_B acceptance tests were added and are gated by the `owner_image_artifacts`
  fixture, which **skips with the concrete missing items** while the handoff is absent:
  pinned model hashes, checkpoint metadata, the report manifest, loading all three
  models, predictions on the two committed demo samples, HTTP-vs-direct parity with
  probability equality, report schemas plus readiness, gallery/class counts, and a
  no-`fit()`/no-network/hashes-unchanged guard.
- Review of remaining tests found one more real-state assumption in track A4:
  `tests/test_web_routes.py::test_not_ready_baseline_shows_no_fake_metrics` asserted
  `"0/3"` and `"Not ready"` on the real checkout. It now runs against an isolated empty
  root (same assertions), and a new
  `test_home_page_reflects_real_artifact_state` asserts the rendered readiness labels and
  `artifact_ready_count/model_count` match `/api/status` in every state, while keeping the
  "no fabricated accuracy" assertion. No assertion was deleted or weakened.
- Validation of both states in Arena: the full suite was executed
  (a) against the real checkout (STATE_A) and (b) with placeholder files created at
  exactly the production image paths plus A3-shaped reports (a STATE_B-shaped checkout,
  without the real weights). Both runs passed; the five real-image acceptance tests
  correctly skipped in (b) because placeholder digests cannot match the pinned ones, and
  the STATE_A/STATE_B gate was unit-tested in both directions
  (`test_image_state_gate_detects_missing_and_installed_artifacts`). The placeholders were
  deleted afterwards; `models/images/` and `reports/images/` contain only README.md.

## R2.4 Verification scripts and documentation

`scripts/verify_install.py`:

- image readiness now includes artifact identity (three pinned SHA-256 digests), the three
  checkpoint metadata files (digest correspondence + required keys), the required reports
  (`metrics`, `charts` with the eight chart groups and MobileNetV2 curve fields, `dataset`,
  `evaluation`, `gallery.png` PNG signature, `artifact_sha256.json` equality with pinned
  digests) and the executed notebook (15 code cells, all executed, sources unchanged);
- prints `Models ready: 12/15` on a clean checkout and `15/15` when the handoff verifies;
- adds `--strict`, the owner-local acceptance mode, which turns any missing or invalid
  image artifact into a failure and exits non-zero.

Observed in Arena on the clean checkout:

```text
$ python scripts\verify_install.py                  -> exit 0, "Models ready      : 12/15", image items [WAIT]
$ python scripts/verify_install.py --strict -> exit 1, "[FAIL] STRICT MODE: the owner-local A3 image artifacts are not installed."
```

`tests/test_verify_install.py` (7 tests) exercises the same logic against a synthetic
installed handoff, including a tampered model, an unexecuted notebook and missing
learning curves.

## R2.5 Corrected owner-local sequence (example paths, not application defaults)

```cmd
cd /d C:\path\to\Machine_Learning_Project
scripts\setup_windows.bat

REM 1) audit, then install the fourteen-member handoff
python scripts\install_image_artifacts.py --list E:\ML-Studio-Local\A3-Verified-Handoff.zip
python scripts\install_image_artifacts.py E:\ML-Studio-Local\A3-Verified-Handoff.zip

REM 2) owner acceptance (fails unless all fifteen models verify)
python scripts\verify_install.py --strict

REM 3) full suite + self-check
scripts\verify_windows.bat

REM 4) reuse the existing extraction, no re-download
robocopy "E:\ML-Studio-Local\A3-Training\data\images\extracted" "data\images\extracted" /E
copy "E:\ML-Studio-Local\A3-Training\data\images\extraction_manifest.json" "data\images\"
python -m src.image_classification verify

REM 5) run
scripts\start_app.bat
```

Gallery thumbnails resolve because the app maps report paths (`data/images/extracted/...`)
relative to the repository root and accepts both separators; place the dataset inside
`data\images\extracted` (copy or `mklink /J`) rather than leaving it on another drive with
absolute paths.

## R2.6 Results

| Check | Result |
| --- | --- |
| Combined suite (STATE_A, clean checkout) | **250 passed, 5 skipped** |
| Combined suite (STATE_B-shaped placeholder checkout) | **243 passed, 5 skipped** |
| Installer tests | 65 passed |
| Exact fourteen-member fixture | built and installed in tests + CLI demonstration |
| Idempotence | second run copies nothing; executed notebook preserved; no extra backup |
| `verify_install.py` / `--strict` | 12/15 + exit 0 / exit 1 as designed |
| `src/image_classification.py` | unchanged (digest still participates in checkpoint verification) |
| Model binaries / metrics | unchanged (12 tabular checkpoints and all reports byte-identical; A2 manifest 35/35) |
| Owner ZIP installation | **still pending** — the ZIP is not available inside Arena |

Outstanding for the owner: install the real fourteen-member ZIP on Windows, confirm the
receipt (three model hashes + three checkpoints + notebook replacement), run
`verify_install.py --strict` for 15/15, run `scripts\verify_windows.bat`, and complete the
browser acceptance procedure in §9.

---

# A5-R3 — Final browser findings and Windows acceptance corrections

## R3.0 Entry identity

| Item | Value |
| --- | --- |
| Repository | `abdelrahmanmohamedhafez7-droid/Machine_Learning_Project` |
| Execution branch | `arena/afc806eb-machine-learning-project` |
| Entry commit | `e8be84f8488cc0788b46b04f97b9ad2df864b0f0` |
| Entry tree | `10249049256ed9b39807731c4ccff3dd4accce28` |
| Draft PR | #5, base `central/integration` |
| Protected refs | `origin/main` = `origin/central/integration` = `deefee667…` (unchanged) |

## R3.1 Owner-local evidence received (not re-executed in Arena)

The owner installed the verified A3 ZIP on Windows with Python 3.11.9 and reported:
`verify_install.py --strict` 15/15, all three image model hashes verified, all 15 notebook
code cells executed, the five real image integration tests passing, and a combined suite of
**255 passed, 0 failed, 0 skipped** after four local test corrections. All seven pages,
all fifteen model predictions, real regression/classification/image predictions, and both
themes worked in the browser. Arena cannot reproduce those five real-artifact tests: the ZIP
is unavailable here. The four test corrections they required are now part of this branch.

## R3.2 The four state-dependent test corrections (CP01)

A clean checkout holds the *unexecuted* A3 notebook and no image weights; the owner's
installed checkout holds the *executed* notebook and real weights. Four tests had baked in
the clean-checkout assumption, so they failed only after a successful installation.

| File | Correction |
| --- | --- |
| `tests/test_integration.py::test_real_image_http_matches_direct_inference` | Compare probabilities with `pytest.approx(..., abs=1e-6, rel=0)`; the API deliberately rounds probabilities to six decimals (`app.py::_validate_probabilities`). |
| `tests/test_image_classification.py::test_notebook_sections_and_schema` | Compares the working-tree notebook against the immutable A3 notebook (cell types, sources, order). Requires 15 code cells and either a consistently unexecuted notebook or a fully executed one with no error outputs. |
| `tests/test_install_image_artifacts.py::test_accepted_source_notebook_constants_match_the_repository` | Reads the reference notebook with `git show 54120e2a…:notebooks/03_Image_Classification.ipynb` instead of the working tree, and additionally asserts the working-tree copy is still the accepted source or its installed executed copy. |
| `tests/test_verify_install.py::test_pinned_constants_are_not_synthetic` | Inspects the immutable A3 notebook (written to a temporary file) for the "was not executed" rejection, so the assertion holds in both states. |

The shared reference helper is `tests/notebook_reference.py`; it reads the notebook from Git
and skips with an explicit message only if the A3 commit is missing from the clone. No test
was deleted, skipped or weakened to obtain a green run.

## R3.3 Chart adapters against the real report schemas (CP02–CP04)

| Track | Actual schema | Correction |
| --- | --- | --- |
| A1 | `charts.json.tuning_comparison` is a **list** of flat records (`before_mae`, `after_mae`, …, `unit`, `tuned`, `best_params`) | The adapter renders `before_<metric>`/`after_<metric>` and only claims the training-CV partition after the values match `metrics.json` `baseline_cv_metrics`/`cv_metrics` within 1e-3. Protocol label is built from `cv_folds`/`random_state` ("5-fold cross-validation, seed 42"). A boolean `tuned` flag is no longer mistaken for a score payload (that bug hid five of the six rows). |
| A2 | `charts.json.tuning_comparison` is an **object keyed by model id** with `before`/`after` metric dictionaries, `partition`, `protocol`, `seed` | The adapter expands the mapping into records, so all four displayed metrics (accuracy, macro precision, macro recall, macro F1) render baseline vs. tuned with the declared "stratified 5-fold cross-validation" protocol. |
| A3 | `charts.json.tuning_comparison[model]` is a **list of candidate records** (`parameters`, `mean_cv_f1_macro`, `std_cv_f1_macro`) | Rendered as a horizontal candidate chart labelled "Tuning Candidates (Training CV)". No before/after pair is invented, MobileNetV2 (untuned) is absent, and selecting another metric explains that only macro F1 is supplied. |

Scope wording is explicit: the tuning card's badge shows the partition and protocol, the
subtitle ends with "These are training-partition tuning scores, not held-out test results"
whenever the partition is not the test split, and the CV-vs-test guard still suppresses any
mixed comparison.

The `images` default metric changed from `accuracy` to `f1_macro` because A3 selects its
model on validation macro F1 and its candidate records only carry macro F1.

Learning curves: A1/A2 supply no epoch history, so `#compLearningSection` is hidden instead
of showing an empty card. A3 still renders all 11 measured epoch records for train/val
accuracy and loss. Classification confusion-matrix cards were widened
(`minmax(360px, 1fr)`, `min-width: 0`, non-wrapping row headers) so three-class row labels
("Chinstrap") are no longer clipped on desktop.

## R3.4 Oxford Dataset Explorer (CP05)

`reports/images/dataset.json` is now read as a first-class artifact:

* `retained_counts` → Training / Validation / Testing rows, **Total retained**, and the
  header "Total Dataset Images" (7 345 for the owner's run — never hardcoded).
* `official_annotation_counts` → labelled separately (their `trainval`/`test` names are not
  model partitions).
* `exclusions` → count, per-reason breakdown, and the first five excluded names.
* `class_distribution` / `breed_distribution` → per-split maps with an interactive scope
  selector ("All retained", Training, Validation, Testing); the Cat/Dog chart states its
  scope in the subtitle instead of silently showing training counts.
* `dimensions` → per-split width/height min/median/max table.
* `breed_distribution` → top-20 breed IDs labelled "Breed #id" with a note that the A3
  reports do not record verified breed names.
* `charts.json` → `gallery` and `prediction_examples[model]` feed the training gallery and
  the per-model correct/incorrect test examples (defaulting to `best_model_id`).
* Gallery paths built on Windows (`data\images\extracted\images\X.jpg`) are normalised to
  `/api/image-asset/data/images/...`, and the route still refuses traversal or anything
  outside `data/images/` and `reports/images/`.

## R3.5 Usability corrections (CP06)

* Regression colour grouping and distribution grouping now default to `origin`
  (`car_name`'s 305 values are excluded from grouping columns); classification defaults to
  `species`. Grouping columns are ordered by cardinality with the track's target class first.
* Histogram bin labels use a readable number of decimals derived from the bin width instead
  of `%g` output.
* Manually editing a slider, numeric input or the origin selector clears the active preset
  chip, so a preset never claims values the user has changed.
* Tooltips, zoom, reset, PNG export and dark/light theming are unchanged.

## R3.6 Verification

| Check | Result |
| --- | --- |
| Combined suite (clean checkout, STATE_A) | **263 passed, 5 skipped** |
| New adapter tests (`tests/test_gui_adapters.py`) | 13 passed |
| JavaScript adapter checks (Node.js, real A1/A2 reports + A3 fixture) | tuning: pass; explorer scope: pass |
| Browser-level DOM smoke, installed-state fixture (local only) | total 7 345, split rows, class scope all/test, breed labels, dimensions, gallery, per-model examples, A1 training-CV before/after, A2 six models, A3 candidates + 11 epochs |
| Browser-level DOM smoke, clean checkout (local only) | honest pending states, no fabricated numbers, empty epoch card hidden, no JS errors |
| `src/image_classification.py`, model binaries, reports | unchanged |
| Owner browser re-acceptance | **still required** — performed by the owner, not in Arena |

The DOM smoke tests use jsdom installed outside the repository; jsdom is not a project
dependency and nothing about it is committed. Only the Node adapter checks (built into the
suite) are reproducible from a clean clone.

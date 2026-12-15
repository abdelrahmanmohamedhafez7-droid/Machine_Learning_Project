# Track A4 Handoff — ML Studio Web Application & Backend

**Status:** A4-R2 integration-readiness corrections complete (standalone frontend & Flask backend; honest `not_ready` states verified with no upstream A1/A2/A3 artifacts present yet).
**Tech Stack:** Python 3.11, Flask, Pillow, HTML5, CSS3, Vanilla JavaScript, locally vendored Chart.js 4.4.9 + plugins (no React, Next.js, database, build step, or external CDNs).

---

## 1. Local Setup, Run & Production WSGI Commands

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r docs/A4/requirements.txt

# Local development run (binds 127.0.0.1:5000 by default; debug mode OFF)
python app.py

# Explicit 0.0.0.0 binding for Arena/container preview or hosted deployment
FLASK_HOST=0.0.0.0 FLASK_PORT=5000 python app.py

# Optional production WSGI deployment (install server package separately)
# Linux / macOS:
pip install gunicorn
gunicorn -w 2 -b 127.0.0.1:8000 app:app
# (or bind 0.0.0.0:${PORT:-8000} behind a reverse proxy / hosted platform)

# Windows / cross-platform:
pip install waitress
waitress-serve --listen=127.0.0.1:8000 app:app

# Run test suite
pytest -v
```

---

## 2. Application Pages & Routes

| Route | Page | Purpose |
| --- | --- | --- |
| `GET /` | Home | Hero, animated counters, live 4-tier readiness strip, 3 project cards, tool links |
| `GET /regression` | Regression Lab | 7 Auto MPG sliders/inputs, origin selector, presets, animated SVG MPG gauge, 6-model comparison |
| `GET /classification` | Classification Lab | 4 Palmer Penguins sliders/inputs, presets, animated probability bars, 6-classifier comparison |
| `GET /images` | Image Lab | Drag/drop upload, preview, replace/remove, laser scan overlay, 3-model comparison, external demo gallery |
| `GET /comparison` | Model Comparison | Project/metric selectors, model toggle chips, bar chart, leaderboard, scientifically guarded before/after tuning, actual-vs-predicted, residuals, confusion matrices, model-keyed learning curves with separate accuracy & loss scales |
| `GET /explorer` | Dataset Explorer | Normalized CSV table (search/filter/sort/paginate), scatter/line, histogram + bin slider, box plot, distribution bar/doughnut, Pearson correlation heatmap, zoom/reset, PNG export, Oxford-IIIT Pet class & breed distributions + gallery with Cat/Dog filter |
| `GET /about` | About & Methodology | Objectives, datasets & licenses, stack, limitations, editable team roster (localStorage, no invented names) |

---

## 3. REST API Contract & Readiness Model

### Prediction flow (Lazy Imports)
1. Browser submits validated inputs to:
   - `POST /api/predict/regression` — JSON `{"model_id": "...", "features": {cylinders, displacement, horsepower, weight, acceleration, model_year, origin}}`
   - `POST /api/predict/classification` — JSON `{"model_id": "...", "features": {bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g}}`
   - `POST /api/predict/images` — `multipart/form-data` fields `model_id` and `image` (JPG/JPEG/PNG/WebP, max 8 MB, decoded & RGB-converted strictly in memory via Pillow; never saved to disk)
2. `_load_predictor(task)` lazily imports `src.regression.predict`, `src.classification.predict`, or `src.image_classification.predict`.
3. Missing modules/artifacts return HTTP `503` (`status: "not_ready"`, `code: "model_not_ready"`) — never fake predictions.
4. Probabilities render only when returned by the predictor (`dict[str, float]` in `[0, 1]`). Missing probabilities remain `null` (`N/A`).
5. Successful predictions record `(task, model_id)` in `app.extensions["verified_predictors"]` (in-memory, per app instance) so runtime verification is tracked honestly without importing heavy ML libraries during `/api/status`.

### Four-Tier Model Readiness (`GET /api/status`)
`/api/status` NEVER imports heavy ML libraries or loads model binaries. Documentation files (`README.md`, `*.md`, `*.txt`, `*.rst`), hidden files, generic unrelated JSON, and zero-byte placeholders **never** count as model artifacts.

| `readiness_state` | Label | Meaning |
| --- | --- | --- |
| `not_ready` | Not ready | Zero valid non-empty model artifacts found (empty or docs-only directory) |
| `partially_ready` | Partially ready | Only some expected models have valid artifacts, **or** artifacts exist without the Python predictor module |
| `artifacts_present` | Artifacts present | Predictor module exists (`find_spec`) and **all** expected models have valid non-empty artifacts (not yet runtime-verified) |
| `verified_ready` | Verified prediction readiness | All expected artifacts present, module exists, and every model passed at least one real prediction call in the running process |

Recognized artifact extensions (without a manifest): `.joblib`, `.pkl`, `.pickle`, `.skops`, `.pt`, `.pth`, `.keras`, `.h5`, `.onnx`, `.safetensors` (matched per model ID on delimiter boundaries; `hog_knn` never satisfies `knn`).
Optional manifest support: `models/<task>/manifest.json` or `models/<task>/artifacts.json` declaring per-model file paths (`{"models": {"linear": "linear.joblib"}}` or list of `{id, artifact/path/files}`). Docs (`README.md`, `.md`, `.txt`, `.rst`) and missing/empty files are still rejected even if listed in a manifest.

### Reporting & Supporting Read-Only Endpoints

| Endpoint | Source Artifact / Behavior |
| --- | --- |
| `GET /api/metrics/<task>` | Reads `reports/<task>/metrics.json`. Missing -> `200` `{"ready": false, "status": "not_ready", "models": []}`. Corrupt JSON -> `503` `invalid_artifact`. Preserves `null`, `best_model_id`, `partition`, and `protocol`. |
| `GET /api/charts/<task>` | Reads `reports/<task>/charts.json`. Missing -> `200` `{"ready": false, "status": "not_ready", "charts": {}}`. |
| `GET /api/dataset/<task>` | Reads `data/regression/auto_mpg.csv`, `data/classification/penguins.csv`, or image metadata (`class_counts`, `breed_counts`, `split_counts`, `items`, `mistakes`) from `reports/images/charts.json`. |
| `GET /api/image-asset/<path>` | Safely serves allowlisted image files under `data/images/` or `reports/images/` only (blocks traversal and non-image extensions). |
| `GET /api/samples/images` | Lists the 4 external studio demo images (`in_test_set: false`) plus any dataset samples from `reports/images/charts.json`. |
| `GET /api/metadata` | Returns static catalog definitions (models, features, ranges, units, presets, licenses). |

---

## 4. Supported Chart, Tuning & Learning Curve Schemas (A1–A3 Coordination)

### `reports/<task>/metrics.json`
- Preserves `best_model_id` selected via training CV/validation; the UI never re-selects `best_model_id` from held-out test scores.
- Optional top-level `partition` (`"held_out_test"`) and `protocol` (`"5-fold CV"`).
- Missing/null metrics display `—` and are **never** coerced to `0` or ranked as `0` in leaderboards.
- **Scientifically valid inline tuning comparison:**
  - Preferred: `baseline_cv_metrics` vs `tuned_cv_metrics` (plus optional `cv_protocol`).
  - Legacy `baseline_metrics` / `before_tuning` vs `metrics` / `after_tuning` is **suppressed** unless both sides explicitly declare matching `partition` (`baseline_partition` == `metrics_partition`) and matching `protocol`. Baseline CV scores are never plotted against held-out test scores.

### `reports/<task>/charts.json`
- **Regression:**
  - `actual_vs_predicted`: model-keyed `{actual: [...], predicted: [...]}` OR list of `{actual, predicted}` / `{y_true, y_pred}` objects (also supports flat top-level array/dict).
  - `residuals`: model-keyed `{predicted: [...], residuals: [...]}` OR list of `{predicted, residual}` / `{y_pred, error}` objects (derives `actual - predicted` if omitted).
- **Classification & Images:**
  - `confusion_matrices`: model-keyed `{labels: [...], matrix: [[...]]}` (or `{classes, values}`).
- **Before / After Tuning (`tuning_comparison` or `before_after`):**
  - Accepts array or `{partition, protocol, metric, models: [...]}` entries with `{id, name, before, after}`.
  - Mismatched `metric`, `partition`/`split`, or `protocol`/`cv_protocol` between `before` and `after` triggers an explicit warning and suppresses the side-by-side chart.
- **Learning Curves (`learning_curves` or `training_history`):**
  - All 4 agreed shapes are supported, with a model selector shown automatically when multiple histories exist:
    1. Model ID -> array of epoch records: `{"mobilenetv2": [{"epoch": 1, "accuracy": 0.72, "val_accuracy": 0.78, "loss": 0.58, "val_loss": 0.44}]}`
    2. Model ID -> history dictionary: `{"mobilenetv2": {"epochs": [1,2], "train_accuracy": [...], "val_accuracy": [...], "train_loss": [...], "val_loss": [...]}}`
    3. Flat dictionary (or flat array of epoch records): `{"epoch": [1,2], "accuracy": [...], "loss": [...]}`
    4. Generic `{labels, x_label, y_label, series: [{label, data, kind?}]}`
  - Supported keys: `epoch`/`epochs`, `accuracy`/`train_accuracy`, `val_accuracy`, `loss`/`train_loss`, `val_loss`, `train_score`, `val_score`, `score`.
  - Accuracy/score and loss render on **separate charts/scales**. Missing epoch values remain `null` (`spanGaps: false`).
- **Image Dataset Explorer (`reports/images/charts.json`):**
  - `total_images`, `split_counts`, `class_distribution` (`class_counts`), `breed_distribution` (`breed_counts`/`breeds`), `sample_gallery`, `sample_mistakes`.

### Schema Differences to Confirm During Central Integration (A5)
1. **Model artifact manifest:** If A1/A2/A3 store artifacts with non-standard names (e.g., `pipeline_v2.bin`), add `models/<task>/manifest.json` declaring exact per-model paths so readiness detection stays exact without code edits.
2. **Baseline vs. tuned metrics:** If A1/A2 publish `baseline_metrics` without `baseline_partition`/`baseline_protocol`, the Comparison Studio intentionally suppresses side-by-side bars until matching CV/validation metadata (`baseline_cv_metrics` + `tuned_cv_metrics` or explicit matching `partition`+`protocol`) is supplied.
3. **Breed distribution:** Confirm exact key name (`breed_distribution` vs `breed_counts`) and whether A3 also stores per-image `breed` fields inside `sample_gallery` / `sample_mistakes`.
4. **Learning curves key:** A4 supports both `learning_curves` and `training_history` in all four shapes listed above.

---

## 5. Offline Bundled Assets & Licenses (`static/vendor/` & `static/assets/`)

All libraries and fonts are vendored locally for offline use (zero external CDN requests):
- `chart.js` 4.4.9 (MIT) — `static/vendor/chart.umd.js`
- `hammerjs` 2.0.8 (MIT) — `static/vendor/hammer.min.js`
- `chartjs-plugin-zoom` 2.2.0 (MIT) — `static/vendor/chartjs-plugin-zoom.min.js`
- `@sgratzl/chartjs-chart-boxplot` 4.4.5 (MIT) — `static/vendor/chartjs-chart-boxplot.umd.min.js`
- `chartjs-chart-matrix` 2.0.1 (MIT) — `static/vendor/chartjs-chart-matrix.min.js`
- `@fontsource/inter`, `@fontsource/space-grotesk`, `@fontsource/jetbrains-mono` 5.1.1 (OFL-1.1) — `static/vendor/fonts/`
- License files: `static/vendor/licenses/`
- `static/assets/samples/demo-{cat,dog}-{1,2}.jpg`: 4 original AI-generated studio portraits for Image Lab UI demos, explicitly separate from Oxford-IIIT Pet test data.

---

## 6. Manual Browser Acceptance Checklist (for Environments with Chromium/Playwright)

Because this sandbox lacks a browser binary and restricts egress to `github.com`, `codeload.github.com`, `api.github.com`, `registry.npmjs.org`, `pypi.org`, and `files.pythonhosted.org`, complete visual/browser sign-off on a local machine:

1. **Desktop & mobile layouts:** Start `python app.py` and verify all 7 routes at `1440×900`, `1024×768`, and `390×844` (no horizontal overflow, mobile drawer toggles cleanly, cards stack cleanly).
2. **Light / dark theme toggle:** Click theme toggle on Home, Comparison, and Explorer; verify zero white/dark flash on reload, readable WCAG contrast, and live Chart.js re-theming (grid/ticks/tooltips).
3. **Readiness popover:** Open header status pill; confirm docs-only dirs show `Not ready`, partial artifacts show `Partially ready`, all artifacts show `Artifacts present`, and verified runtime calls show `Verified`.
4. **Chart selectors & null handling:** On `/comparison`, switch between Regression, Classification, and Image Lab; toggle metric dropdown and model chips (`All`/`Clear`); confirm learning curve model selector appears when >1 model history exists and accuracy/loss use separate charts.
5. **Histogram bins & Explorer controls:** On `/explorer` (once CSVs are integrated), adjust histogram bin slider (`5–30`), switch X/Y/color axes, switch Scatter↔Sorted Line, test grouped box plot, Bar↔Doughnut distribution, Pearson heatmap tooltips, table search/filter/sort/pagination, and Oxford-IIIT Pet Cat/Dog gallery filter + Breed distribution chart.
6. **Zoom, pan & reset:** Scroll/pinch to zoom and drag to pan on Scatter, Histogram, Actual-vs-Predicted, Residuals, and Learning Curve charts; click Reset Zoom to restore original axes.
7. **PNG export:** Click `PNG` / `Acc PNG` / `Loss PNG` buttons; open downloaded PNGs in both dark and light modes and confirm solid themed backgrounds (not transparent) and legible labels.
8. **Image upload & preview:** On `/images`, test drag-and-drop and click-to-browse with valid JPG/PNG/WebP, reject `.txt` / >8 MB files with clear inline error, test Replace/Remove, and click external demo sample cards. Confirm laser scan overlay pauses under `prefers-reduced-motion: reduce`.
9. **Actual prediction integration:** Once A1/A2/A3 are integrated on `central/integration`, verify live MPG gauge animation (Regression), species badge & conditional probability bars (Classification — confirm `N/A` when a model omits probabilities), and Cat/Dog prediction + RGB metadata (Image Lab).

---

## 7. Known Integration Dependencies & Blockers

1. **Upstream tracks:** A1 (`src/regression.py`, `models/regression/`, `data/regression/auto_mpg.csv`, `reports/regression/{metrics,charts}.json`), A2 (`src/classification.py`, `models/classification/`, `data/classification/penguins.csv`, `reports/classification/{metrics,charts}.json`), A3 (`src/image_classification.py`, `models/images/`, `data/images/`, `reports/images/{metrics,charts}.json`).
2. **Browser screenshot blocker:** No Chromium/Firefox binary is installed in this sandbox and Playwright browser CDN downloads are blocked by egress rules; no screenshots or browser test results are fabricated.
3. **Preview iframe compatibility:** `app.py` intentionally omits `X-Frame-Options: SAMEORIGIN` so proxied iframe previews remain functional.

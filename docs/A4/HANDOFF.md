# Track A4 Handoff — ML Studio Web Application & Backend

**Status:** Complete standalone frontend & Flask backend (no upstream A1/A2/A3 artifacts present yet; honest `not_ready` states verified).
**Tech Stack:** Python 3.11, Flask, Pillow, HTML5, CSS3, Vanilla JavaScript, locally vendored Chart.js 4.4.9 + plugins (no React, Next.js, database, build step, or external CDNs).

---

## 1. Local Setup & Run Commands

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r docs/A4/requirements.txt

# Run locally (binds 0.0.0.0:5000 by default)
python app.py
# Or configure host/port:
FLASK_HOST=0.0.0.0 FLASK_PORT=5000 python app.py

# Run test suite
pytest -v
```

---

## 2. Application Pages & Routes

| Route | Page | Purpose |
| --- | --- | --- |
| `GET /` | Home | Hero, animated counters, live readiness strip, 3 project cards, tool links |
| `GET /regression` | Regression Lab | 7 Auto MPG sliders/inputs, origin selector, presets, animated SVG MPG gauge, 6-model comparison |
| `GET /classification` | Classification Lab | 4 Palmer Penguins sliders/inputs, presets, animated probability bars, 6-classifier comparison |
| `GET /images` | Image Lab | Drag/drop upload, preview, replace/remove, laser scan overlay, 3-model comparison, external demo gallery |
| `GET /comparison` | Model Comparison | Project/metric selectors, model toggle chips, bar chart, leaderboard, before/after tuning, actual-vs-predicted, residuals, confusion matrices, learning curves |
| `GET /explorer` | Dataset Explorer | Normalized CSV table (search/filter/sort/paginate), scatter/line, histogram + bin slider, box plot, distribution bar/doughnut, Pearson correlation heatmap, zoom/reset, PNG export, Oxford-IIIT Pet gallery with Cat/Dog filter |
| `GET /about` | About & Methodology | Objectives, datasets & licenses, stack, limitations, editable team roster (localStorage, no invented names) |

---

## 3. REST API Contract & How Frontend Calls Python Models

### Prediction flow (Lazy Imports)
1. The browser submits validated inputs to the Flask route:
   - `POST /api/predict/regression` with JSON `{"model_id": "...", "features": {cylinders, displacement, horsepower, weight, acceleration, model_year, origin}}`
   - `POST /api/predict/classification` with JSON `{"model_id": "...", "features": {bill_length_mm, bill_depth_mm, flipper_length_mm, body_mass_g}}`
   - `POST /api/predict/images` with `multipart/form-data` fields `model_id` and `image` (JPG/JPEG/PNG/WebP, max 8 MB, decoded & RGB-converted strictly in memory via Pillow; never saved to disk)
2. `app.py` validates every parameter (rejecting booleans, NaN/Inf, out-of-range numbers, unknown model IDs, spoofed/corrupted/tiny/oversized uploads with HTTP `400`/`413`).
3. `_load_predictor(task)` lazily calls `importlib.import_module(...)`:
   - `regression` -> `src.regression.predict(features=features, model_id=model_id)`
   - `classification` -> `src.classification.predict(features=features, model_id=model_id)`
   - `images` -> `src.image_classification.predict(image=rgb_pil_image, model_id=model_id)`
4. If the module or model artifact is missing (`ModuleNotFoundError`, `ImportError`, `AttributeError`, `FileNotFoundError`), Flask returns HTTP `503` with `{"status": "not_ready", "code": "model_not_ready", ...}` — **never** a fake prediction.
5. Probabilities are passed through and animated **only** when returned by the real predictor (`dict[str, float]` in `[0, 1]`). Missing probabilities remain `null` and display `N/A`.
6. "Compare All" buttons issue parallel calls to the exact contract endpoint for each model ID of that task, gracefully reporting partial readiness.

### Reporting & Supporting Read-Only Endpoints

| Endpoint | Source Artifact / Behavior |
| --- | --- |
| `GET /api/metrics/<task>` | Reads `reports/<task>/metrics.json`. Missing -> `200` `{"ready": false, "status": "not_ready", "models": []}`. Corrupt JSON -> `503` `invalid_artifact`. Preserves `null` values faithfully. |
| `GET /api/charts/<task>` | Reads `reports/<task>/charts.json`. Missing -> `200` `{"ready": false, "status": "not_ready", "charts": {}}`. |
| `GET /api/dataset/<task>` | Reads `data/regression/auto_mpg.csv`, `data/classification/penguins.csv`, or image gallery metadata from `reports/images/charts.json`. Computes search/filter/sort/pagination, histogram, quartile box stats, distributions, and Pearson correlation in pure Python. |
| `GET /api/image-asset/<path>` | Safely serves allowlisted image files under `data/images/` or `reports/images/` only (blocks traversal and non-image extensions). |
| `GET /api/samples/images` | Lists the 4 external studio demo images (`in_test_set: false`) plus any dataset samples from `reports/images/charts.json`. |
| `GET /api/status` | Non-intrusive readiness snapshot across A1/A2/A3 (checks module presence via `find_spec`, model dir files, JSON artifacts, CSV row counts). |
| `GET /api/metadata` | Returns static catalog definitions (models, features, ranges, units, presets, licenses). |

---

## 4. Expected `charts.json` & `metrics.json` Schemas for A1–A3 Coordination

### `reports/<task>/metrics.json` (shared contract)
```json
{
  "task": "regression|classification|images",
  "test_count": 80,
  "best_model_id": "forest",
  "selection_basis": "5-fold CV R2 on training split",
  "models": [
    {
      "id": "forest",
      "name": "Random Forest Regressor",
      "metrics": { "mae": 1.92, "mse": 7.12, "rmse": 2.67, "r2": 0.87 },
      "baseline_metrics": { "mae": 2.15, "mse": 8.40, "rmse": 2.90, "r2": 0.84 }
    }
  ]
}
```
Optional `baseline_metrics` (or `before_tuning`) powers the **Before / After Tuning** chart. Alternatively, supply `tuning_comparison` inside `charts.json`.

### `reports/regression/charts.json`
- `actual_vs_predicted`: `{ "<model_id>": { "actual": [...], "predicted": [...] } }` (or list of `{actual, predicted}` dicts)
- `residuals`: `{ "<model_id>": { "predicted": [...], "residuals": [...] } }` (if omitted, residuals are derived as `actual - predicted`)
- `tuning_comparison` (optional): `[ { "id": "...", "name": "...", "before": { ... }, "after": { ... } } ]`
- `learning_curves` (optional): `{ "labels": [...], "x_label": "...", "y_label": "...", "series": [ { "label": "...", "data": [...] } ] }`

### `reports/classification/charts.json`
- `confusion_matrices`: `{ "<model_id>": { "labels": ["Adelie","Chinstrap","Gentoo"], "matrix": [[...],[...],[...]] } }`
- `tuning_comparison` (optional), `learning_curves` (optional)

### `reports/images/charts.json`
- `total_images`: integer
- `split_counts`: `{ "trainval": ..., "test": ... }`
- `class_distribution`: `{ "Cat": ..., "Dog": ... }`
- `confusion_matrices`: `{ "<model_id>": { "labels": ["Cat","Dog"], "matrix": [[...],[...]] } }`
- `sample_gallery`: `[ { "id": "...", "title": "...", "label": "Cat|Dog", "split": "test", "path": "data/images/..." } ]`
- `sample_mistakes`: `[ { "id": "...", "title": "...", "label": "Cat", "predicted_label": "Dog", "model_id": "hog_svm", "path": "data/images/..." } ]`
- `training_history` or `learning_curves` (optional, e.g., MobileNetV2 epochs): `{ "epochs": [1,2,...], "train_accuracy": [...], "val_accuracy": [...], "train_loss": [...], "val_loss": [...] }`

---

## 5. Offline Bundled Assets & Licenses (`static/vendor/` & `static/assets/`)

All JS libraries and web fonts are vendored locally so ML Studio renders offline with zero CDN dependency:
- `chart.js` 4.4.9 (MIT) — `static/vendor/chart.umd.js`
- `hammerjs` 2.0.8 (MIT) — `static/vendor/hammer.min.js`
- `chartjs-plugin-zoom` 2.2.0 (MIT) — `static/vendor/chartjs-plugin-zoom.min.js`
- `@sgratzl/chartjs-chart-boxplot` 4.4.5 (MIT) — `static/vendor/chartjs-chart-boxplot.umd.min.js`
- `chartjs-chart-matrix` 2.0.1 (MIT) — `static/vendor/chartjs-chart-matrix.min.js`
- `@fontsource/inter`, `@fontsource/space-grotesk`, `@fontsource/jetbrains-mono` 5.1.1 (OFL-1.1) — `static/vendor/fonts/`
- License copies live in `static/vendor/licenses/`.
- `static/assets/samples/demo-{cat,dog}-{1,2}.jpg`: 4 original AI-generated studio portraits created specifically for A4 Image Lab UI demos, explicitly separated from Oxford-IIIT Pet test data.

---

## 6. Known Integration Dependencies & Blockers

1. **Upstream model tracks (expected parallel work):**
   - `A1`: `src/regression.py`, `models/regression/`, `data/regression/auto_mpg.csv`, `reports/regression/{metrics,charts}.json`
   - `A2`: `src/classification.py`, `models/classification/`, `data/classification/penguins.csv`, `reports/classification/{metrics,charts}.json`
   - `A3`: `src/image_classification.py`, `models/images/`, `data/images/` (samples), `reports/images/{metrics,charts}.json`
2. **Headless browser screenshot blocker in sandbox:** No Chromium/Firefox binary is installed in this execution container, and the container's outbound egress allowlist permits only `github.com`, `codeload.github.com`, `api.github.com`, `registry.npmjs.org`, `pypi.org`, and `files.pythonhosted.org` (blocking Playwright browser binary downloads from CDN). Automated tests therefore cover Flask routes, HTTP status codes, JSON/HTML responses, offline vendor asset checks, Node.js syntax checks, and live HTTP smoke checks; visual browser screenshots should be captured in an environment with Chromium/Playwright available.
3. **Preview iframe compatibility:** `app.py` intentionally omits `X-Frame-Options: SAMEORIGIN` so proxied iframe previews work cleanly.

# A1 Regression Track — Integration Handoff

## 1. Track Summary

- **Owner:** Arena Agent A1 (`parallel/regression`)
- **Dataset:** UCI Auto MPG (`https://archive.ics.uci.edu/dataset/9/auto-mpg`, **CC BY 4.0**)
- **Citation:** Quinlan, R. (1993). *Auto MPG* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5859H
- **Python / core shared pins (A1-R2):** Python `3.11.2`, `numpy==1.26.4`, `pandas==2.2.3`, `scikit-learn==1.6.1`, `scipy==1.15.3`, `joblib==1.4.2`, `matplotlib==3.9.4`, `seaborn==0.13.2`
- **Notebook / test pins:** `nbconvert==7.18.0`, `nbformat==5.11.1`, `ipykernel==6.31.0`, `pytest==8.4.2` (full list in `docs/A1/requirements.txt`)
- **Random seed:** `42`
- **Split:** `80/20` (`318` training rows / `80` untouched test rows), `KFold(n_splits=5, shuffle=True, random_state=42)`

## 2. Dataset Paths, Provenance & Schema

| Artifact | Path | Details |
| --- | --- | --- |
| Raw data | `data/regression/raw/auto-mpg.data` | 398 lines, 30,286 bytes, SHA-256 `48b830e11feee5572525f8f1691ddb9d38d3d7b7063edcd8fca672c2a5e17d8d` |
| Raw metadata | `data/regression/raw/auto-mpg.names` | 45 lines, 1,660 bytes, SHA-256 `f6ac336f3b11955d71adee2100faf30f8c1be20e6727476836d437d35804599c` |
| Normalized CSV | `data/regression/auto_mpg.csv` | 398 rows × 9 columns, SHA-256 `998731a41b824206169dcf84b3a91048bc8d5b833f04b6935686e91664480021` |
| Dataset metadata | `data/regression/metadata.json` | Source URLs, license, checksums, quality checks, limitations |

**Provenance note:** In the build sandbox where `archive.ics.uci.edu` was outside the allowed outbound host list, the canonical raw UCI files were retrieved via GitHub API and verified by identical SHA-256 across independent mirrors (`curran/data`, `WinVector/PDSwR2`, `TorchUQ/torchuq` for `auto-mpg.data`; `WinVector/PDSwR2`, `dlab-berkeley/Python-Machine-Learning` for `auto-mpg.names`). All 8 numeric columns were cross-checked row-by-row against `mwaskom/seaborn-data/mpg.csv` (exact match including NaN positions).

**Columns:**
- **Target:** `mpg` (miles per gallon, city cycle)
- **Model input features (7):**
  1. `cylinders` (discrete count: 3, 4, 5, 6, 8)
  2. `displacement` (cubic inches)
  3. `horsepower` (hp; 6 missing values in raw data, left empty in CSV)
  4. `weight` (lbs)
  5. `acceleration` (seconds, 0–60 mph)
  6. `model_year` (two-digit year `70`–`82`, i.e. 1970–1982)
  7. `origin` (nominal region code: `1` = USA, `2` = Europe, `3` = Japan)
- **Excluded from modeling:** `car_name` (retained in `auto_mpg.csv` for audit/exploration only; 305 unique strings across 398 rows — contrary to `auto-mpg.names` stating it is unique per instance).

**Quality findings:** 6 missing `horsepower` values, 0 exact duplicate rows, 0 duplicate rows on the 7 features, IQR outliers in `mpg` (1: `46.6`), `horsepower` (10: `208–230`), and `acceleration` (7: `8.0–8.5`, `23.5–24.8`). All authentic vehicles were kept.

## 3. Preprocessing & Leakage Prevention

- `train_test_split(X, y, test_size=0.2, random_state=42)` runs **before** any imputation, encoding, scaling, or CV tuning.
- Every model wraps preprocessing inside a scikit-learn `Pipeline` (`ColumnTransformer`):
  - **Numeric features** (`cylinders`, `displacement`, `horsepower`, `weight`, `acceleration`, `model_year`): `SimpleImputer(strategy="median")`, plus `StandardScaler()` for `linear`, `polynomial`, `knn`, and `svr`. Tree models (`tree`, `forest`) omit scaling because axis-aligned splits are scale-invariant.
  - **Categorical feature** (`origin`): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(categories=[[1, 2, 3]], handle_unknown="ignore", sparse_output=False)`.
    - `drop="first"` for `linear` and `polynomial` (avoids the dummy-variable trap / collinearity).
    - `drop=None` for `knn`, `svr`, `tree`, and `forest` (keeps regions symmetric for distance/kernel computations).
- For `polynomial`, `PolynomialFeatures(include_bias=False)` is followed by `StandardScaler()` and `Ridge` (L2 regularization) because unregularized degree-3 OLS produces 164 features and explodes on 5-fold CV (RMSE ≈ 16.89 ± 19.55 mpg).

## 4. Saved Model Artifacts & Measured Results (A1-R2 Shared Pins)

All six fitted pipelines were rebuilt under the shared dependency pins (`scikit-learn==1.6.1`, `numpy==1.26.4`, `pandas==2.2.3`, `scipy==1.15.3`, `joblib==1.4.2`) and saved under `models/regression/` with manifest `models/regression/metadata.json`.

| Model ID | Display Name | Artifact | Tuned | Baseline CV RMSE | Tuned CV RMSE (± std) | CV R² | Test MAE | Test MSE | Test RMSE | Test R² | Best Hyperparameters |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `linear` | Linear Regression | `models/regression/linear.joblib` | No* | 3.4777 | 3.4777 (± 0.2240) | 0.8030 | 2.2882 | 8.3387 | 2.8877 | 0.8449 | `{}` |
| `polynomial` | Polynomial Regression | `models/regression/polynomial.joblib` | Yes | 2.9809 | 2.7695 (± 0.2328) | 0.8739 | 1.6643 | 5.7216 | 2.3920 | 0.8936 | `poly__degree=3, regressor__alpha=10.0` |
| `knn` | KNN Regressor | `models/regression/knn.joblib` | Yes | 3.1629 | 3.0025 (± 0.0795) | 0.8522 | 1.7179 | 4.7012 | 2.1682 | 0.9126 | `n_neighbors=7, p=1, weights="distance"` |
| `tree` | Decision Tree Regressor | `models/regression/tree.joblib` | Yes | 3.8891 | 3.4043 (± 0.3074) | 0.8120 | 2.0308 | 7.6363 | 2.7634 | 0.8580 | `max_depth=7, min_samples_leaf=6, min_samples_split=20` |
| `forest` | Random Forest Regressor | `models/regression/forest.joblib` | Yes | 2.9750 | 2.9218 (± 0.0958) | 0.8589 | 1.5806 | 4.6178 | 2.1489 | 0.9141 | `n_estimators=200, max_depth=12, max_features=0.7, min_samples_leaf=1` |
| **`svr`** | **Support Vector Regression** | `models/regression/svr.joblib` | Yes | 3.2947 | **2.7238 (± 0.2094)** | **0.8766** | 1.5780 | **3.9166** | **1.9790** | **0.9272** | `kernel="rbf", C=25, epsilon=0.2, gamma="scale"` |

\* OLS `LinearRegression` has no key regularization hyperparameter to tune and is retained as the interpretable baseline.

- **Best model:** `svr` (Support Vector Regression), chosen strictly by **lowest 5-fold CV RMSE on the training split** (`2.7238 mpg`).
- **CV protocol confirmation:** `tuning_comparison` uses the exact same `KFold(n_splits=5, shuffle=True, random_state=42)` splitter and scoring dictionary on `(X_train, y_train)` both before and after tuning; recomputed CV metrics matched every `before_*` and `after_*` entry in `reports/regression/charts.json` and `reports/regression/metrics.json`. (Because winning hyperparameters are evaluated on the same CV folds used by `GridSearchCV`, tuned CV carries minor optimistic selection bias relative to nested CV; test metrics remain strictly untouched.)
- **Note on CV vs Test RMSE:** Every model scored slightly lower RMSE on the single 80-row test split than on 5-fold CV. With `n=80`, sampling variance makes a single split unreliable for model selection — CV remains the honest selection basis.
- **Error analysis highlight:** Cubic polynomial extrapolation over-predicted row 394 (`vw pickup`, actual `44.0 mpg`, `acceleration=24.6 s`) at `55.97 mpg` (residual `-11.97`). `svr` achieved the tightest centered residuals around `0`.

### Regenerated Artifact SHA-256 Hashes (A1-R2)

| File | SHA-256 |
| --- | --- |
| `models/regression/linear.joblib` | `eb857005e68133a427c61f86596f7a2357df0a2d9a74aab0778cfa3f1d536659` |
| `models/regression/polynomial.joblib` | `2cac46cc0d7e652b09350e6239127fb645082d77e227174126ba3cdc181f9895` |
| `models/regression/knn.joblib` | `a5f621f549b647b36c68eb6b689b9d8c56f71407a5f08e40fca4ca658523d525` |
| `models/regression/tree.joblib` | `252d8efd5219239c94888ed4618e90420f74ff0a72cf41ab641ce938f1071f54` |
| `models/regression/forest.joblib` | `25e4ef1485bc9e41a1652d26d2951eb9225e65677c8d629b2df140d9022bfcab` |
| `models/regression/svr.joblib` | `d4fdd5918e53a17cf7318407ee27a397fe56fd6868c426ac00d641b5431ee1ca` |
| `models/regression/metadata.json` | `9c84ca67eb201e14ef7740a45c855d1b599fd62a68767f61667669fb6ff02da0` |
| `reports/regression/metrics.json` | `825a2ce6eea1ecbb09b227f9e1905d55de6347783758d10fd8c7d2e7b46532de` |
| `reports/regression/charts.json` | `fdc7b59b4b8b4613f3889291abe547f5339dc4197bd4723c8494128d79b58e59` |
| `reports/regression/eda_summary.json` | `307abc8e7e92060c40dd3a14906a9fa64c7bc764f9e39a3cebc3ec084580fdc0` |

## 5. A1-R2 Shared Dependency Compatibility & Old vs New Comparison

### Compatibility Validation Against A3 Constraints

Checked against A3's `docs/A3/requirements.txt` (PR #1: `numpy>=1.26,<2.1`, `Pillow>=10,<12`, `scikit-image>=0.22,<0.26`, `scikit-learn>=1.4,<1.8`, `joblib>=1.3,<2`, `matplotlib>=3.8,<4`, `tensorflow>=2.16,<2.20`, `pytest>=8,<10`, `nbformat>=5.10,<6`):
- `.venv/bin/pip check` → **No broken requirements found.**
- `pip install --dry-run` combining all 7 shared pins with A3's full constraints resolved cleanly to `tensorflow==2.19.1`, `scikit-image==0.25.2`, `pillow==11.3.0`, `ml_dtypes==0.5.4`, `pytest==8.4.2`, `nbformat==5.11.1`.
- Spot dry-runs with `tensorflow==2.16.2` and `tensorflow==2.18.1` also resolved cleanly with `numpy==1.26.4`, `scipy==1.15.3`, and `scikit-learn==1.6.1`.
- **Integration note for A5:** standalone A1 installs transitive `pillow==13.0.0` (from `matplotlib==3.9.4`, which specifies `pillow>=8`); when consolidated with A3's `Pillow>=10,<12`, `pip` selects `pillow==11.3.0`. Also note A2's current branch pins `scikit-learn==1.5.2`, `scipy==1.13.1`, and `matplotlib==3.9.2`, which A5 should align to these shared pins during consolidation.

### Old (`sklearn 1.9.1 / numpy 2.4.6`) vs New (`sklearn 1.6.1 / numpy 1.26.4`)

| Model | Section | Old | New | Delta |
| --- | --- | --- | --- | --- |
| `linear`, `polynomial`, `knn`, `svr` | Baseline CV, Tuned CV, Best Params, Test Metrics | — | — | **Identical (0.0000)** |
| `tree` | Baseline CV (`max_depth=None`) | MAE `2.7227`, MSE `15.2811`, RMSE `3.8848` (`±0.4353`), R² `0.7437` | MAE `2.7231`, MSE `15.3094`, RMSE `3.8891` (`±0.4290`), R² `0.7432` | RMSE `+0.0043`, R² `-0.0005` |
| `tree` | Tuned CV, Best Params, Test Metrics | — | — | **Identical (0.0000)** |
| `forest` | Best Params | `n_estimators=300, max_depth=12, max_features=0.7, min_samples_leaf=1` | `n_estimators=200, max_depth=12, max_features=0.7, min_samples_leaf=1` | `300 → 200` trees |
| `forest` | Baseline CV | MAE `2.0297`, MSE `8.8783`, RMSE `2.9777` (`±0.1076`), R² `0.8534` | MAE `2.0271`, MSE `8.8633`, RMSE `2.9750` (`±0.1128`), R² `0.8537` | RMSE `-0.0027`, R² `+0.0003` |
| `forest` | Tuned CV | MAE `2.0083`, MSE `8.5493`, RMSE `2.9222` (`±0.1012`), R² `0.8588` | MAE `2.0060`, MSE `8.5459`, RMSE `2.9218` (`±0.0958`), R² `0.8589` | RMSE `-0.0004`, R² `+0.0001` |
| `forest` | Test Metrics | MAE `1.5747`, MSE `4.5004`, RMSE `2.1214`, R² `0.9163` | MAE `1.5806`, MSE `4.6178`, RMSE `2.1489`, R² `0.9141` | RMSE `+0.0275`, R² `-0.0022` |

**Why `tree` baseline and `forest` shifted slightly:** unpruned/deep trees encounter equal-gain split ties on repeated discrete/integer values (`cylinders`, `model_year`, `origin`); minor tie-breaking and floating-point differences between `scikit-learn 1.9.1 / numpy 2.4.6 / scipy 1.17.1` and `scikit-learn 1.6.1 / numpy 1.26.4 / scipy 1.15.3` changed a few deep splits, nudging `forest`'s CV RMSE by `0.0004 mpg` so `n_estimators=200` edged out `300`. Regularized `tree` and all four non-tree models (`linear`, `polynomial`, `knn`, `svr`) remained exact matches. Best model (`svr`) is unchanged.

## 6. Prediction Interface for A4 Integration

Module: `src/regression.py` (no downloads or matplotlib imports at inference time; paths resolved relative to repository root; 0 warnings when reloading all 6 models under the shared pins).

```python
from src.regression import predict, MODEL_IDS

result = predict(
    {
        "cylinders": 4,
        "displacement": 113.0,
        "horsepower": 95.0,   # None is accepted and imputed via training median
        "weight": 2372.0,
        "acceleration": 15.0,
        "model_year": 70,
        "origin": 3,          # 1=USA, 2=Europe, 3=Japan
    },
    model_id="svr",           # one of: linear, polynomial, knn, tree, forest, svr
)
# -> {"model_id": "svr", "prediction": 25.0456}
```

**Error contract:**
- Invalid payload type, missing keys, booleans, non-numeric strings, `NaN`/`Inf`, non-positive numeric values, `None` for non-`horsepower` fields, `origin` not in `{1, 2, 3}`, or unknown `model_id` → raises `ValueError` with a clear message.
- Missing `.joblib` model file → raises `FileNotFoundError` directing the caller to run `python -m src.regression train`.
- Flask (A4) should catch `ValueError` as HTTP `400` and `FileNotFoundError` as HTTP `503` (not-ready state).

## 7. Reporting Artifacts & Schemas

- `reports/regression/metrics.json` — strictly follows contract schema:
  `task`, `test_count`, `best_model_id`, `selection_basis`, `models[{id, name, metrics: {mae, mse, rmse, r2}, cv_metrics, baseline_cv_metrics, tuned, best_params, tuning_note, artifact}]`.
- `reports/regression/charts.json`:
  - `actual_vs_predicted`: `{model_id: [{actual, predicted}, ...]}` (80 points per model)
  - `residuals`: `{model_id: [{predicted, residual}, ...]}` (80 points per model; `residual = actual - predicted`)
  - `tuning_comparison`: array of `{id, name, tuned, unit, before_mae, after_mae, before_mse, after_mse, before_rmse, after_rmse, before_r2, after_r2, best_params}`
  - Extra real-data keys with explicit `units`: `model_test_comparison`, `correlation_matrix`, `distributions`, `scatter_vs_mpg`.
- `reports/regression/eda_summary.json` — summary statistics, missing counts, duplicates, origin/cylinder/year distributions, IQR outliers, correlations.
- `reports/regression/figures/` — 7 PNGs: `histograms.png`, `boxplots.png`, `scatter_features_vs_mpg.png`, `correlation_matrix.png`, `actual_vs_predicted.png`, `residuals.png`, `model_comparison_before_after.png`.
- `notebooks/01_Regression.ipynb` — executed sequentially top to bottom under shared pins (13 code cells, 0 errors), matching `metrics.json` and saved pipelines.

## 8. Known Limitations

- Historical vehicles from **1970–1982** only; invalid for modern ICE, hybrid, or electric vehicles.
- Small sample size (`398` rows, `80` test rows) implies noticeable split variance.
- City-cycle MPG only; omits highway MPG, transmission, fuel type, and aerodynamics.
- Imbalanced origins: `249` USA (62.6%), `70` Europe (17.6%), `79` Japan (19.8%).
- Six missing `horsepower` entries require median imputation; 8 original StatLib instances with unknown MPG were already removed by Quinlan (1993).

## 9. Reproduction & Test Commands

```bash
python3.11 -m pip install -r docs/A1/requirements.txt
python3.11 -m pip check
python3.11 -m src.regression prepare-data
python3.11 -m src.regression train
pytest tests/test_regression.py -v
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/01_Regression.ipynb
```

For clean checkouts with direct UCI access, `python3.11 -m src.regression prepare-data --download` fetches raw files directly from `archive.ics.uci.edu`.

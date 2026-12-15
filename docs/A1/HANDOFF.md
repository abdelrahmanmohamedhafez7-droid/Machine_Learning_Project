# A1 Regression Track — Integration Handoff

## 1. Track Summary

- **Owner:** Arena Agent A1 (`parallel/regression`)
- **Dataset:** UCI Auto MPG (`https://archive.ics.uci.edu/dataset/9/auto-mpg`, **CC BY 4.0**)
- **Citation:** Quinlan, R. (1993). *Auto MPG* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5859H
- **Python / core versions:** Python `3.11.2`, `scikit-learn==1.9.1`, `numpy==2.4.6`, `pandas==3.1.2`, `joblib==1.6.0` (full list in `docs/A1/requirements.txt`)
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

## 4. Saved Model Artifacts & Measured Results

All six fitted pipelines are saved under `models/regression/` with manifest `models/regression/metadata.json`.

| Model ID | Display Name | Artifact | Tuned | Baseline CV RMSE | Tuned CV RMSE (± std) | CV R² | Test MAE | Test MSE | Test RMSE | Test R² | Best Hyperparameters |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `linear` | Linear Regression | `models/regression/linear.joblib` | No* | 3.4777 | 3.4777 (± 0.2240) | 0.8030 | 2.2882 | 8.3387 | 2.8877 | 0.8449 | `{}` |
| `polynomial` | Polynomial Regression | `models/regression/polynomial.joblib` | Yes | 2.9809 | 2.7695 (± 0.2328) | 0.8739 | 1.6643 | 5.7216 | 2.3920 | 0.8936 | `poly__degree=3, regressor__alpha=10.0` |
| `knn` | KNN Regressor | `models/regression/knn.joblib` | Yes | 3.1629 | 3.0025 (± 0.0795) | 0.8522 | 1.7179 | 4.7012 | 2.1682 | 0.9126 | `n_neighbors=7, p=1, weights="distance"` |
| `tree` | Decision Tree Regressor | `models/regression/tree.joblib` | Yes | 3.8848 | 3.4043 (± 0.3074) | 0.8120 | 2.0308 | 7.6363 | 2.7634 | 0.8580 | `max_depth=7, min_samples_leaf=6, min_samples_split=20` |
| `forest` | Random Forest Regressor | `models/regression/forest.joblib` | Yes | 2.9777 | 2.9222 (± 0.1012) | 0.8588 | 1.5747 | 4.5004 | 2.1214 | 0.9163 | `n_estimators=300, max_depth=12, max_features=0.7, min_samples_leaf=1` |
| **`svr`** | **Support Vector Regression** | `models/regression/svr.joblib` | Yes | 3.2947 | **2.7238 (± 0.2094)** | **0.8766** | 1.5780 | **3.9166** | **1.9790** | **0.9272** | `kernel="rbf", C=25, epsilon=0.2, gamma="scale"` |

\* OLS `LinearRegression` has no key regularization hyperparameter to tune and is retained as the interpretable baseline.

- **Best model:** `svr` (Support Vector Regression), chosen strictly by **lowest 5-fold CV RMSE on the training split** (`2.7238 mpg`).
- **Note on CV vs Test RMSE:** Every model scored slightly lower RMSE on the single 80-row test split than on 5-fold CV. With `n=80`, sampling variance makes a single split unreliable for model selection — CV remains the honest selection basis.
- **Error analysis highlight:** Cubic polynomial extrapolation over-predicted row 394 (`vw pickup`, actual `44.0 mpg`, `acceleration=24.6 s`) at `55.97 mpg` (residual `-11.97`). `svr` achieved the tightest centered residuals around `0`.

## 5. Prediction Interface for A4 Integration

Module: `src/regression.py` (no downloads or matplotlib imports at inference time; paths resolved relative to repository root).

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

## 6. Reporting Artifacts & Schemas

- `reports/regression/metrics.json` — strictly follows contract schema:
  `task`, `test_count`, `best_model_id`, `selection_basis`, `models[{id, name, metrics: {mae, mse, rmse, r2}, cv_metrics, baseline_cv_metrics, tuned, best_params, tuning_note, artifact}]`.
- `reports/regression/charts.json`:
  - `actual_vs_predicted`: `{model_id: [{actual, predicted}, ...]}` (80 points per model)
  - `residuals`: `{model_id: [{predicted, residual}, ...]}` (80 points per model; `residual = actual - predicted`)
  - `tuning_comparison`: array of `{id, name, tuned, unit, before_mae, after_mae, before_mse, after_mse, before_rmse, after_rmse, before_r2, after_r2, best_params}`
  - Extra real-data keys with explicit `units`: `model_test_comparison`, `correlation_matrix`, `distributions`, `scatter_vs_mpg`.
- `reports/regression/eda_summary.json` — summary statistics, missing counts, duplicates, origin/cylinder/year distributions, IQR outliers, correlations.
- `reports/regression/figures/` — 7 PNGs: `histograms.png`, `boxplots.png`, `scatter_features_vs_mpg.png`, `correlation_matrix.png`, `actual_vs_predicted.png`, `residuals.png`, `model_comparison_before_after.png`.
- `notebooks/01_Regression.ipynb` — executed sequentially top to bottom (13 code cells, 0 errors), matching `metrics.json` and saved pipelines.

## 7. Known Limitations

- Historical vehicles from **1970–1982** only; invalid for modern ICE, hybrid, or electric vehicles.
- Small sample size (`398` rows, `80` test rows) implies noticeable split variance.
- City-cycle MPG only; omits highway MPG, transmission, fuel type, and aerodynamics.
- Imbalanced origins: `249` USA (62.6%), `70` Europe (17.6%), `79` Japan (19.8%).
- Six missing `horsepower` entries require median imputation; 8 original StatLib instances with unknown MPG were already removed by Quinlan (1993).

## 8. Reproduction & Test Commands

```bash
python -m pip install -r docs/A1/requirements.txt
python -m src.regression prepare-data
python -m src.regression train
pytest tests/test_regression.py -v
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/01_Regression.ipynb
```

For clean checkouts with direct UCI access, `python -m src.regression prepare-data --download` fetches raw files directly from `archive.ics.uci.edu`.

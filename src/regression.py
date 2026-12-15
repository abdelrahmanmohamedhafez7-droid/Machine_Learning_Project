"""Regression track (A1) for ML Studio using the UCI Auto MPG dataset.

This module keeps the workflow intentionally simple, readable, and easy to
explain during an undergraduate oral examination:
1. Parse and normalize the raw UCI Auto MPG data file into CSV.
2. Split 80/20 (seed 42) before any imputation, encoding, scaling, or tuning.
3. Train six distinct scikit-learn pipelines (linear, polynomial, knn, tree,
   forest, svr) with 5-fold cross-validation GridSearchCV on training only.
4. Select the best model by lowest 5-fold CV RMSE, then evaluate all six on
   the untouched held-out test set (MAE, MSE, RMSE, R2).
5. Save fitted pipelines, JSON reports (metrics, charts, EDA), and plots.
6. Provide predict(features: dict, model_id: str) -> dict for inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# All paths are resolved relative to the repository root (no absolute paths).
REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data" / "regression"
RAW_DATA_PATH = DATA_DIR / "raw" / "auto-mpg.data"
RAW_NAMES_PATH = DATA_DIR / "raw" / "auto-mpg.names"
CSV_PATH = DATA_DIR / "auto_mpg.csv"
DATA_METADATA_PATH = DATA_DIR / "metadata.json"

MODELS_DIR = REPO_ROOT / "models" / "regression"
MODEL_MANIFEST_PATH = MODELS_DIR / "metadata.json"

REPORTS_DIR = REPO_ROOT / "reports" / "regression"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"
CHARTS_PATH = REPORTS_DIR / "charts.json"
EDA_SUMMARY_PATH = REPORTS_DIR / "eda_summary.json"

OFFICIAL_DATASET_PAGE = "https://archive.ics.uci.edu/dataset/9/auto-mpg"
OFFICIAL_DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
OFFICIAL_NAMES_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.names"

DATASET_LICENSE = "CC BY 4.0"
DATASET_CITATION = (
    "Quinlan, R. (1993). Auto MPG [Dataset]. UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C5859H"
)

ALL_COLUMNS = [
    "mpg",
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
    "origin",
    "car_name",
]
NUMERIC_FEATURES = [
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
]
CATEGORICAL_FEATURES = ["origin"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "mpg"
EXCLUDED_COLUMNS = ["car_name"]

ORIGIN_LABELS = {1: "USA", 2: "Europe", 3: "Japan"}
FEATURE_UNITS = {
    "mpg": "miles per gallon",
    "cylinders": "count",
    "displacement": "cubic inches",
    "horsepower": "hp",
    "weight": "lbs",
    "acceleration": "seconds (0-60 mph)",
    "model_year": "year (19xx, 70-82)",
    "origin": "region code (1=USA, 2=Europe, 3=Japan)",
}

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

MODEL_IDS = ("linear", "polynomial", "knn", "tree", "forest", "svr")
MODEL_NAMES = {
    "linear": "Linear Regression",
    "polynomial": "Polynomial Regression",
    "knn": "KNN Regressor",
    "tree": "Decision Tree Regressor",
    "forest": "Random Forest Regressor",
    "svr": "Support Vector Regression",
}

_RAW_LINE_PATTERN = re.compile(
    r'^(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+"(.*)"\s*$'
)


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_raw_dataset(
    data_url: str = OFFICIAL_DATA_URL,
    names_url: str = OFFICIAL_NAMES_URL,
    raw_data_path: Path = RAW_DATA_PATH,
    raw_names_path: Path = RAW_NAMES_PATH,
) -> None:
    """Download raw Auto MPG files from the official UCI repository.

    This helper is never called during inference. It only runs when a user
    explicitly invokes `prepare-data --download`.
    """
    raw_data_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(data_url, raw_data_path)
    urllib.request.urlretrieve(names_url, raw_names_path)


def parse_raw_auto_mpg(raw_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Parse the fixed-whitespace UCI auto-mpg.data file into a DataFrame."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Place the authentic UCI "
            "auto-mpg.data file there or run `python -m src.regression prepare-data --download`."
        )

    rows: list[tuple[str, ...]] = []
    with raw_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            match = _RAW_LINE_PATTERN.match(line)
            if not match:
                raise ValueError(f"Could not parse line {line_no} of {raw_path}: {line!r}")
            rows.append(match.groups())

    df = pd.DataFrame(rows, columns=ALL_COLUMNS)
    for col in ("mpg", "displacement", "horsepower", "weight", "acceleration"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("cylinders", "model_year", "origin"):
        df[col] = pd.to_numeric(df[col], errors="raise").astype(int)
    df["car_name"] = df["car_name"].astype(str).str.strip()
    return df


def prepare_dataset(
    raw_path: Path = RAW_DATA_PATH,
    csv_path: Path = CSV_PATH,
    metadata_path: Path = DATA_METADATA_PATH,
    names_path: Path = RAW_NAMES_PATH,
) -> pd.DataFrame:
    """Normalize raw UCI Auto MPG data into CSV and write dataset metadata."""
    df = parse_raw_auto_mpg(raw_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep missing horsepower values empty (NaN); imputation happens inside CV pipelines.
    df.to_csv(csv_path, index=False)

    metadata = {
        "dataset_name": "UCI Auto MPG",
        "official_url": OFFICIAL_DATASET_PAGE,
        "official_files": {
            "auto-mpg.data": OFFICIAL_DATA_URL,
            "auto-mpg.names": OFFICIAL_NAMES_URL,
        },
        "license": DATASET_LICENSE,
        "citation": DATASET_CITATION,
        "provenance_note": (
            "Raw files preserved in data/regression/raw/ match the canonical UCI "
            "Auto MPG distribution (398 rows, 30,286 bytes, 6 missing '?' horsepower "
            "entries). In the sandboxed build environment where archive.ics.uci.edu "
            "was outside the allowed host list, identical raw files were fetched via "
            "GitHub API and verified by identical SHA-256 across independent mirrors "
            "(curran/data, WinVector/PDSwR2, TorchUQ/torchuq for auto-mpg.data; "
            "WinVector/PDSwR2, dlab-berkeley/Python-Machine-Learning for auto-mpg.names) "
            "and cross-checked row-by-row across all 8 numeric columns against "
            "mwaskom/seaborn-data/mpg.csv."
        ),
        "raw_files": {
            "auto-mpg.data": {
                "path": str(raw_path.relative_to(REPO_ROOT)),
                "size_bytes": raw_path.stat().st_size,
                "sha256": sha256_file(raw_path),
            },
            "auto-mpg.names": {
                "path": str(names_path.relative_to(REPO_ROOT)) if names_path.exists() else None,
                "size_bytes": names_path.stat().st_size if names_path.exists() else None,
                "sha256": sha256_file(names_path) if names_path.exists() else None,
            },
        },
        "normalized_csv": {
            "path": str(csv_path.relative_to(REPO_ROOT)),
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "column_names": list(df.columns),
            "sha256": sha256_file(csv_path),
        },
        "schema": {
            "target": TARGET_COLUMN,
            "features": FEATURE_COLUMNS,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "excluded_from_modeling": EXCLUDED_COLUMNS,
            "units": FEATURE_UNITS,
            "origin_mapping": {str(k): v for k, v in ORIGIN_LABELS.items()},
        },
        "quality_checks": {
            "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
            "exact_duplicate_rows": int(df.duplicated().sum()),
            "duplicate_feature_rows": int(df.duplicated(subset=FEATURE_COLUMNS).sum()),
            "unique_car_names": int(df["car_name"].nunique()),
        },
        "limitations": [
            "Historical vehicles from model years 1970-1982 only; does not represent modern engines, hybrids, or EVs.",
            "Small dataset (398 rows, 80 test rows); single-split test metrics carry noticeable sampling variance.",
            "City-cycle EPA ratings only; excludes highway MPG, transmission type, fuel type, and aerodynamics.",
            "Six missing horsepower values require imputation (median fit on training split only).",
            "Heavy regional skew: 249 USA (62.6%), 70 Europe (17.6%), 79 Japan (19.8%).",
            "8 instances from the original StatLib release had unknown MPG and were already removed by Quinlan (1993).",
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return df


def load_dataset(csv_path: Path = CSV_PATH) -> pd.DataFrame:
    """Load the normalized Auto MPG CSV file."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Normalized dataset not found at {csv_path}. "
            "Run `python -m src.regression prepare-data` first."
        )
    return pd.read_csv(csv_path)


def compute_iqr_outliers(series: pd.Series) -> dict[str, Any]:
    """Identify outliers using the standard 1.5 * IQR rule."""
    clean = series.dropna().astype(float)
    q1 = float(clean.quantile(0.25))
    q3 = float(clean.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    mask = (clean < lower) | (clean > upper)
    outlier_vals = [round(float(v), 4) for v in clean[mask].tolist()]
    return {
        "q1": round(q1, 4),
        "median": round(float(clean.median()), 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_fence": round(lower, 4),
        "upper_fence": round(upper, 4),
        "min": round(float(clean.min()), 4),
        "max": round(float(clean.max()), 4),
        "outlier_count": int(mask.sum()),
        "outlier_values": outlier_vals,
    }


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Build a JSON-serializable EDA summary of the Auto MPG dataset."""
    numeric_cols = [TARGET_COLUMN] + FEATURE_COLUMNS
    describe = {}
    for col in numeric_cols:
        s = df[col].dropna().astype(float)
        describe[col] = {
            "count": int(s.count()),
            "missing": int(df[col].isna().sum()),
            "mean": round(float(s.mean()), 4),
            "std": round(float(s.std(ddof=1)), 4),
            "min": round(float(s.min()), 4),
            "q25": round(float(s.quantile(0.25)), 4),
            "median": round(float(s.median()), 4),
            "q75": round(float(s.quantile(0.75)), 4),
            "max": round(float(s.max()), 4),
        }

    corr_df = df[numeric_cols].corr(method="pearson")
    outliers = {col: compute_iqr_outliers(df[col]) for col in numeric_cols}
    missing_hp_rows = df[df["horsepower"].isna()][
        ["mpg", "cylinders", "displacement", "weight", "acceleration", "model_year", "origin", "car_name"]
    ].to_dict(orient="records")

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
        "missing_horsepower_rows": missing_hp_rows,
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicate_feature_rows": int(df.duplicated(subset=FEATURE_COLUMNS).sum()),
        "unique_car_names": int(df["car_name"].nunique()),
        "origin_counts": {
            ORIGIN_LABELS[int(k)]: int(v)
            for k, v in df["origin"].value_counts().sort_index().items()
        },
        "cylinders_counts": {
            str(int(k)): int(v)
            for k, v in df["cylinders"].value_counts().sort_index().items()
        },
        "model_year_counts": {
            str(int(k)): int(v)
            for k, v in df["model_year"].value_counts().sort_index().items()
        },
        "describe": describe,
        "iqr_outliers": outliers,
        "correlation_with_mpg": {
            col: round(float(corr_df.loc[col, TARGET_COLUMN]), 4)
            for col in FEATURE_COLUMNS
        },
        "correlation_matrix": {
            "features": numeric_cols,
            "values": [
                [round(float(val), 4) for val in row]
                for row in corr_df.to_numpy()
            ],
        },
    }


def split_data(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform the reproducible 80/20 train/test split using only the 7 features."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(float).copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def build_preprocessor(scale_numeric: bool, drop_first_origin: bool) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer fit only on training data.

    - Numeric features: median imputation, plus optional StandardScaler.
    - Origin (1=USA, 2=Europe, 3=Japan): mode imputation + OneHotEncoder so
      the model does not treat region IDs as an ordered numeric scale.
    """
    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median")),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    categories=[[1, 2, 3]],
                    drop="first" if drop_first_origin else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(steps=numeric_steps), NUMERIC_FEATURES),
            ("origin", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_model_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Construct the six baseline scikit-learn regression pipelines."""
    return {
        "linear": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True, drop_first_origin=True)),
                ("regressor", LinearRegression()),
            ]
        ),
        "polynomial": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True, drop_first_origin=True)),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("poly_scaler", StandardScaler()),
                # Ridge L2 regularization prevents higher-degree terms from exploding.
                ("regressor", Ridge(alpha=1.0)),
            ]
        ),
        "knn": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True, drop_first_origin=False)),
                ("regressor", KNeighborsRegressor()),
            ]
        ),
        "tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False, drop_first_origin=False)),
                ("regressor", DecisionTreeRegressor(random_state=random_state)),
            ]
        ),
        "forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False, drop_first_origin=False)),
                ("regressor", RandomForestRegressor(random_state=random_state)),
            ]
        ),
        "svr": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True, drop_first_origin=False)),
                ("regressor", SVR()),
            ]
        ),
    }


def get_param_grids() -> dict[str, dict[str, list[Any]] | list[dict[str, list[Any]]]]:
    """Return compact, interpretable GridSearchCV grids for tunable models."""
    return {
        "polynomial": {
            "poly__degree": [1, 2, 3],
            "regressor__alpha": [0.1, 1.0, 10.0, 25.0, 50.0, 100.0],
        },
        "knn": {
            "regressor__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
            "regressor__weights": ["uniform", "distance"],
            "regressor__p": [1, 2],
        },
        "tree": {
            "regressor__max_depth": [3, 5, 7, 9, None],
            "regressor__min_samples_split": [2, 5, 10, 20],
            "regressor__min_samples_leaf": [1, 2, 4, 6],
        },
        "forest": {
            "regressor__n_estimators": [100, 200, 300],
            "regressor__max_depth": [None, 8, 12, 16],
            "regressor__min_samples_leaf": [1, 2, 4],
            "regressor__max_features": [1.0, "sqrt", 0.7],
        },
        "svr": [
            {
                "regressor__kernel": ["rbf"],
                "regressor__C": [1, 5, 10, 25, 50, 100],
                "regressor__epsilon": [0.1, 0.2, 0.5, 1.0],
                "regressor__gamma": ["scale", "auto"],
            },
            {
                "regressor__kernel": ["linear"],
                "regressor__C": [0.1, 1, 5, 10, 50],
                "regressor__epsilon": [0.1, 0.2, 0.5, 1.0],
            },
        ],
    }


def compute_regression_metrics(y_true: np.ndarray | pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 as plain Python floats."""
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "mse": round(mse, 4),
        "rmse": round(float(math.sqrt(mse)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def evaluate_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: KFold,
) -> dict[str, float]:
    """Compute 5-fold cross-validation metrics strictly on the training split."""
    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "mse": "neg_mean_squared_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        n_jobs=1,
    )
    return {
        "mae": round(float(-scores["test_mae"].mean()), 4),
        "mse": round(float(-scores["test_mse"].mean()), 4),
        "rmse": round(float(-scores["test_rmse"].mean()), 4),
        "rmse_std": round(float(scores["test_rmse"].std()), 4),
        "r2": round(float(scores["test_r2"].mean()), 4),
    }


def build_charts_payload(
    df: pd.DataFrame,
    eda_summary: dict[str, Any],
    model_entries: list[dict[str, Any]],
    actual_vs_predicted: dict[str, list[dict[str, float]]],
    residuals: dict[str, list[dict[str, float]]],
    tuning_comparison: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble reports/regression/charts.json with real data and clear units."""
    distributions: dict[str, dict[str, Any]] = {}
    scatter_vs_mpg: dict[str, list[dict[str, float | None]]] = {}

    for col in [TARGET_COLUMN] + FEATURE_COLUMNS:
        clean = df[col].dropna().astype(float)
        counts, bin_edges = np.histogram(clean, bins="auto")
        distributions[col] = {
            "unit": FEATURE_UNITS[col],
            "bin_edges": [round(float(e), 4) for e in bin_edges.tolist()],
            "counts": [int(c) for c in counts.tolist()],
            "boxplot": eda_summary["iqr_outliers"][col],
        }

    for col in FEATURE_COLUMNS:
        points = []
        for x_val, y_val in zip(df[col].tolist(), df[TARGET_COLUMN].tolist()):
            if pd.isna(x_val):
                continue
            points.append({"x": round(float(x_val), 4), "y": round(float(y_val), 4)})
        scatter_vs_mpg[col] = points

    return {
        "task": "regression",
        "target": TARGET_COLUMN,
        "units": FEATURE_UNITS,
        "actual_vs_predicted": actual_vs_predicted,
        "residuals": residuals,
        "tuning_comparison": tuning_comparison,
        "model_test_comparison": [
            {
                "id": entry["id"],
                "name": entry["name"],
                **entry["metrics"],
            }
            for entry in model_entries
        ],
        "correlation_matrix": eda_summary["correlation_matrix"],
        "distributions": distributions,
        "scatter_vs_mpg": scatter_vs_mpg,
    }


def generate_plots(
    df: pd.DataFrame,
    metrics_report: dict[str, Any],
    charts_data: dict[str, Any],
    figures_dir: Path = FIGURES_DIR,
) -> list[str]:
    """Render all EDA and evaluation plots to PNG files."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_files: list[str] = []

    numeric_cols = [TARGET_COLUMN] + FEATURE_COLUMNS

    # 1. Histograms of target and all 7 input features
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.flat, numeric_cols):
        show_kde = col not in ("origin", "cylinders", "model_year")
        sns.histplot(df[col].dropna(), kde=show_kde, ax=ax, color="#2563eb", edgecolor="white")
        ax.set_title(f"{col}")
        ax.set_xlabel(FEATURE_UNITS[col])
        ax.set_ylabel("Count")
    fig.suptitle("UCI Auto MPG — Feature and Target Distributions", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = figures_dir / "histograms.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved_files.append(str(path.relative_to(REPO_ROOT)))

    # 2. Box plots for outlier inspection
    continuous_cols = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
    origin_order = [ORIGIN_LABELS[k] for k in (1, 2, 3)]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, col in zip(axes.flat, continuous_cols):
        sns.boxplot(x=df[col].dropna(), ax=ax, color="#0ea5e9")
        ax.set_title(col)
        ax.set_xlabel(FEATURE_UNITS[col])
    # Last subplot: MPG by Origin
    origin_df = df[["mpg", "origin"]].copy()
    origin_df["origin_name"] = origin_df["origin"].map(ORIGIN_LABELS)
    sns.boxplot(data=origin_df, x="origin_name", y="mpg", order=origin_order, ax=axes.flat[-1], color="#14b8a6")
    axes.flat[-1].set_title("mpg by origin")
    axes.flat[-1].set_xlabel("Origin")
    axes.flat[-1].set_ylabel("miles per gallon")
    fig.suptitle("UCI Auto MPG — Box Plots & Outlier Inspection", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = figures_dir / "boxplots.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved_files.append(str(path.relative_to(REPO_ROOT)))

    # 3. Scatter plots of features vs MPG
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, col in zip(axes.flat, FEATURE_COLUMNS):
        plot_df = df[[col, "mpg"]].dropna()
        if col == "origin":
            plot_df = plot_df.assign(origin_name=plot_df["origin"].map(ORIGIN_LABELS))
            sns.stripplot(
                data=plot_df,
                x="origin_name",
                y="mpg",
                order=origin_order,
                ax=ax,
                alpha=0.65,
                color="#f97316",
                jitter=0.2,
            )
            ax.set_xlabel("Origin")
        else:
            sns.scatterplot(data=plot_df, x=col, y="mpg", ax=ax, alpha=0.65, s=30, color="#2563eb")
            ax.set_xlabel(f"{col} ({FEATURE_UNITS[col]})")
        ax.set_title(f"{col} vs mpg")
        ax.set_ylabel("mpg")
    axes.flat[-1].axis("off")
    fig.suptitle("UCI Auto MPG — Input Features vs MPG", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = figures_dir / "scatter_features_vs_mpg.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved_files.append(str(path.relative_to(REPO_ROOT)))

    # 4. Correlation matrix heatmap
    corr = df[numeric_cols].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        ax=ax,
    )
    ax.set_title("UCI Auto MPG — Pearson Correlation Matrix", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = figures_dir / "correlation_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved_files.append(str(path.relative_to(REPO_ROOT)))

    # 5. Actual vs Predicted (all 6 models on untouched test set)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    for ax, model_entry in zip(axes.flat, metrics_report["models"]):
        mid = model_entry["id"]
        pts = charts_data["actual_vs_predicted"][mid]
        actual = [p["actual"] for p in pts]
        pred = [p["predicted"] for p in pts]
        lo = min(min(actual), min(pred)) - 1
        hi = max(max(actual), max(pred)) + 1
        ax.scatter(actual, pred, alpha=0.75, s=36, color="#2563eb", edgecolor="white", linewidth=0.4)
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="#ef4444", linewidth=1.3, label="Ideal (y = x)")
        m = model_entry["metrics"]
        star = " [BEST CV]" if mid == metrics_report["best_model_id"] else ""
        ax.set_title(f"{model_entry['name']}{star}\nRMSE={m['rmse']:.2f}, R²={m['r2']:.3f}")
        ax.set_xlabel("Actual MPG")
        ax.set_ylabel("Predicted MPG")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Held-Out Test Set (n=80) — Actual vs Predicted MPG", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = figures_dir / "actual_vs_predicted.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved_files.append(str(path.relative_to(REPO_ROOT)))

    # 6. Residual plots (all 6 models on untouched test set)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.5))
    for ax, model_entry in zip(axes.flat, metrics_report["models"]):
        mid = model_entry["id"]
        pts = charts_data["residuals"][mid]
        pred = [p["predicted"] for p in pts]
        res = [p["residual"] for p in pts]
        ax.scatter(pred, res, alpha=0.75, s=36, color="#0d9488", edgecolor="white", linewidth=0.4)
        ax.axhline(0, linestyle="--", color="#ef4444", linewidth=1.3)
        m = model_entry["metrics"]
        ax.set_title(f"{model_entry['name']}\nMAE={m['mae']:.2f}, RMSE={m['rmse']:.2f}")
        ax.set_xlabel("Predicted MPG")
        ax.set_ylabel("Residual (Actual - Predicted MPG)")
    fig.suptitle("Held-Out Test Set (n=80) — Residuals vs Predicted MPG", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = figures_dir / "residuals.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved_files.append(str(path.relative_to(REPO_ROOT)))

    # 7. Model comparison: 5-fold CV RMSE before vs after tuning + held-out test RMSE
    tc = charts_data["tuning_comparison"]
    labels = [row["name"].replace(" Regressor", "").replace(" Regression", "") for row in tc]
    x = np.arange(len(labels))
    width = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    before_vals = [row["before_rmse"] for row in tc]
    after_vals = [row["after_rmse"] for row in tc]
    bars1 = ax1.bar(x - width / 2, before_vals, width, label="Baseline (default)", color="#94a3b8")
    bars2 = ax1.bar(x + width / 2, after_vals, width, label="Tuned (GridSearchCV)", color="#2563eb")
    ax1.bar_label(bars1, fmt="%.2f", fontsize=8, padding=2)
    ax1.bar_label(bars2, fmt="%.2f", fontsize=8, padding=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_ylim(0, max(before_vals + after_vals) * 1.26)
    ax1.set_ylabel("5-Fold CV RMSE (mpg) — lower is better")
    ax1.set_title("Training 5-Fold CV RMSE: Before vs After Tuning")
    ax1.legend(loc="upper center", ncol=2, frameon=True)

    test_vals = [entry["metrics"]["rmse"] for entry in metrics_report["models"]]
    colors = [
        "#16a34a" if entry["id"] == metrics_report["best_model_id"] else "#0ea5e9"
        for entry in metrics_report["models"]
    ]
    bars3 = ax2.bar(x, test_vals, 0.55, color=colors)
    ax2.bar_label(bars3, fmt="%.2f", fontsize=8, padding=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.set_ylim(0, max(test_vals) * 1.18)
    ax2.set_ylabel("Held-Out Test RMSE (mpg) — lower is better")
    ax2.set_title("Untouched Test Set RMSE (green = best CV model)")
    fig.suptitle("UCI Auto MPG — Model Comparison", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = figures_dir / "model_comparison_before_after.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved_files.append(str(path.relative_to(REPO_ROOT)))

    return saved_files


def train_and_evaluate(
    csv_path: Path = CSV_PATH,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    save_artifacts: bool = True,
    make_plots: bool = True,
) -> dict[str, Any]:
    """Train all six models on the 80% split, select by CV, evaluate on 20% test."""
    df = load_dataset(csv_path)
    eda_summary = compute_eda_summary(df)
    X_train, X_test, y_train, y_test = split_data(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    pipelines = build_model_pipelines(random_state=RANDOM_STATE)
    param_grids = get_param_grids()

    model_entries: list[dict[str, Any]] = []
    actual_vs_predicted: dict[str, list[dict[str, float]]] = {}
    residuals: dict[str, list[dict[str, float]]] = {}
    tuning_comparison: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}

    for model_id in MODEL_IDS:
        base_pipeline = pipelines[model_id]
        baseline_cv = evaluate_cv(base_pipeline, X_train, y_train, cv)

        if model_id in param_grids:
            search = GridSearchCV(
                estimator=base_pipeline,
                param_grid=param_grids[model_id],
                scoring="neg_root_mean_squared_error",
                cv=cv,
                refit=True,
                n_jobs=1,
            )
            search.fit(X_train, y_train)
            best_pipeline = search.best_estimator_
            best_params = dict(search.best_params_)
            tuned_cv = evaluate_cv(best_pipeline, X_train, y_train, cv)
            tuned = True
            tuning_note = "Selected by lowest 5-fold CV RMSE via GridSearchCV on training split only."
        else:
            best_pipeline = base_pipeline.fit(X_train, y_train)
            best_params = {}
            tuned_cv = dict(baseline_cv)
            tuned = False
            tuning_note = (
                "OLS Linear Regression has no key regularization hyperparameter to tune; "
                "reported as the interpretable baseline."
            )

        fitted_models[model_id] = best_pipeline
        test_pred = best_pipeline.predict(X_test)
        test_metrics = compute_regression_metrics(y_test, test_pred)

        artifact_rel = str((models_dir / f"{model_id}.joblib").relative_to(REPO_ROOT))
        model_entries.append(
            {
                "id": model_id,
                "name": MODEL_NAMES[model_id],
                "metrics": test_metrics,
                "cv_metrics": tuned_cv,
                "baseline_cv_metrics": baseline_cv,
                "tuned": tuned,
                "best_params": best_params,
                "tuning_note": tuning_note,
                "artifact": artifact_rel,
            }
        )

        actual_vs_predicted[model_id] = [
            {"actual": round(float(a), 4), "predicted": round(float(p), 4)}
            for a, p in zip(y_test.to_numpy(), test_pred)
        ]
        residuals[model_id] = [
            {"predicted": round(float(p), 4), "residual": round(float(a - p), 4)}
            for a, p in zip(y_test.to_numpy(), test_pred)
        ]
        tuning_comparison.append(
            {
                "id": model_id,
                "name": MODEL_NAMES[model_id],
                "tuned": tuned,
                "unit": "mpg",
                "before_mae": baseline_cv["mae"],
                "after_mae": tuned_cv["mae"],
                "before_mse": baseline_cv["mse"],
                "after_mse": tuned_cv["mse"],
                "before_rmse": baseline_cv["rmse"],
                "after_rmse": tuned_cv["rmse"],
                "before_r2": baseline_cv["r2"],
                "after_r2": tuned_cv["r2"],
                "best_params": best_params,
            }
        )

    # Select best model strictly by training CV mean RMSE (never by held-out test metrics).
    best_entry = min(model_entries, key=lambda entry: entry["cv_metrics"]["rmse"])
    metrics_report = {
        "task": "regression",
        "dataset": "UCI Auto MPG",
        "license": DATASET_LICENSE,
        "train_count": int(len(X_train)),
        "test_count": int(len(X_test)),
        "random_state": RANDOM_STATE,
        "cv_folds": CV_FOLDS,
        "best_model_id": best_entry["id"],
        "selection_basis": (
            "Lowest 5-fold cross-validation RMSE on the training split "
            f"(n={len(X_train)}, seed={RANDOM_STATE}); held-out test set "
            f"(n={len(X_test)}) was never used for preprocessing or tuning."
        ),
        "features": FEATURE_COLUMNS,
        "excluded_features": EXCLUDED_COLUMNS,
        "target": TARGET_COLUMN,
        "models": model_entries,
    }

    charts_data = build_charts_payload(
        df=df,
        eda_summary=eda_summary,
        model_entries=model_entries,
        actual_vs_predicted=actual_vs_predicted,
        residuals=residuals,
        tuning_comparison=tuning_comparison,
    )

    saved_plots: list[str] = []
    if save_artifacts:
        models_dir.mkdir(parents=True, exist_ok=True)
        for model_id, pipeline in fitted_models.items():
            joblib.dump(pipeline, models_dir / f"{model_id}.joblib")

        manifest = {
            "task": "regression",
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "joblib_version": joblib.__version__,
            "python_version": sys.version.split()[0],
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "features": FEATURE_COLUMNS,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "target": TARGET_COLUMN,
            "best_model_id": best_entry["id"],
            "models": {
                entry["id"]: {
                    "name": entry["name"],
                    "file": f"{entry['id']}.joblib",
                    "cv_rmse": entry["cv_metrics"]["rmse"],
                    "test_rmse": entry["metrics"]["rmse"],
                    "test_r2": entry["metrics"]["r2"],
                }
                for entry in model_entries
            },
        }
        (models_dir / "metadata.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "metrics.json").write_text(
            json.dumps(metrics_report, indent=2) + "\n", encoding="utf-8"
        )
        (reports_dir / "charts.json").write_text(
            json.dumps(charts_data, indent=2) + "\n", encoding="utf-8"
        )
        (reports_dir / "eda_summary.json").write_text(
            json.dumps(eda_summary, indent=2) + "\n", encoding="utf-8"
        )

        if make_plots:
            saved_plots = generate_plots(df, metrics_report, charts_data, figures_dir=figures_dir)

    return {
        "metrics": metrics_report,
        "charts": charts_data,
        "eda": eda_summary,
        "plots": saved_plots,
    }


def _to_finite_float(name: str, value: Any, allow_none: bool = False) -> float:
    """Convert a JSON/Python scalar to a finite float, rejecting booleans/strings."""
    if value is None:
        if allow_none:
            return float("nan")
        raise ValueError(f"Feature '{name}' cannot be null.")
    if isinstance(value, bool):
        raise ValueError(f"Feature '{name}' must be numeric, not boolean.")
    if not isinstance(value, (int, float, np.number)):
        raise ValueError(f"Feature '{name}' must be numeric, got {type(value).__name__}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Feature '{name}' must be a finite number, got {value!r}.")
    return num


def validate_features(features: dict[str, Any]) -> pd.DataFrame:
    """Validate an inference payload and return a 1-row DataFrame in contract order."""
    if not isinstance(features, dict):
        raise ValueError("features must be a dict containing the 7 Auto MPG input features.")

    missing = [col for col in FEATURE_COLUMNS if col not in features]
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")

    cleaned: dict[str, float] = {}
    for col in NUMERIC_FEATURES:
        # Horsepower has 6 missing values in UCI Auto MPG, so allow None (median-imputed).
        val = _to_finite_float(col, features[col], allow_none=(col == "horsepower"))
        if not math.isnan(val) and val <= 0:
            raise ValueError(f"Feature '{col}' must be positive, got {val}.")
        cleaned[col] = val

    origin_val = _to_finite_float("origin", features["origin"], allow_none=False)
    if origin_val not in (1.0, 2.0, 3.0):
        raise ValueError(
            "Feature 'origin' must be 1 (USA), 2 (Europe), or 3 (Japan), "
            f"got {features['origin']!r}."
        )
    cleaned["origin"] = int(origin_val)

    return pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)


def get_model_path(model_id: str, models_dir: Path = MODELS_DIR) -> Path:
    """Validate model_id and return its expected saved pipeline path."""
    if model_id not in MODEL_IDS:
        raise ValueError(
            f"Unknown regression model_id '{model_id}'. Valid options: {', '.join(MODEL_IDS)}."
        )
    return models_dir / f"{model_id}.joblib"


def load_model(model_id: str, models_dir: Path = MODELS_DIR) -> Pipeline:
    """Load a saved scikit-learn pipeline without triggering any download."""
    model_path = get_model_path(model_id, models_dir=models_dir)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model artifact not found for '{model_id}' at {model_path}. "
            "Run `python -m src.regression train` to generate model artifacts."
        )
    return joblib.load(model_path)


def predict(features: dict[str, Any], model_id: str) -> dict[str, Any]:
    """Predict city-cycle MPG for a single vehicle using a saved pipeline.

    Contract interface:
        predict(features: dict, model_id: str) -> {"model_id": str, "prediction": float}
    """
    row = validate_features(features)
    pipeline = load_model(model_id)
    prediction = float(pipeline.predict(row)[0])
    if not math.isfinite(prediction):
        raise ValueError(f"Model '{model_id}' produced a non-finite prediction.")
    return {
        "model_id": model_id,
        "prediction": round(prediction, 4),
    }


def _print_summary(metrics_report: dict[str, Any]) -> None:
    """Print a readable summary table of CV and held-out test results."""
    print(f"Best model (by 5-fold CV RMSE): {metrics_report['best_model_id']}")
    print(
        f"{'ID':<12} {'CV RMSE':>9} {'CV R2':>8} | "
        f"{'MAE':>7} {'MSE':>8} {'RMSE':>7} {'R2':>7}  {'Tuned':<5}"
    )
    print("-" * 74)
    for entry in metrics_report["models"]:
        cv = entry["cv_metrics"]
        m = entry["metrics"]
        mark = "*" if entry["id"] == metrics_report["best_model_id"] else " "
        print(
            f"{entry['id'] + mark:<12} {cv['rmse']:>9.4f} {cv['r2']:>8.4f} | "
            f"{m['mae']:>7.4f} {m['mse']:>8.4f} {m['rmse']:>7.4f} {m['r2']:>7.4f}  "
            f"{'yes' if entry['tuned'] else 'no':<5}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ML Studio A1 — Regression CLI (UCI Auto MPG)")
    sub = parser.add_subparsers(dest="command")

    p_prep = sub.add_parser("prepare-data", help="Normalize raw auto-mpg.data into CSV + metadata.")
    p_prep.add_argument(
        "--download",
        action="store_true",
        help="Attempt to download raw files from archive.ics.uci.edu before normalizing.",
    )

    p_train = sub.add_parser("train", help="Train, tune, evaluate, and save all six models.")
    p_train.add_argument("--no-plots", action="store_true", help="Skip generating PNG plots.")

    p_all = sub.add_parser("all", help="Prepare dataset CSV and run full training/evaluation.")
    p_all.add_argument("--no-plots", action="store_true", help="Skip generating PNG plots.")

    p_pred = sub.add_parser("predict", help="Run a single JSON prediction using a saved model.")
    p_pred.add_argument("--model", required=True, choices=MODEL_IDS)
    p_pred.add_argument("--features-json", required=True, help="JSON object with 7 features.")

    args = parser.parse_args(argv)
    command = args.command or "all"

    if command == "prepare-data":
        if getattr(args, "download", False):
            download_raw_dataset()
        df = prepare_dataset()
        print(f"Prepared {CSV_PATH.relative_to(REPO_ROOT)} with shape {df.shape}")
        return 0

    if command == "train":
        result = train_and_evaluate(save_artifacts=True, make_plots=not args.no_plots)
        _print_summary(result["metrics"])
        return 0

    if command == "all":
        prepare_dataset()
        result = train_and_evaluate(save_artifacts=True, make_plots=not args.no_plots)
        _print_summary(result["metrics"])
        return 0

    if command == "predict":
        payload = json.loads(args.features_json)
        print(json.dumps(predict(payload, args.model), indent=2))
        return 0

    parser.error(f"Unknown command: {command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

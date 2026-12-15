"""Palmer Penguins classification: data, training, reports and real inference.

Run from the repository root with Python 3.11:
    python -m src.classification verify-dependencies
    python -m src.classification download
    python -m src.classification train
    python -m src.classification predict --model logistic --features '{...}'
    python -m src.classification hashes

Only the explicit download command accesses the network. Training and inference
use local artifacts; inference never downloads data or fits a model.
"""

import argparse
import hashlib
import json
import math
import sys
import urllib.request
from importlib import metadata
from itertools import combinations
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # The CLI and tests must also work without a display.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "classification"
MODEL_DIR = ROOT / "models" / "classification"
REPORT_DIR = ROOT / "reports" / "classification"
DATA_PATH = DATA_DIR / "penguins.csv"
RAW_PATH = DATA_DIR / "penguins_raw.csv"
LICENSE_PATH = DATA_DIR / "LICENSE.md"

SEED = 42
N_FOLDS = 5
TEST_SIZE = 0.20
FEATURES = ("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")
LABELS = ("Adelie", "Chinstrap", "Gentoo")
COLUMNS = ("species", "island", *FEATURES, "sex", "year")
MODEL_IDS = ("logistic", "knn", "tree", "forest", "naive_bayes", "svm")
MODEL_NAMES = {
    "logistic": "Logistic Regression",
    "knn": "K-Nearest Neighbors",
    "tree": "Decision Tree",
    "forest": "Random Forest",
    "naive_bayes": "Gaussian Naive Bayes",
    "svm": "Support Vector Machine",
}
METRICS = ("accuracy", "precision_macro", "recall_macro", "f1_macro")
SCORING = {
    "accuracy": "accuracy",
    "precision_macro": make_scorer(precision_score, average="macro", labels=LABELS, zero_division=0),
    "recall_macro": make_scorer(recall_score, average="macro", labels=LABELS, zero_division=0),
    "f1_macro": make_scorer(f1_score, average="macro", labels=LABELS, zero_division=0),
}
SELECTION_BASIS = (
    "Highest mean stratified 5-fold training CV macro F1 (shuffle=True, seed=42); "
    "exact ties resolve by model order: logistic, knn, tree, forest, naive_bayes, svm. "
    "The held-out test set is never used for selection."
)
TUNING_PROTOCOL = {
    "metric": "f1_macro",
    "partition": "training",
    "protocol": "stratified 5-fold cross-validation",
    "seed": SEED,
}
PRIMARY_ARTIFACTS = (
    "data/classification/penguins_raw.csv",
    "data/classification/penguins.csv",
    "data/classification/LICENSE.md",
    "docs/A2/requirements.txt",
    "docs/A2/execute_notebook.py",
    "docs/A2/compare_environments.py",
    "docs/A2/HANDOFF.md",
    "src/classification.py",
    "tests/test_classification.py",
    *(f"models/classification/{model_id}.joblib" for model_id in MODEL_IDS),
    "notebooks/02_Classification.ipynb",
    "reports/classification/metrics.json",
    "reports/classification/charts.json",
    "reports/classification/classification_reports.json",
    "reports/classification/classification_reports.txt",
    "reports/classification/dataset.json",
    "reports/classification/split.json",
    "reports/classification/training_details.json",
    "reports/classification/dependency_versions.json",
    "reports/classification/dependency_check.txt",
    "reports/classification/environment_comparison.json",
    "reports/classification/notebook_execution.txt",
    "reports/classification/test_results.txt",
    "reports/classification/class_distribution.png",
    "reports/classification/feature_histograms.png",
    "reports/classification/feature_boxplots.png",
    "reports/classification/scatter_plots.png",
    "reports/classification/correlation_heatmap.png",
    "reports/classification/confusion_matrices.png",
    "reports/classification/tuning_comparison.png",
)
COLORS = {"Adelie": "#2563EB", "Chinstrap": "#D97706", "Gentoo": "#0F766E"}
FEATURE_UNITS = {"bill_length_mm": "mm", "bill_depth_mm": "mm", "flipper_length_mm": "mm", "body_mass_g": "g"}
FEATURE_TITLES = {
    "bill_length_mm": "Bill length (mm)",
    "bill_depth_mm": "Bill depth (mm)",
    "flipper_length_mm": "Flipper length (mm)",
    "body_mass_g": "Body mass (g)",
}

SOURCE = {
    "name": "Palmer Penguins (palmerpenguins 0.1.1)",
    "project_url": "https://allisonhorst.github.io/palmerpenguins/",
    "repository": "https://github.com/allisonhorst/palmerpenguins",
    "commit": "8957207b78d6ccd1b4654a9dd9c9041b657478ab",
    "csv_url": "https://github.com/allisonhorst/palmerpenguins/blob/8957207b78d6ccd1b4654a9dd9c9041b657478ab/inst/extdata/penguins.csv",
    "download_url": "https://api.github.com/repos/allisonhorst/palmerpenguins/contents/inst/extdata/penguins.csv?ref=8957207b78d6ccd1b4654a9dd9c9041b657478ab",
    "license": "CC0 1.0 Universal",
    "license_url": "https://github.com/allisonhorst/palmerpenguins/blob/8957207b78d6ccd1b4654a9dd9c9041b657478ab/LICENSE.md",
    "license_download_url": "https://api.github.com/repos/allisonhorst/palmerpenguins/contents/LICENSE.md?ref=8957207b78d6ccd1b4654a9dd9c9041b657478ab",
    "sha256": "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93",
    "license_sha256": "8e2c443dd9aea6fcd6c293dbf66935bd5ef502fc0ca9b466c773cf9316d5e04c",
    "data_collectors": "Dr. Kristen Gorman and the Palmer Station Long Term Ecological Research (LTER) Program",
    "package_authors": ["Allison Horst", "Alison Hill", "Kristen Gorman"],
    "documentation_url": "https://github.com/allisonhorst/palmerpenguins/blob/8957207b78d6ccd1b4654a9dd9c9041b657478ab/man/penguins.Rd",
    "doi": "10.1371/journal.pone.0090081",
}

COLUMN_DESCRIPTIONS = {
    "species": {
        "type": "categorical",
        "role": "target",
        "description": "Penguin species: Adelie (Pygoscelis adeliae), Chinstrap (Pygoscelis antarcticus), Gentoo (Pygoscelis papua). The official CSV spells Adelie without an accent.",
    },
    "island": {
        "type": "categorical",
        "role": "metadata only; never a feature",
        "description": "Palmer Archipelago island: Biscoe, Dream or Torgersen.",
    },
    "bill_length_mm": {
        "type": "numeric",
        "unit": "mm",
        "role": "feature",
        "description": "Culmen (bill) length in millimeters.",
    },
    "bill_depth_mm": {
        "type": "numeric",
        "unit": "mm",
        "role": "feature",
        "description": "Culmen (bill) depth in millimeters.",
    },
    "flipper_length_mm": {
        "type": "integer",
        "unit": "mm",
        "role": "feature",
        "description": "Flipper length in millimeters.",
    },
    "body_mass_g": {"type": "integer", "unit": "g", "role": "feature", "description": "Body mass in grams."},
    "sex": {
        "type": "categorical",
        "role": "metadata only; never a feature",
        "description": "Recorded penguin sex: female or male; missing values are retained.",
    },
    "year": {
        "type": "integer",
        "unit": "calendar year",
        "role": "metadata only; never a feature",
        "description": "Study year: 2007, 2008 or 2009.",
    },
}

# Only these defaults are varied during search. All pipelines are fitted from scratch.
PARAM_GRIDS = {
    "logistic": {"classifier__C": [0.1, 1.0, 10.0], "classifier__class_weight": [None, "balanced"]},
    "knn": {"classifier__n_neighbors": [3, 5, 7, 9], "classifier__weights": ["uniform", "distance"]},
    "tree": {"classifier__max_depth": [None, 3, 5, 7], "classifier__min_samples_leaf": [1, 2, 4]},
    "forest": {
        "classifier__n_estimators": [100, 200],
        "classifier__max_depth": [None, 6, 10],
        "classifier__min_samples_leaf": [1, 2],
    },
    "naive_bayes": {"classifier__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]},
    "svm": {
        "classifier__C": [0.1, 1.0, 10.0],
        "classifier__gamma": ["scale", 0.1, 1.0],
        "classifier__kernel": ["linear", "rbf"],
    },
}


def sha256(path):
    """Hash file bytes; use this for provenance, not as a data-quality test."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def dependency_versions(requirements_path=ROOT / "docs" / "A2" / "requirements.txt"):
    """Read exact direct pins and fail rather than silently using another version."""
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError(f"A2 requires Python 3.11; found {sys.version.split()[0]}.")
    versions = {"python": sys.version.split()[0], "pip": metadata.version("pip")}
    for line in Path(requirements_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, separator, expected = line.partition("==")
        if not separator or not name or not expected:
            raise ValueError(f"Expected an exact direct dependency pin: {line!r}")
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            raise RuntimeError(f"Missing dependency {name}=={expected}; install docs/A2/requirements.txt.") from None
        if installed != expected:
            raise RuntimeError(
                f"Dependency mismatch: {name} requires {expected}, found {installed}; "
                "install docs/A2/requirements.txt without substitutions."
            )
        versions[name] = installed
    return versions


def artifact_hashes(output_path=REPORT_DIR / "artifact_hashes.json"):
    """Hash primary artifacts after training, notebook execution and test logs exist."""
    artifacts = {}
    for relative in PRIMARY_ARTIFACTS:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"Cannot hash missing A2 artifact: {relative}")
        artifacts[relative] = sha256(path)
    manifest = {"algorithm": "sha256", "artifacts": artifacts}
    write_json(output_path, manifest)
    return manifest


def _download(url):
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "ML-Studio-Penguins-Classification", "Accept": "application/vnd.github+json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        content = response.read()
    # The GitHub contents API works on hosts allowed by the project environment.
    if response.headers.get_content_type() == "application/json":
        import base64

        payload = json.loads(content)
        if payload.get("encoding") != "base64":
            raise ValueError("The official GitHub API did not return base64 file contents.")
        return base64.b64decode(payload["content"])
    return content


def _checked_bytes(path, url, expected_sha256, force):
    path = Path(path)
    if path.exists() and not force:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError(
                f"Checksum mismatch for {path}; use download --force to retrieve the official pinned file."
            )
        return data
    data = _download(url)
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"Official download did not match its pinned SHA-256: {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def normalize_data(raw_path):
    """Normalize official NA tokens and numeric dtypes; keep all 344 rows."""
    frame = pd.read_csv(
        raw_path,
        dtype={
            "species": "string",
            "island": "string",
            "bill_length_mm": "float64",
            "bill_depth_mm": "float64",
            "flipper_length_mm": "Int64",
            "body_mass_g": "Int64",
            "sex": "string",
            "year": "Int64",
        },
        keep_default_na=False,
        na_values=["NA", ""],
    )
    if tuple(frame.columns) != COLUMNS:
        raise ValueError(f"Unexpected official columns: {list(frame.columns)}")
    if frame.shape != (344, 8) or set(frame["species"].dropna()) != set(LABELS):
        raise ValueError("Unexpected dataset dimensions or target species; refusing to silently replace it.")
    if frame["species"].isna().any():
        raise ValueError("Official dataset contains an unlabelled row.")
    for name in FEATURES:
        if (frame[name].dropna() <= 0).any():
            raise ValueError(f"Nonpositive physical measurement in {name}.")
    return frame


def download_dataset(force=False, raw_path=RAW_PATH, data_path=DATA_PATH, license_path=LICENSE_PATH):
    """Download/verify the pinned official files; an existing verified copy is offline-safe."""
    _checked_bytes(raw_path, SOURCE["download_url"], SOURCE["sha256"], force)
    _checked_bytes(license_path, SOURCE["license_download_url"], SOURCE["license_sha256"], force)
    frame = normalize_data(raw_path)
    data_path = Path(data_path)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(data_path, index=False, lineterminator="\n", na_rep="")
    return frame


def load_dataset(data_path=DATA_PATH):
    path = Path(data_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Normalized dataset not found: {path}. Run 'python -m src.classification download'."
        )
    frame = pd.read_csv(
        path,
        dtype={
            "species": "string",
            "island": "string",
            "bill_length_mm": "float64",
            "bill_depth_mm": "float64",
            "flipper_length_mm": "Int64",
            "body_mass_g": "Int64",
            "sex": "string",
            "year": "Int64",
        },
        keep_default_na=False,
        na_values=["NA", ""],
    )
    if (
        tuple(frame.columns) != COLUMNS
        or frame.shape != (344, 8)
        or set(frame["species"].dropna()) != set(LABELS)
    ):
        raise ValueError("Normalized dataset has unexpected columns, dimensions or target species.")
    if frame["species"].isna().any():
        raise ValueError("Normalized dataset contains an unlabelled row.")
    return frame


def verify_dataset(frame, data_path=DATA_PATH, raw_path=RAW_PATH):
    """Check official raw bytes and ensure the normalized CSV represents those rows."""
    if not Path(raw_path).is_file():
        raise FileNotFoundError(
            f"Official raw dataset not found: {raw_path}. Run 'python -m src.classification download'."
        )
    raw_sha = sha256(raw_path)
    if raw_sha != SOURCE["sha256"]:
        raise ValueError(f"Official raw dataset checksum mismatch: {raw_path}.")
    official = normalize_data(raw_path)
    pd.testing.assert_frame_equal(frame.reset_index(drop=True), official.reset_index(drop=True))
    return {
        "raw_sha256": raw_sha,
        "normalized_sha256": sha256(data_path),
        "raw_rows": int(len(official)),
        "raw_columns": int(len(official.columns)),
        "normalized_rows": int(len(frame)),
        "normalized_columns": int(len(frame.columns)),
        "matches_official": True,
    }


def class_counts(values):
    counts = pd.Series(values).value_counts()
    return {label: int(counts.get(label, 0)) for label in LABELS}


def split_dataset(frame):
    """Exclude only rows with no measurements; stratify the remaining 342 rows."""
    usable = frame.loc[frame[list(FEATURES)].notna().any(axis=1)].copy()
    excluded = frame.loc[~frame.index.isin(usable.index)]
    train, test = train_test_split(usable, test_size=TEST_SIZE, random_state=SEED, stratify=usable["species"])
    return train, test, excluded


def describe_dataset(frame, data_path=DATA_PATH, raw_path=RAW_PATH):
    train, test, excluded = split_dataset(frame)
    usable = frame.loc[frame[list(FEATURES)].notna().any(axis=1)]
    missing = {column: int(frame[column].isna().sum()) for column in frame.columns}
    missing_by_species = {
        label: {column: int(group[column].isna().sum()) for column in frame.columns}
        for label, group in frame.groupby("species", sort=False)
    }
    duplicates = int(frame.duplicated().sum())
    duplicate_features = int(usable.duplicated(subset=list(FEATURES)).sum())
    feature_groups = usable.groupby(list(FEATURES), dropna=False)["species"].nunique()
    class_counts_all = class_counts(frame["species"])
    island_counts = {
        island: {
            label: int(((frame["island"] == island) & (frame["species"] == label)).sum()) for label in LABELS
        }
        for island in sorted(frame["island"].dropna().unique())
    }
    return {
        "source": {
            **SOURCE,
            "raw_path": "data/classification/penguins_raw.csv",
            "normalized_path": "data/classification/penguins.csv",
            "license_path": "data/classification/LICENSE.md",
        },
        "verification": verify_dataset(frame, data_path, raw_path),
        "columns": COLUMN_DESCRIPTIONS,
        "target_labels": list(LABELS),
        "prediction_features": list(FEATURES),
        "excluded_features": ["island", "sex", "year"],
        "normalization": "Preserve all official columns/rows/order; official NA tokens become empty CSV fields; numeric types are float64 for bills and nullable Int64 for flipper, body mass and year. No imputation in the CSV.",
        "row_index": "Zero-based row index in the normalized CSV (header excluded).",
        "missing_values": missing,
        "missing_rows_any_column": int(frame.isna().any(axis=1).sum()),
        "missing_feature_rows": int(frame[list(FEATURES)].isna().any(axis=1).sum()),
        "partial_feature_rows": int(
            (frame[list(FEATURES)].isna().any(axis=1) & frame[list(FEATURES)].notna().any(axis=1)).sum()
        ),
        "missing_by_species": missing_by_species,
        "excluded_rows_no_features": [
            {"row_index": int(i), "species": str(row["species"])} for i, row in excluded.iterrows()
        ],
        "duplicate_rows": duplicates,
        "duplicate_feature_rows_after_exclusion": duplicate_features,
        "conflicting_feature_duplicate_groups": int((feature_groups > 1).sum()),
        "class_distribution": class_counts_all,
        "class_balance_percent": {
            label: round(100 * count / len(frame), 4) for label, count in class_counts_all.items()
        },
        "modeling_class_distribution": class_counts(usable["species"]),
        "train_class_distribution": class_counts(train["species"]),
        "test_class_distribution": class_counts(test["species"]),
        "island_species_counts": island_counts,
        "sex_counts": {key: int(value) for key, value in frame["sex"].value_counts().items()},
        "year_counts": {
            str(key): int(value) for key, value in frame["year"].value_counts().sort_index().items()
        },
    }


def model_pipeline(model_id):
    """Create a fresh, simple pipeline; fit never happens here."""
    if model_id not in MODEL_IDS:
        raise ValueError(f"Unknown model_id {model_id!r}. Choose from {', '.join(MODEL_IDS)}.")
    estimators = {
        "logistic": LogisticRegression(max_iter=1000, random_state=SEED),
        "knn": KNeighborsClassifier(),
        "tree": DecisionTreeClassifier(random_state=SEED),
        "forest": RandomForestClassifier(random_state=SEED, n_jobs=1),
        "naive_bayes": GaussianNB(),
        "svm": SVC(probability=True, random_state=SEED),
    }
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler() if model_id in ("logistic", "knn", "svm") else "passthrough"),
            ("classifier", estimators[model_id]),
        ]
    )


def cv_splitter():
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


def cv_metrics(results, prefix):
    return {metric: float(np.mean(results[f"{prefix}{metric}"])) for metric in METRICS}


def cv_stds(results, prefix):
    return {metric: float(np.std(results[f"{prefix}{metric}"])) for metric in METRICS}


def short_params(params):
    return {key.removeprefix("classifier__"): value for key, value in params.items()}


def test_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)
        ),
        "recall_macro": float(recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
    }


def tune_models(train):
    """Train and tune each model using only training rows and identical CV folds."""
    x_train = train[list(FEATURES)]
    y_train = train["species"]
    tuned = {}
    tuning = {}
    details = {}
    for model_id in MODEL_IDS:
        pipeline = model_pipeline(model_id)
        baseline = cross_validate(
            pipeline, x_train, y_train, cv=cv_splitter(), scoring=SCORING, n_jobs=1, error_score="raise"
        )
        search = GridSearchCV(
            pipeline,
            PARAM_GRIDS[model_id],
            cv=cv_splitter(),
            scoring=SCORING,
            refit="f1_macro",
            n_jobs=1,
            error_score="raise",
        )
        search.fit(x_train, y_train)
        best_index = search.best_index_
        after = {metric: float(search.cv_results_[f"mean_test_{metric}"][best_index]) for metric in METRICS}
        after_std = {
            metric: float(search.cv_results_[f"std_test_{metric}"][best_index]) for metric in METRICS
        }
        before = cv_metrics(baseline, "test_")
        before_std = cv_stds(baseline, "test_")
        tuned[model_id] = search.best_estimator_
        tuning[model_id] = {
            **TUNING_PROTOCOL,
            "before": before,
            "after": after,
            "baseline_cv_score": before["f1_macro"],
            "tuned_cv_score": after["f1_macro"],
            "before_std": before_std,
            "after_std": after_std,
            "delta": {metric: float(after[metric] - before[metric]) for metric in METRICS},
            "best_params": short_params(search.best_params_),
        }
        candidates = []
        for index, params in enumerate(search.cv_results_["params"]):
            candidates.append(
                {
                    "params": short_params(params),
                    "mean": {
                        metric: float(search.cv_results_[f"mean_test_{metric}"][index]) for metric in METRICS
                    },
                    "std": {
                        metric: float(search.cv_results_[f"std_test_{metric}"][index]) for metric in METRICS
                    },
                    "rank_f1_macro": int(search.cv_results_["rank_test_f1_macro"][index]),
                }
            )
        details[model_id] = {
            "baseline_parameters": pipeline.named_steps["classifier"].get_params(deep=False),
            "grid": short_params(PARAM_GRIDS[model_id]),
            "candidate_count": len(candidates),
            "baseline_fold_scores": {
                metric: [float(value) for value in baseline[f"test_{metric}"]] for metric in METRICS
            },
            "cv_candidates": candidates,
        }
    # The test partition is not an argument to this function. The first model
    # in MODEL_IDS wins an exact CV macro-F1 tie; no test metric is consulted.
    best_model = max(MODEL_IDS, key=lambda model_id: tuning[model_id]["after"]["f1_macro"])
    return tuned, tuning, details, best_model


def _box_stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    low_limit, high_limit = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    inliers = values[(values >= low_limit) & (values <= high_limit)]
    return {
        "count": int(len(values)),
        "min": float(values.min()),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "max": float(values.max()),
        "whisker_low": float(inliers.min()),
        "whisker_high": float(inliers.max()),
        "outliers": sorted(float(value) for value in values[(values < low_limit) | (values > high_limit)]),
    }


def feature_eda(train):
    """Feature EDA uses training data only; global data checks remain in dataset.json."""
    summaries = {}
    histograms = {}
    boxes = {}
    for feature in FEATURES:
        values = train[feature].dropna().astype(float)
        edges = np.histogram_bin_edges(values.to_numpy(), bins=10)
        histograms[feature] = {
            "unit": FEATURE_UNITS[feature],
            "edges": [float(value) for value in edges],
            "counts": {},
        }
        boxes[feature] = {"unit": FEATURE_UNITS[feature], "species": {}}
        summaries[feature] = {}
        for label in LABELS:
            group = train.loc[train["species"] == label, feature].dropna().astype(float)
            summary = group.describe(percentiles=[0.25, 0.5, 0.75])
            summaries[feature][label] = {
                key: (int(value) if key == "count" else float(value)) for key, value in summary.items()
            }
            histograms[feature]["counts"][label] = [
                int(value) for value in np.histogram(group.to_numpy(), bins=edges)[0]
            ]
            boxes[feature]["species"][label] = _box_stats(group)
    scatter = {}
    for x, y in combinations(FEATURES, 2):
        scatter[f"{x}_vs_{y}"] = {
            "x": x,
            "y": y,
            "x_unit": FEATURE_UNITS[x],
            "y_unit": FEATURE_UNITS[y],
            "points": [
                {"x": float(row[x]), "y": float(row[y]), "label": str(row["species"])}
                for _, row in train.iterrows()
                if pd.notna(row[x]) and pd.notna(row[y])
            ],
        }
    correlation = train[list(FEATURES)].astype(float).corr(method="pearson")
    return {
        "feature_summary_by_species": summaries,
        "scatter_plots": scatter,
        "histograms": histograms,
        "box_plots": boxes,
        "correlation": {
            "method": "pearson",
            "unit": "unitless",
            "features": list(FEATURES),
            "matrix": correlation.to_numpy().tolist(),
            "sample_count": int(train[list(FEATURES)].notna().all(axis=1).sum()),
        },
    }


def _save_figure(fig, directory, name):
    fig.savefig(Path(directory) / name, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _legend(ax):
    ax.legend(title="Species", frameon=False, fontsize=8)


def save_figures(directory, train, confusion, tuning, eda, distributions):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    positions = np.arange(len(LABELS))
    for offset, (name, counts, color) in zip(
        (-0.25, 0, 0.25),
        (
            ("All normalized", distributions["all"], "#64748B"),
            ("Train", distributions["train"], "#2563EB"),
            ("Test", distributions["test"], "#0F766E"),
        ),
    ):
        bars = ax.bar(
            positions + offset, [counts[label] for label in LABELS], width=0.23, label=name, color=color
        )
        ax.bar_label(bars, padding=2, fontsize=8)
    ax.set_xticks(positions, LABELS)
    ax.set(title="Species counts: normalized, train and test", ylabel="Penguins")
    ax.legend(frameon=False)
    _save_figure(fig, directory, "class_distribution.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, feature in zip(axes.flat, FEATURES):
        hist = eda["histograms"][feature]
        for label in LABELS:
            ax.stairs(
                hist["counts"][label], hist["edges"], color=COLORS[label], label=label, fill=True, alpha=0.22
            )
            ax.stairs(hist["counts"][label], hist["edges"], color=COLORS[label])
        ax.set(title=FEATURE_TITLES[feature], xlabel=FEATURE_UNITS[feature], ylabel="Penguins")
    _legend(axes.flat[0])
    _save_figure(fig, directory, "feature_histograms.png")

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, feature in zip(axes.flat, FEATURES):
        data = [train.loc[train["species"] == label, feature].dropna().astype(float) for label in LABELS]
        plot = ax.boxplot(data, tick_labels=LABELS, patch_artist=True)
        for patch, label in zip(plot["boxes"], LABELS):
            patch.set_facecolor(COLORS[label])
            patch.set_alpha(0.65)
        ax.set(title=FEATURE_TITLES[feature], ylabel=FEATURE_UNITS[feature])
    _save_figure(fig, directory, "feature_boxplots.png")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for ax, (x, y) in zip(axes.flat, combinations(FEATURES, 2)):
        for label in LABELS:
            group = train.loc[train["species"] == label]
            ax.scatter(group[x], group[y], s=19, alpha=0.65, color=COLORS[label], label=label)
        ax.set(xlabel=FEATURE_TITLES[x], ylabel=FEATURE_TITLES[y])
    _legend(axes.flat[0])
    _save_figure(fig, directory, "scatter_plots.png")

    fig, ax = plt.subplots(figsize=(7, 5))
    corr = np.array(eda["correlation"]["matrix"])
    image = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ticks = [FEATURE_TITLES[feature] for feature in FEATURES]
    ax.set_xticks(range(len(FEATURES)), ticks, rotation=35, ha="right")
    ax.set_yticks(range(len(FEATURES)), ticks)
    ax.set_title("Pearson correlation (training partition; unitless)")
    for row in range(len(FEATURES)):
        for column in range(len(FEATURES)):
            ax.text(
                column,
                row,
                f"{corr[row, column]:.2f}",
                ha="center",
                va="center",
                color="black" if abs(corr[row, column]) < 0.65 else "white",
            )
    fig.colorbar(image, ax=ax, shrink=0.8)
    _save_figure(fig, directory, "correlation_heatmap.png")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    for ax, model_id in zip(axes.flat, MODEL_IDS):
        matrix = np.array(confusion[model_id]["matrix"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(matrix.max(), 1))
        ax.set_xticks(range(len(LABELS)), LABELS)
        ax.set_yticks(range(len(LABELS)), LABELS)
        ax.set(title=MODEL_NAMES[model_id], xlabel="Predicted", ylabel="True")
        for row in range(len(LABELS)):
            for column in range(len(LABELS)):
                value = matrix[row, column]
                ax.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if value > matrix.max() / 2 else "black",
                )
    _save_figure(fig, directory, "confusion_matrices.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    positions = np.arange(len(MODEL_IDS))
    ax.bar(
        positions - 0.18,
        [tuning[model_id]["before"]["f1_macro"] for model_id in MODEL_IDS],
        width=0.36,
        label="Before (default)",
        color="#64748B",
    )
    ax.bar(
        positions + 0.18,
        [tuning[model_id]["after"]["f1_macro"] for model_id in MODEL_IDS],
        width=0.36,
        label="After (best grid CV)",
        color="#0F766E",
    )
    ax.set_xticks(positions, MODEL_IDS, rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set(title="Training CV macro F1: default vs tuned", ylabel="Macro F1 (0–1)")
    ax.legend(frameon=False)
    _save_figure(fig, directory, "tuning_comparison.png")


def _relative(path):
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def train_and_evaluate(data_path=DATA_PATH, raw_path=RAW_PATH, model_dir=MODEL_DIR, report_dir=REPORT_DIR):
    """Train six pipelines, select on CV, evaluate once, and write real artifacts."""
    versions = dependency_versions()
    frame = load_dataset(data_path)
    dataset = describe_dataset(frame, data_path, raw_path)
    train, test, excluded = split_dataset(frame)
    eda = feature_eda(train)
    tuned, tuning, tuning_details, best_model = tune_models(train)

    metrics = {
        "task": "classification",
        "test_count": int(len(test)),
        "best_model_id": best_model,
        "selection_basis": SELECTION_BASIS,
        "models": [],
    }
    confusion = {}
    reports = {}
    text_reports = []
    for model_id in MODEL_IDS:
        model = tuned[model_id]
        y_true = test["species"]
        y_pred = model.predict(test[list(FEATURES)])
        metrics["models"].append(
            {"id": model_id, "name": MODEL_NAMES[model_id], "metrics": test_metrics(y_true, y_pred)}
        )
        confusion[model_id] = {
            "labels": list(LABELS),
            "matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        }
        reports[model_id] = classification_report(
            y_true, y_pred, labels=LABELS, target_names=LABELS, output_dict=True, zero_division=0
        )
        text_reports.append(
            f"{MODEL_NAMES[model_id]} ({model_id})\n"
            + classification_report(y_true, y_pred, labels=LABELS, target_names=LABELS, zero_division=0)
        )
        model_path = Path(model_dir) / f"{model_id}.joblib"
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path, compress=3)

    charts = {
        "confusion_matrices": confusion,
        "class_distribution": dataset["class_distribution"],
        "tuning_comparison": tuning,
        "tuning_comparison_metadata": TUNING_PROTOCOL,
        "class_distribution_scope": "all 344 normalized rows, including the two no-feature rows",
        "modeling_class_distribution": dataset["modeling_class_distribution"],
        "class_distribution_by_split": {
            "train": dataset["train_class_distribution"],
            "test": dataset["test_class_distribution"],
        },
        "feature_eda_scope": "training partition only; no held-out feature distribution is used for selection",
        "feature_eda_count": int(len(train)),
        "scatter_plots": eda["scatter_plots"],
        "histograms": eda["histograms"],
        "box_plots": eda["box_plots"],
        "correlation": eda["correlation"],
        "confusion_matrix_orientation": "rows=true, columns=predicted; labels are in the supplied order",
        "tuning_metric_definition": "Mean of per-fold scores on the same stratified training folds; baseline uses estimator defaults plus fixed reproducibility/probability options; after is best grid candidate by mean macro F1. No test scores are used.",
        "tuning_metric_units": "0–1 (higher is better); std is population standard deviation across five folds",
    }
    split = {
        "seed": SEED,
        "test_size": TEST_SIZE,
        "stratified": True,
        "row_index": "zero-based position in data/classification/penguins.csv (header excluded)",
        "train_count": int(len(train)),
        "test_count": int(len(test)),
        "excluded_count": int(len(excluded)),
        "train_indices": [int(index) for index in train.index],
        "test_indices": [int(index) for index in test.index],
        "excluded_indices": [int(index) for index in excluded.index],
        "train_class_distribution": dataset["train_class_distribution"],
        "test_class_distribution": dataset["test_class_distribution"],
        "missing_policy": "Exclude rows with no measurements; preserve partial rows and impute medians fitted on training data; never use sex, island or year as features.",
    }
    details = {
        "seed": SEED,
        "cv": {"kind": "StratifiedKFold", "n_splits": N_FOLDS, "shuffle": True, "random_state": SEED},
        "tuning_protocol": TUNING_PROTOCOL,
        "selection_basis": SELECTION_BASIS,
        "selection_metric": "f1_macro",
        "best_model_id": best_model,
        "preprocessing": "Median imputation for all; StandardScaler for logistic, knn, svm only; fitted inside each pipeline/fold; refit on full training partition.",
        "model_artifacts": {
            model_id: _relative(Path(model_dir) / f"{model_id}.joblib") for model_id in MODEL_IDS
        },
        "versions": versions,
        "models": tuning_details,
        "svm_probability": "SVC(probability=True) enables scikit-learn internal 5-fold probability calibration; never a manually fabricated probability.",
    }
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    dataset["feature_eda_scope"] = "training partition only"
    dataset["feature_summary_by_species"] = eda["feature_summary_by_species"]
    write_json(report_dir / "dataset.json", dataset)
    write_json(report_dir / "metrics.json", metrics)
    write_json(report_dir / "charts.json", charts)
    write_json(report_dir / "classification_reports.json", reports)
    (report_dir / "classification_reports.txt").write_text(
        "\n\n".join(report.rstrip() for report in text_reports) + "\n", encoding="utf-8"
    )
    write_json(report_dir / "split.json", split)
    write_json(report_dir / "training_details.json", details)
    write_json(
        report_dir / "dependency_versions.json",
        {"requirements_file": "docs/A2/requirements.txt", "versions": versions},
    )
    distributions = {
        "all": dataset["class_distribution"],
        "train": dataset["train_class_distribution"],
        "test": dataset["test_class_distribution"],
    }
    save_figures(report_dir, train, confusion, tuning, eda, distributions)
    return {
        "dataset": dataset,
        "metrics": metrics,
        "charts": charts,
        "split": split,
        "training_details": details,
    }


def load_model(model_id, model_dir=None):
    if model_id not in MODEL_IDS:
        raise ValueError(f"Unknown model_id {model_id!r}. Choose from {', '.join(MODEL_IDS)}.")
    path = Path(MODEL_DIR if model_dir is None else model_dir) / f"{model_id}.joblib"
    if not path.is_file():
        raise FileNotFoundError(
            f"Classification model '{model_id}' is not available: {path}. Run 'python -m src.classification train'."
        )
    return joblib.load(path)


def validate_features(features):
    if not isinstance(features, dict):
        raise ValueError("features must be a dictionary of numeric penguin measurements.")
    missing = [feature for feature in FEATURES if feature not in features]
    if missing:
        raise ValueError(
            f"Missing feature(s): {', '.join(missing)}. Supply all four keys; use null for an unavailable measurement."
        )
    unexpected = [str(key) for key in features if key not in FEATURES]
    if unexpected:
        raise ValueError(
            f"Unexpected feature(s): {', '.join(unexpected)}. Only the four bill/flipper/body measurements are accepted."
        )
    values = {}
    for feature in FEATURES:
        value = features[feature]
        if value is None:
            values[feature] = np.nan
            continue
        if isinstance(value, bool):
            raise ValueError(f"{feature} must be a positive finite number or null.")
        try:
            value = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{feature} must be a positive finite number or null.") from None
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{feature} must be a positive finite number or null.")
        values[feature] = value
    if all(math.isnan(value) for value in values.values()):
        raise ValueError(
            "At least one of the four measurements must be supplied; all-null inputs are not supported."
        )
    return pd.DataFrame([values], columns=FEATURES)


def predict(features: dict, model_id: str) -> dict:
    """Return a real species prediction and real model probabilities, if available."""
    model = load_model(model_id)
    frame = validate_features(features)
    prediction = str(model.predict(frame)[0])
    probability_method = getattr(model, "predict_proba", None)
    probabilities = None
    if callable(probability_method):
        values = probability_method(frame)[0]
        probabilities = {str(label): float(value) for label, value in zip(model.classes_, values)}
    return {"model_id": model_id, "prediction": prediction, "probabilities": probabilities}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train and use the Palmer Penguins classification track (Python 3.11)."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("verify-dependencies", help="verify exact Python and direct dependency pins")
    hashes = commands.add_parser("hashes", help="hash primary artifacts after notebook and tests")
    hashes.add_argument("--output", type=Path, default=REPORT_DIR / "artifact_hashes.json")
    download = commands.add_parser("download", help="verify/download the pinned official data and license")
    download.add_argument("--force", action="store_true", help="redownload even if a verified copy exists")
    train = commands.add_parser("train", help="train all six models and produce reports (offline)")
    train.add_argument("--data", type=Path, default=DATA_PATH)
    train.add_argument("--raw", type=Path, default=RAW_PATH)
    train.add_argument("--models", type=Path, default=MODEL_DIR)
    train.add_argument("--reports", type=Path, default=REPORT_DIR)
    inference = commands.add_parser("predict", help="run offline inference from a saved model")
    inference.add_argument("--model", choices=MODEL_IDS, default="logistic")
    inference.add_argument("--features", required=True, help="JSON object containing all four feature keys")
    args = parser.parse_args(argv)
    if args.command == "verify-dependencies":
        print(json.dumps(dependency_versions(), indent=2, allow_nan=False))
    elif args.command == "hashes":
        print(json.dumps(artifact_hashes(args.output), indent=2, allow_nan=False))
    elif args.command == "download":
        frame = download_dataset(force=args.force)
        print(
            json.dumps(
                {
                    "rows": len(frame),
                    "columns": len(frame.columns),
                    "normalized": str(DATA_PATH),
                    "sha256": SOURCE["sha256"],
                },
                indent=2,
            )
        )
    elif args.command == "train":
        result = train_and_evaluate(args.data, args.raw, args.models, args.reports)
        print(json.dumps(result["metrics"], indent=2, allow_nan=False))
    else:
        try:
            features = json.loads(args.features)
        except json.JSONDecodeError as error:
            parser.error(f"Invalid JSON: {error}")
        print(json.dumps(predict(features, args.model), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

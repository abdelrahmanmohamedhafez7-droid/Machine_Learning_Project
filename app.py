"""ML Studio — Interactive Machine Learning Lab (Flask backend & web routes).

Track A4 deliverable implementing:
- Seven accessible HTML pages (Home, Regression, Classification, Image Lab,
  Model Comparison, Dataset Explorer, About).
- Contract REST endpoints with lazy model imports and strict validation:
    POST /api/predict/regression
    POST /api/predict/classification
    POST /api/predict/images
    GET  /api/metrics/<task>
    GET  /api/charts/<task>
- Read-only helpers for live readiness status, normalized CSV dataset exploration,
  safe dataset image asset serving, and external demo sample listing.

This module contains zero model training code and never fabricates predictions,
metrics, or probabilities when upstream A1/A2/A3 artifacts are not yet present.
"""

from __future__ import annotations

import csv
import importlib
import importlib.util
import io
import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Any

from flask import Flask, Response, abort, jsonify, render_template, request, send_from_directory
from PIL import Image, ImageOps, UnidentifiedImageError
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

logger = logging.getLogger("ml_studio")

BASE_DIR = Path(__file__).resolve().parent
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB upload ceiling
MIN_IMAGE_DIM = 16
MAX_IMAGE_DIM = 8000
Image.MAX_IMAGE_PIXELS = 20_000_000  # Decompression-bomb guard

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
VALID_TASKS = ("regression", "classification", "images")

# Valid serialized model artifact extensions (docs/README/text files NEVER count).
VALID_MODEL_ARTIFACT_EXTENSIONS = {
    ".joblib",
    ".pkl",
    ".pickle",
    ".skops",
    ".pt",
    ".pth",
    ".keras",
    ".h5",
    ".onnx",
    ".safetensors",
}
ARTIFACT_MANIFEST_FILENAMES = ("manifest.json", "artifacts.json")
READINESS_LABELS = {
    "not_ready": "Not ready",
    "partially_ready": "Partially ready",
    "artifacts_present": "Artifacts present",
    "verified_ready": "Verified prediction readiness",
}

# ---------------------------------------------------------------------------
# Project, model, feature, and dataset catalog (grounded in PROJECT_CONTRACT)
# ---------------------------------------------------------------------------

TASKS_CATALOG: dict[str, dict[str, Any]] = {
    "regression": {
        "id": "regression",
        "track": "A1",
        "title": "Fuel Economy Regression",
        "short_title": "Regression",
        "dataset_name": "UCI Auto MPG",
        "dataset_url": "https://archive.ics.uci.edu/dataset/9/auto-mpg",
        "license": "CC BY 4.0",
        "target_name": "mpg",
        "target_unit": "MPG",
        "csv_path": "data/regression/auto_mpg.csv",
        "metrics_path": "reports/regression/metrics.json",
        "charts_path": "reports/regression/charts.json",
        "models_dir": "models/regression",
        "module": "src.regression",
        "summary": (
            "Predict continuous fuel efficiency (miles per gallon) from seven vehicle "
            "engineering specifications using six distinct regression pipelines."
        ),
        "excluded_note": "car_name is excluded from modeling per project contract.",
        "metric_options": [
            {"id": "r2", "label": "R² Score", "higher_is_better": True, "format": "fixed4"},
            {"id": "rmse", "label": "RMSE", "higher_is_better": False, "format": "fixed3"},
            {"id": "mae", "label": "MAE", "higher_is_better": False, "format": "fixed3"},
            {"id": "mse", "label": "MSE", "higher_is_better": False, "format": "fixed3"},
        ],
        "default_metric": "r2",
        "models": [
            {
                "id": "linear",
                "name": "Linear Regression",
                "family": "Linear Model",
                "description": (
                    "Ordinary least squares baseline fitting a weighted hyperplane across "
                    "scaled vehicle features. Fast, interpretable, assumes linear relationships."
                ),
            },
            {
                "id": "polynomial",
                "name": "Polynomial Regression",
                "family": "Linear + Basis Expansion",
                "description": (
                    "Expands inputs into polynomial interaction terms before linear fitting, "
                    "capturing curved displacement, weight, and year trends."
                ),
            },
            {
                "id": "knn",
                "name": "K-Nearest Neighbors",
                "family": "Instance-Based",
                "description": (
                    "Predicts MPG by averaging the most similar vehicles in standardized "
                    "feature space. Sensitive to feature scaling and neighborhood size."
                ),
            },
            {
                "id": "tree",
                "name": "Decision Tree Regressor",
                "family": "Tree Model",
                "description": (
                    "Recursively partitions vehicles using axis-aligned threshold rules. "
                    "Easy to visualize but prone to variance without depth regularization."
                ),
            },
            {
                "id": "forest",
                "name": "Random Forest Regressor",
                "family": "Ensemble (Bagging)",
                "description": (
                    "Aggregates many decorrelated decision trees trained on bootstrapped "
                    "samples to reduce variance and capture non-linear feature interactions."
                ),
            },
            {
                "id": "svr",
                "name": "Support Vector Regressor",
                "family": "Kernel Method",
                "description": (
                    "Fits a smooth epsilon-insensitive tube in kernel-mapped feature space, "
                    "balancing generalization against training errors."
                ),
            },
        ],
        "features": [
            {
                "key": "cylinders",
                "label": "Cylinders",
                "unit": "count",
                "type": "int",
                "min": 3,
                "max": 8,
                "step": 1,
                "default": 4,
                "help": "Number of engine cylinders. Classic cars in Auto MPG range from 3 to 8.",
            },
            {
                "key": "displacement",
                "label": "Displacement",
                "unit": "cu in",
                "type": "float",
                "min": 60,
                "max": 460,
                "step": 1,
                "default": 120,
                "help": "Total swept volume of all engine cylinders in cubic inches.",
            },
            {
                "key": "horsepower",
                "label": "Horsepower",
                "unit": "hp",
                "type": "float",
                "min": 40,
                "max": 240,
                "step": 1,
                "default": 88,
                "help": "Peak engine power output. Strongly negatively correlated with MPG.",
            },
            {
                "key": "weight",
                "label": "Vehicle Weight",
                "unit": "lbs",
                "type": "float",
                "min": 1500,
                "max": 5200,
                "step": 10,
                "default": 2400,
                "help": "Curb weight in pounds — typically the single strongest driver of fuel use.",
            },
            {
                "key": "acceleration",
                "label": "0–60 mph Time",
                "unit": "sec",
                "type": "float",
                "min": 8.0,
                "max": 25.0,
                "step": 0.1,
                "default": 15.5,
                "help": "Seconds required to accelerate from 0 to 60 mph (higher = gentler acceleration).",
            },
            {
                "key": "model_year",
                "label": "Model Year",
                "unit": "19xx",
                "type": "int",
                "min": 70,
                "max": 82,
                "step": 1,
                "default": 78,
                "help": "Two-digit manufacturing year from 70 (1970) to 82 (1982).",
            },
            {
                "key": "origin",
                "label": "Origin Region",
                "unit": "code",
                "type": "enum",
                "options": [
                    {"value": 1, "label": "USA (1)"},
                    {"value": 2, "label": "Europe (2)"},
                    {"value": 3, "label": "Japan (3)"},
                ],
                "min": 1,
                "max": 3,
                "step": 1,
                "default": 3,
                "help": "Numeric origin encoding used by UCI Auto MPG: 1 = USA, 2 = Europe, 3 = Japan.",
            },
        ],
        "presets": [
            {
                "id": "compact_eco",
                "label": "Compact Economy (1981)",
                "description": "Lightweight 4-cylinder Japanese commuter",
                "features": {
                    "cylinders": 4,
                    "displacement": 91,
                    "horsepower": 67,
                    "weight": 1965,
                    "acceleration": 15.7,
                    "model_year": 81,
                    "origin": 3,
                },
            },
            {
                "id": "euro_tourer",
                "label": "European Sedan (1976)",
                "description": "Balanced mid-weight 4-cylinder tourer",
                "features": {
                    "cylinders": 4,
                    "displacement": 121,
                    "horsepower": 98,
                    "weight": 2670,
                    "acceleration": 15.0,
                    "model_year": 76,
                    "origin": 2,
                },
            },
            {
                "id": "us_midsize",
                "label": "Classic Midsize (1975)",
                "description": "6-cylinder domestic cruiser",
                "features": {
                    "cylinders": 6,
                    "displacement": 225,
                    "horsepower": 100,
                    "weight": 3430,
                    "acceleration": 17.2,
                    "model_year": 75,
                    "origin": 1,
                },
            },
            {
                "id": "v8_muscle",
                "label": "V8 Cruiser (1970)",
                "description": "Heavy high-displacement 8-cylinder engine",
                "features": {
                    "cylinders": 8,
                    "displacement": 350,
                    "horsepower": 165,
                    "weight": 4209,
                    "acceleration": 12.0,
                    "model_year": 70,
                    "origin": 1,
                },
            },
        ],
    },
    "classification": {
        "id": "classification",
        "track": "A2",
        "title": "Penguin Species Classification",
        "short_title": "Classification",
        "dataset_name": "Palmer Penguins",
        "dataset_url": "https://allisonhorst.github.io/palmerpenguins/",
        "license": "CC0 1.0",
        "target_name": "species",
        "classes": ["Adelie", "Chinstrap", "Gentoo"],
        "csv_path": "data/classification/penguins.csv",
        "metrics_path": "reports/classification/metrics.json",
        "charts_path": "reports/classification/charts.json",
        "models_dir": "models/classification",
        "module": "src.classification",
        "summary": (
            "Classify Antarctic penguins into Adelie, Chinstrap, or Gentoo species from "
            "four morphological measurements using six supervised classifiers."
        ),
        "metric_options": [
            {"id": "f1_macro", "label": "Macro F1", "higher_is_better": True, "format": "percent"},
            {"id": "accuracy", "label": "Accuracy", "higher_is_better": True, "format": "percent"},
            {"id": "precision_macro", "label": "Macro Precision", "higher_is_better": True, "format": "percent"},
            {"id": "recall_macro", "label": "Macro Recall", "higher_is_better": True, "format": "percent"},
        ],
        "default_metric": "f1_macro",
        "models": [
            {
                "id": "logistic",
                "name": "Logistic Regression",
                "family": "Linear Classifier",
                "description": (
                    "Models log-odds boundaries across the three species and natively "
                    "outputs well-calibrated class probability estimates."
                ),
            },
            {
                "id": "knn",
                "name": "K-Nearest Neighbors",
                "family": "Instance-Based",
                "description": (
                    "Assigns the majority species among the k closest penguins in "
                    "standardized bill/flipper/mass space."
                ),
            },
            {
                "id": "tree",
                "name": "Decision Tree Classifier",
                "family": "Tree Model",
                "description": (
                    "Learns sequential measurement thresholds (e.g., flipper length and "
                    "bill ratio) into human-readable classification rules."
                ),
            },
            {
                "id": "forest",
                "name": "Random Forest Classifier",
                "family": "Ensemble (Bagging)",
                "description": (
                    "Combines votes from an ensemble of decision trees trained on random "
                    "feature and sample subsets for stable generalization."
                ),
            },
            {
                "id": "naive_bayes",
                "name": "Gaussian Naive Bayes",
                "family": "Probabilistic",
                "description": (
                    "Estimates per-species Gaussian likelihoods under a conditional "
                    "independence assumption — fast baseline with posterior probabilities."
                ),
            },
            {
                "id": "svm",
                "name": "Support Vector Machine",
                "family": "Kernel Method",
                "description": (
                    "Finds maximum-margin separating boundaries between species. Outputs "
                    "probabilities only when trained with probability calibration."
                ),
            },
        ],
        "features": [
            {
                "key": "bill_length_mm",
                "label": "Bill Length",
                "unit": "mm",
                "type": "float",
                "min": 30.0,
                "max": 65.0,
                "step": 0.1,
                "default": 44.0,
                "help": "Distance from the culmen base to tip (culmen_length_mm) in millimeters.",
            },
            {
                "key": "bill_depth_mm",
                "label": "Bill Depth",
                "unit": "mm",
                "type": "float",
                "min": 12.0,
                "max": 23.0,
                "step": 0.1,
                "default": 17.2,
                "help": "Vertical thickness of the bill (culmen_depth_mm) in millimeters.",
            },
            {
                "key": "flipper_length_mm",
                "label": "Flipper Length",
                "unit": "mm",
                "type": "float",
                "min": 165,
                "max": 240,
                "step": 1,
                "default": 200,
                "help": "Length of the flipper from joint to tip in millimeters.",
            },
            {
                "key": "body_mass_g",
                "label": "Body Mass",
                "unit": "g",
                "type": "float",
                "min": 2500,
                "max": 6500,
                "step": 25,
                "default": 4200,
                "help": "Total penguin body mass measured in grams.",
            },
        ],
        "presets": [
            {
                "id": "adelie_profile",
                "label": "Typical Adelie Profile",
                "description": "Shorter deeper bill, compact flipper & body mass",
                "features": {
                    "bill_length_mm": 38.8,
                    "bill_depth_mm": 18.4,
                    "flipper_length_mm": 190,
                    "body_mass_g": 3700,
                },
            },
            {
                "id": "chinstrap_profile",
                "label": "Typical Chinstrap Profile",
                "description": "Longer deep bill, medium flipper length",
                "features": {
                    "bill_length_mm": 48.8,
                    "bill_depth_mm": 18.4,
                    "flipper_length_mm": 196,
                    "body_mass_g": 3730,
                },
            },
            {
                "id": "gentoo_profile",
                "label": "Typical Gentoo Profile",
                "description": "Longer shallower bill, long flippers & heavier mass",
                "features": {
                    "bill_length_mm": 47.5,
                    "bill_depth_mm": 15.0,
                    "flipper_length_mm": 217,
                    "body_mass_g": 5075,
                },
            },
        ],
    },
    "images": {
        "id": "images",
        "track": "A3",
        "title": "Pet Image Classification",
        "short_title": "Image Lab",
        "dataset_name": "Oxford-IIIT Pet",
        "dataset_url": "https://www.robots.ox.ac.uk/~vgg/data/pets/",
        "license": "CC BY-SA 4.0",
        "target_name": "species",
        "classes": ["Cat", "Dog"],
        "csv_path": None,
        "metrics_path": "reports/images/metrics.json",
        "charts_path": "reports/images/charts.json",
        "models_dir": "models/images",
        "module": "src.image_classification",
        "summary": (
            "Distinguish Cat vs. Dog photographs comparing handcrafted HOG descriptors "
            "(KNN and SVM) against ImageNet transfer learning with MobileNetV2."
        ),
        "metric_options": [
            {"id": "f1_macro", "label": "Macro F1", "higher_is_better": True, "format": "percent"},
            {"id": "accuracy", "label": "Accuracy", "higher_is_better": True, "format": "percent"},
            {"id": "precision_macro", "label": "Macro Precision", "higher_is_better": True, "format": "percent"},
            {"id": "recall_macro", "label": "Macro Recall", "higher_is_better": True, "format": "percent"},
        ],
        # A3 freezes its best model on validation macro F1, so macro F1 is the primary metric
        # (and the only one its tuning candidate records carry).
        "default_metric": "f1_macro",
        "models": [
            {
                "id": "hog_knn",
                "name": "HOG + KNN",
                "family": "Handcrafted Features",
                "description": (
                    "Extracts Histogram of Oriented Gradients edge descriptors and "
                    "classifies by similarity to training image descriptors."
                ),
            },
            {
                "id": "hog_svm",
                "name": "HOG + SVM",
                "family": "Handcrafted Features + Margin",
                "description": (
                    "Trains a Support Vector Machine on HOG orientation features to "
                    "separate feline and canine silhouettes and textures."
                ),
            },
            {
                "id": "mobilenetv2",
                "name": "MobileNetV2 Transfer",
                "family": "Deep CNN (Transfer Learning)",
                "description": (
                    "Uses an ImageNet-pretrained MobileNetV2 backbone with a trained "
                    "Cat vs. Dog classification head for high-level visual semantics."
                ),
            },
        ],
        "limitation_note": (
            "Binary Cat vs. Dog classifier only. Uploading arbitrary objects, landscapes, "
            "or other animals will still be forced into Cat or Dog by the underlying model "
            "— do not treat out-of-domain predictions as object detection."
        ),
    },
}

EXTERNAL_DEMO_SAMPLES: list[dict[str, Any]] = [
    {
        "id": "demo-cat-1",
        "filename": "demo-cat-1.jpg",
        "title": "Orange Tabby Studio",
        "hint_label": "Cat",
        "url": "/static/assets/samples/demo-cat-1.jpg",
        "source": "external_demo",
        "in_test_set": False,
        "attribution": "External AI-generated demo asset (ML Studio A4) — not from Oxford-IIIT Pet test set.",
    },
    {
        "id": "demo-dog-1",
        "filename": "demo-dog-1.jpg",
        "title": "Golden Retriever Studio",
        "hint_label": "Dog",
        "url": "/static/assets/samples/demo-dog-1.jpg",
        "source": "external_demo",
        "in_test_set": False,
        "attribution": "External AI-generated demo asset (ML Studio A4) — not from Oxford-IIIT Pet test set.",
    },
    {
        "id": "demo-cat-2",
        "filename": "demo-cat-2.jpg",
        "title": "Russian Blue Portrait",
        "hint_label": "Cat",
        "url": "/static/assets/samples/demo-cat-2.jpg",
        "source": "external_demo",
        "in_test_set": False,
        "attribution": "External AI-generated demo asset (ML Studio A4) — not from Oxford-IIIT Pet test set.",
    },
    {
        "id": "demo-dog-2",
        "filename": "demo-dog-2.jpg",
        "title": "Border Collie Portrait",
        "hint_label": "Dog",
        "url": "/static/assets/samples/demo-dog-2.jpg",
        "source": "external_demo",
        "in_test_set": False,
        "attribution": "External AI-generated demo asset (ML Studio A4) — not from Oxford-IIIT Pet test set.",
    },
]

MISSING_VALUES = {"", "na", "n/a", "nan", "null", "none", "?"}

# ---------------------------------------------------------------------------
# Pure-Python helpers (validation, artifacts, CSV statistics, lazy imports)
# ---------------------------------------------------------------------------


def _repo_root(app: Flask) -> Path:
    return Path(app.config.get("ML_STUDIO_ROOT", BASE_DIR)).resolve()


def _model_ids(task: str) -> set[str]:
    return {m["id"] for m in TASKS_CATALOG[task]["models"]}


def _validate_numeric(
    raw: Any,
    *,
    key: str,
    label: str,
    min_val: float,
    max_val: float,
    as_int: bool = False,
) -> float | int:
    if isinstance(raw, bool) or raw is None or raw == "":
        raise ValueError(f"'{label}' ({key}) must be a valid number.")
    try:
        num = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{label}' ({key}) must be a valid number.") from exc
    if not math.isfinite(num):
        raise ValueError(f"'{label}' ({key}) must be finite.")
    if num < min_val or num > max_val:
        raise ValueError(
            f"'{label}' ({key}) must be between {min_val:g} and {max_val:g}."
        )
    if as_int:
        if not num.is_integer():
            raise ValueError(f"'{label}' ({key}) must be a whole number.")
        return int(num)
    return round(num, 6)


def validate_tabular_payload(task: str, payload: Any) -> tuple[str, dict[str, float | int]]:
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object with 'model_id' and 'features'.")
    model_id = payload.get("model_id")
    if not isinstance(model_id, str) or model_id not in _model_ids(task):
        valid = ", ".join(sorted(_model_ids(task)))
        raise ValueError(f"Invalid or missing model_id. Choose one of: {valid}.")
    features = payload.get("features")
    if not isinstance(features, dict):
        raise ValueError("'features' must be a JSON object containing all required input values.")

    cleaned: dict[str, float | int] = {}
    errors: dict[str, str] = {}
    for spec in TASKS_CATALOG[task]["features"]:
        key = spec["key"]
        if key not in features:
            errors[key] = f"Missing required feature '{spec['label']}'."
            continue
        try:
            if spec["type"] == "enum":
                allowed = {opt["value"] for opt in spec["options"]}
                val = _validate_numeric(
                    features[key],
                    key=key,
                    label=spec["label"],
                    min_val=spec["min"],
                    max_val=spec["max"],
                    as_int=True,
                )
                if val not in allowed:
                    raise ValueError(
                        f"'{spec['label']}' must be one of: {', '.join(str(x) for x in sorted(allowed))}."
                    )
                cleaned[key] = val
            else:
                cleaned[key] = _validate_numeric(
                    features[key],
                    key=key,
                    label=spec["label"],
                    min_val=spec["min"],
                    max_val=spec["max"],
                    as_int=(spec["type"] == "int"),
                )
        except ValueError as exc:
            errors[key] = str(exc)

    if errors:
        first_msg = next(iter(errors.values()))
        err = ValueError(first_msg)
        err.details = errors  # type: ignore[attr-defined]
        raise err

    return model_id, cleaned


def _validate_probabilities(raw_probs: Any) -> dict[str, float] | None:
    """Return cleaned label -> probability mapping only when model supplies valid values."""
    if not isinstance(raw_probs, dict) or not raw_probs:
        return None
    cleaned: dict[str, float] = {}
    for k, v in raw_probs.items():
        if isinstance(v, bool):
            return None
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(fv) or fv < -1e-6 or fv > 1.0 + 1e-6:
            return None
        cleaned[str(k)] = round(min(1.0, max(0.0, fv)), 6)
    return cleaned


def _load_predictor(task: str):
    """Lazily import predict() from the assigned track module.

    Raises ModuleNotFoundError / ImportError / AttributeError when missing.
    """
    module_name = TASKS_CATALOG[task]["module"]
    module = importlib.import_module(module_name)
    predictor = getattr(module, "predict", None)
    if not callable(predictor):
        raise AttributeError(
            f"Module '{module_name}' does not expose a callable predict() function."
        )
    return predictor


def _check_module_exists(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _read_json_artifact(path: Path) -> tuple[str, Any, str | None]:
    """Return (status, parsed_data, message) for a JSON artifact file."""
    if not path.is_file():
        return (
            "not_ready",
            None,
            f"Artifact file '{path.name}' has not been generated yet.",
        )
    try:
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Failed to read artifact %s: %s", path, exc)
        return (
            "invalid_artifact",
            None,
            f"Artifact file '{path.name}' exists but could not be parsed as valid JSON.",
        )
    if not isinstance(data, dict):
        return (
            "invalid_artifact",
            None,
            f"Artifact file '{path.name}' must contain a JSON object at the top level.",
        )
    return ("ready", data, None)


def _count_csv_rows(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh)
            next(reader, None)  # header
            return sum(1 for row in reader if any(cell.strip() for cell in row))
    except OSError:
        return None


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    s = str(value).strip()
    if s.lower() in MISSING_VALUES:
        return None
    try:
        f = float(s)
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac


def _compute_numeric_stats(values: list[float]) -> dict[str, Any] | None:
    if not values:
        return None
    sv = sorted(values)
    n = len(sv)
    mean = sum(sv) / n
    var = sum((x - mean) ** 2 for x in sv) / max(n - 1, 1) if n > 1 else 0.0
    q1 = _quantile(sv, 0.25)
    med = _quantile(sv, 0.50)
    q3 = _quantile(sv, 0.75)
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr
    in_fence = [x for x in sv if low_fence <= x <= high_fence]
    whisker_low = in_fence[0] if in_fence else sv[0]
    whisker_high = in_fence[-1] if in_fence else sv[-1]
    outliers = [round(x, 4) for x in sv if x < low_fence or x > high_fence]
    return {
        "count": n,
        "min": round(sv[0], 4),
        "q1": round(q1, 4),
        "median": round(med, 4),
        "q3": round(q3, 4),
        "max": round(sv[-1], 4),
        "mean": round(mean, 4),
        "std": round(math.sqrt(var), 4),
        "whisker_min": round(whisker_low, 4),
        "whisker_max": round(whisker_high, 4),
        "outliers": outliers[:60],
    }


def _compute_histogram(values: list[float], bins: int = 12) -> dict[str, Any]:
    if not values:
        return {"labels": [], "counts": [], "edges": []}
    lo = min(values)
    hi = max(values)
    bins = max(5, min(40, int(bins)))
    if hi == lo:
        return {"labels": [f"{lo:g}"], "counts": [len(values)], "edges": [lo, hi]}
    width = (hi - lo) / bins
    counts = [0] * bins
    for v in values:
        idx = int((v - lo) / width)
        if idx >= bins:
            idx = bins - 1
        counts[idx] += 1
    edges = [round(lo + i * width, 4) for i in range(bins + 1)]
    # Keep bin labels readable: decimals follow the bin width instead of full float repr.
    if width >= 10:
        decimals = 0
    elif width >= 1:
        decimals = 1
    elif width >= 0.1:
        decimals = 2
    else:
        decimals = 3
    labels = [f"{edges[i]:.{decimals}f}–{edges[i + 1]:.{decimals}f}" for i in range(bins)]
    return {"labels": labels, "counts": counts, "edges": edges}


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 4)


def _compute_correlation_matrix(
    rows: list[dict[str, Any]], numeric_cols: list[str]
) -> dict[str, Any]:
    matrix: list[dict[str, Any]] = []
    for yi, col_y in enumerate(numeric_cols):
        for xi, col_x in enumerate(numeric_cols):
            if col_x == col_y:
                corr = 1.0
            else:
                pairs = [
                    (r[col_x], r[col_y])
                    for r in rows
                    if isinstance(r.get(col_x), (int, float))
                    and isinstance(r.get(col_y), (int, float))
                ]
                corr = _pearson([p[0] for p in pairs], [p[1] for p in pairs])
            matrix.append({"x": col_x, "y": col_y, "xi": xi, "yi": yi, "v": corr})
    return {"labels": numeric_cols, "cells": matrix}


def _read_normalized_csv(path: Path) -> tuple[list[str], list[dict[str, Any]], list[str], list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = [c.strip() for c in (reader.fieldnames or []) if c and c.strip()]
        raw_rows: list[dict[str, str]] = []
        for row in reader:
            cleaned = {k.strip(): (v.strip() if isinstance(v, str) else "") for k, v in row.items() if k}
            if any(cleaned.values()):
                raw_rows.append(cleaned)

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    for col in columns:
        non_empty = [r.get(col, "") for r in raw_rows if r.get(col, "").lower() not in MISSING_VALUES]
        if not non_empty:
            categorical_cols.append(col)
            continue
        parsed_count = sum(1 for v in non_empty if _parse_float(v) is not None)
        if parsed_count / len(non_empty) >= 0.85:
            numeric_cols.append(col)
        else:
            categorical_cols.append(col)

    parsed_rows: list[dict[str, Any]] = []
    for r in raw_rows:
        out: dict[str, Any] = {}
        for col in columns:
            val = r.get(col, "")
            if val.lower() in MISSING_VALUES:
                out[col] = None
            elif col in numeric_cols:
                out[col] = _parse_float(val)
            else:
                out[col] = val
        parsed_rows.append(out)

    return columns, parsed_rows, numeric_cols, categorical_cols


def _is_safe_subpath(root: Path, candidate: Path) -> bool:
    try:
        resolved_root = root.resolve()
        resolved_cand = candidate.resolve()
        return resolved_cand.is_relative_to(resolved_root)
    except (OSError, ValueError):
        return False


def _validate_and_decode_image(file_storage) -> tuple[Image.Image, dict[str, Any]]:
    """Validate uploaded image in memory and return RGB PIL Image + safe metadata."""
    filename = (file_storage.filename or "").strip()
    if not filename:
        raise ValueError("Please choose an image file before running prediction.")
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError(
            "Unsupported file type. Please upload a JPG, JPEG, PNG, or WebP image."
        )

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("Uploaded file is empty. Please select a valid image.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError("Image exceeds the 8 MB upload limit.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            img_format = (probe.format or "").upper()
            if img_format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError(
                    "Invalid image format. Only real JPG, PNG, and WebP images are accepted."
                )
            width, height = probe.size
            if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
                raise ValueError(
                    f"Image is too small ({width}×{height} px). Minimum size is {MIN_IMAGE_DIM}×{MIN_IMAGE_DIM} px."
                )
            if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
                raise ValueError(
                    f"Image dimensions ({width}×{height} px) exceed the maximum allowed {MAX_IMAGE_DIM} px."
                )
            probe.verify()

        with Image.open(io.BytesIO(raw_bytes)) as decoded:
            decoded.load()
            normalized = ImageOps.exif_transpose(decoded).convert("RGB")
            rgb_copy = normalized.copy()
    except Image.DecompressionBombError as exc:
        raise ValueError("Image resolution is too large to process safely.") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file could not be decoded as a valid image.") from exc

    meta = {
        "width": rgb_copy.width,
        "height": rgb_copy.height,
        "format": img_format,
        "mode_converted": "RGB",
        "size_bytes": len(raw_bytes),
    }
    return rgb_copy, meta


IMAGE_SPLIT_LABELS: tuple[tuple[str, str], ...] = (
    ("train", "Training"),
    ("validation", "Validation"),
    ("test", "Testing"),
)


def _int_map(raw: Any) -> dict[str, int]:
    """Return {key: int} for a report mapping, dropping anything that is not a count."""
    if not isinstance(raw, dict):
        return {}
    return {
        str(key): int(value)
        for key, value in raw.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def _split_maps(raw: Any) -> dict[str, dict[str, int]]:
    """Normalise a per-split mapping ({'train': {...}, 'validation': {...}}) from a report."""
    if not isinstance(raw, dict):
        return {}
    alias = {"val": "validation"}
    out: dict[str, dict[str, int]] = {}
    for key, value in raw.items():
        counts = _int_map(value)
        if counts:
            out[alias.get(str(key).lower(), str(key).lower())] = counts
    return out


def _image_dataset_summary(root: Path) -> dict[str, Any]:
    """Read the A3 ``reports/images/dataset.json`` exploration summary.

    Every number is read from the report; nothing about the owner's dataset is hardcoded.
    When the artifact is missing the caller still gets a stable, honest ``ready: False``
    shape so the explorer can explain what is missing instead of inventing statistics.
    """
    path = root / "reports" / "images" / "dataset.json"
    status, data, message = _read_json_artifact(path)
    summary: dict[str, Any] = {
        "ready": False,
        "status": status,
        "message": message or "Image dataset statistics are waiting for reports/images/dataset.json.",
        "source": "reports/images/dataset.json",
        "splits": [],
        "retained_counts": {},
        "official_annotation_counts": {},
        "total_retained": None,
        "total_official": None,
        "exclusions": [],
        "exclusion_count": None,
        "exclusions_by_reason": {},
        "class_distribution_by_split": {},
        "breed_distribution_by_split": {},
        "dimensions": {},
    }
    if status != "ready" or not isinstance(data, dict):
        return summary

    retained = _int_map(data.get("retained_counts"))
    official = _int_map(data.get("official_annotation_counts"))
    exclusions = [item for item in data.get("exclusions") or [] if isinstance(item, dict)]
    by_reason: dict[str, int] = {}
    for item in exclusions:
        reason = str(item.get("reason") or "unspecified")
        by_reason[reason] = by_reason.get(reason, 0) + 1

    # "Splits" means the retained model partitions. The official annotation counts use different
    # names (trainval/test) and are reported separately so the two never get mixed up.
    known = {key for key, _ in IMAGE_SPLIT_LABELS}
    split_source = retained or official
    splits: list[dict[str, Any]] = []
    for key, label in IMAGE_SPLIT_LABELS:
        if key in split_source:
            splits.append(
                {
                    "id": key,
                    "label": label,
                    "retained": retained.get(key),
                    "official": official.get(key),
                }
            )
    for key in split_source:
        if key not in known:
            splits.append(
                {
                    "id": key,
                    "label": key.replace("_", " ").title(),
                    "retained": retained.get(key),
                    "official": official.get(key),
                }
            )

    dimensions = {
        str(key): {str(k): v for k, v in value.items() if isinstance(v, (int, float))}
        for key, value in (data.get("dimensions") or {}).items()
        if isinstance(value, dict)
    }
    summary.update(
        {
            "ready": True,
            "message": None,
            "splits": splits,
            "retained_counts": retained,
            "official_annotation_counts": official,
            "total_retained": sum(retained.values()) if retained else None,
            "total_official": sum(official.values()) if official else None,
            "exclusions": exclusions,
            "exclusion_count": len(exclusions) if isinstance(data.get("exclusions"), list) else None,
            "exclusions_by_reason": dict(sorted(by_reason.items(), key=lambda kv: (-kv[1], kv[0]))),
            "class_distribution_by_split": _split_maps(data.get("class_distribution")),
            "breed_distribution_by_split": _split_maps(data.get("breed_distribution")),
            "dimensions": dimensions,
        }
    )
    return summary


def _extract_image_gallery(root: Path) -> dict[str, Any]:
    """Read the real A3 dataset metadata (reports/images/charts.json + dataset.json)."""
    charts_path = root / "reports" / "images" / "charts.json"
    status, data, message = _read_json_artifact(charts_path)
    summary = _image_dataset_summary(root)
    if status != "ready" or not isinstance(data, dict):
        return {
            "status": status,
            "ready": False,
            "message": message
            or "Image dataset gallery metadata is waiting for A3 reports/images/charts.json.",
            "items": [],
            "class_counts": None,
            "class_distribution_by_split": summary["class_distribution_by_split"],
            "breed_counts": None,
            "breed_distribution_by_split": summary["breed_distribution_by_split"],
            "mistakes": [],
            "correct_examples": [],
            "example_models": [],
            "example_default_model": None,
            "dataset_summary": summary,
            "total_images": summary["total_retained"],
            "split_counts": None,
            "image_dimensions": summary["dimensions"],
        }

    raw_items = data.get("sample_gallery") or data.get("gallery") or data.get("samples") or []
    raw_mistakes = data.get("sample_mistakes") or data.get("mistakes") or []
    class_counts = data.get("class_distribution") or data.get("class_counts")
    breed_counts = data.get("breed_distribution") or data.get("breed_counts") or data.get("breeds")

    def normalize_entry(entry: Any, idx: int, default_kind: str) -> dict[str, Any] | None:
        if not isinstance(entry, dict):
            return None
        label = (
            entry.get("truth")
            or entry.get("label")
            or entry.get("true_label")
            or entry.get("species")
            or entry.get("class")
        )
        rel_path = entry.get("path") or entry.get("image_path") or entry.get("file") or ""
        url = None
        if isinstance(rel_path, str) and rel_path:
            # A3 stores repository-relative paths; Windows runs contain backslashes.
            cleaned = rel_path.replace("\\", "/").lstrip("/")
            if cleaned.startswith("data/images/") or cleaned.startswith("reports/images/"):
                url = f"/api/image-asset/{cleaned}"
        title = entry.get("title") or entry.get("filename") or entry.get("name") or entry.get("breed")
        return {
            "id": str(entry.get("id") or f"{default_kind}-{idx}"),
            "title": str(title or f"Sample {idx + 1}"),
            "label": str(label) if label is not None else "Unknown",
            "predicted_label": str(entry.get("prediction") or entry.get("predicted_label") or "") or None,
            "split": str(entry.get("split") or entry.get("partition")) if (entry.get("split") or entry.get("partition")) else None,
            "model_id": str(entry.get("model_id")) if entry.get("model_id") else None,
            "confidence": entry.get("confidence"),
            "breed": str(entry.get("breed") or entry.get("breed_id")) if (entry.get("breed") or entry.get("breed_id")) else None,
            "correct": entry.get("correct"),
            "url": url,
            "source": "oxford_iiit_pet",
        }

    items = [x for i, e in enumerate(raw_items) if (x := normalize_entry(e, i, "sample"))]
    mistakes = [x for i, e in enumerate(raw_mistakes) if (x := normalize_entry(e, i, "mistake"))]

    # A3 writes charts.json -> prediction_examples: {model_id: {correct: [...], incorrect: [...]}}
    example_models: list[dict[str, Any]] = []
    raw_examples = data.get("prediction_examples")
    if isinstance(raw_examples, dict):
        for model_id, groups in raw_examples.items():
            if not isinstance(groups, dict):
                continue
            correct = [
                entry
                for i, raw in enumerate(groups.get("correct") or [])
                if (entry := normalize_entry(raw, i, "correct"))
            ]
            incorrect = [
                entry
                for i, raw in enumerate(groups.get("incorrect") or [])
                if (entry := normalize_entry(raw, i, "incorrect"))
            ]
            if correct or incorrect:
                example_models.append({"id": str(model_id), "correct": correct, "incorrect": incorrect})

    default_example_model = example_models[0]["id"] if example_models else None
    metrics_status, metrics_data, _ = _read_json_artifact(root / "reports" / "images" / "metrics.json")
    if metrics_status == "ready" and isinstance(metrics_data, dict):
        best = metrics_data.get("best_model_id")
        if isinstance(best, str) and any(model["id"] == best for model in example_models):
            default_example_model = best

    class_by_split = summary["class_distribution_by_split"]
    if not class_by_split:
        class_by_split = _split_maps({"train": class_counts}) if class_counts else {}
    breed_by_split = summary["breed_distribution_by_split"]
    if not breed_by_split:
        breed_by_split = _split_maps(breed_counts)
        if not breed_by_split and isinstance(breed_counts, dict):
            breed_by_split = {"train": _int_map(breed_counts)}
    dimensions = summary["dimensions"] or {
        str(key): {str(k): v for k, v in value.items() if isinstance(v, (int, float))}
        for key, value in (data.get("image_dimension_statistics") or {}).items()
        if isinstance(value, dict)
    }
    retained = summary["retained_counts"]
    split_counts = (
        {label: retained[key] for key, label in IMAGE_SPLIT_LABELS if key in retained}
        if retained
        else data.get("split_counts")
    )

    return {
        "status": "ready",
        "ready": True,
        "message": None,
        "items": items,
        "mistakes": mistakes,
        "correct_examples": next(
            (m["correct"] for m in example_models if m["id"] == default_example_model), []
        ),
        "example_models": example_models,
        "example_default_model": default_example_model,
        "class_counts": class_counts,
        "class_distribution_by_split": class_by_split,
        "breed_counts": breed_by_split.get("train") or (breed_counts if isinstance(breed_counts, dict) else None),
        "breed_distribution_by_split": breed_by_split,
        "dataset_summary": summary,
        "image_dimensions": dimensions,
        "total_images": summary["total_retained"] or data.get("total_images"),
        "split_counts": split_counts,
    }


def _is_nonempty_model_file(path: Path) -> bool:
    """Return True only for regular non-hidden, non-empty files with a recognized model extension."""
    if not path.is_file() or path.name.startswith("."):
        return False
    lower_name = path.name.lower()
    if lower_name in {"readme", "readme.md", "readme.txt", "license", "license.md"}:
        return False
    if path.suffix.lower() not in VALID_MODEL_ARTIFACT_EXTENSIONS:
        return False
    try:
        return path.stat().st_size > 0
    except OSError:
        return False


def _is_valid_manifest_target(models_dir: Path, rel_entry: Any) -> bool:
    """Validate a manifest-referenced artifact file without treating docs or empty files as models."""
    if not isinstance(rel_entry, str) or not rel_entry.strip():
        return False
    candidate = models_dir / rel_entry.strip()
    if not _is_safe_subpath(models_dir, candidate):
        return False
    if not candidate.is_file() or candidate.name.startswith("."):
        return False
    lower_name = candidate.name.lower()
    if lower_name in {"readme", "readme.md", "readme.txt", "license", "license.md"}:
        return False
    if candidate.suffix.lower() in {".md", ".txt", ".rst"}:
        return False
    try:
        return candidate.stat().st_size > 0
    except OSError:
        return False


def _load_artifact_manifest(models_dir: Path) -> tuple[str | None, dict[str, list[str]] | None]:
    """Read optional models/<task>/manifest.json or artifacts.json mapping model_id -> file list."""
    for filename in ARTIFACT_MANIFEST_FILENAMES:
        manifest_path = models_dir / filename
        if not manifest_path.is_file():
            continue
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue

        entries: dict[str, list[str]] = {}
        models_obj = raw.get("models")
        if isinstance(models_obj, dict):
            for mid, val in models_obj.items():
                if not isinstance(mid, str):
                    continue
                if isinstance(val, str):
                    entries[mid] = [val]
                elif isinstance(val, list):
                    entries[mid] = [str(x) for x in val if isinstance(x, str)]
                elif isinstance(val, dict):
                    files = val.get("files") or val.get("artifacts")
                    if isinstance(files, list):
                        entries[mid] = [str(x) for x in files if isinstance(x, str)]
                    else:
                        single = val.get("artifact") or val.get("path") or val.get("file")
                        if isinstance(single, str):
                            entries[mid] = [single]
            return filename, entries

        if isinstance(models_obj, list):
            for item in models_obj:
                if not isinstance(item, dict):
                    continue
                mid = item.get("id") or item.get("model_id")
                if not isinstance(mid, str):
                    continue
                files = item.get("files") or item.get("artifacts")
                if isinstance(files, list):
                    entries[mid] = [str(x) for x in files if isinstance(x, str)]
                else:
                    single = item.get("artifact") or item.get("path") or item.get("file")
                    if isinstance(single, str):
                        entries[mid] = [single]
            return filename, entries

        artifacts_obj = raw.get("artifacts")
        if isinstance(artifacts_obj, dict):
            for mid, val in artifacts_obj.items():
                if isinstance(mid, str):
                    if isinstance(val, str):
                        entries[mid] = [val]
                    elif isinstance(val, list):
                        entries[mid] = [str(x) for x in val if isinstance(x, str)]
            return filename, entries
    return None, None


def _matches_model_token(filename: str, model_id: str) -> bool:
    """Match model_id on non-alphanumeric boundaries; prevent 'hog_knn' matching 'knn'."""
    stem = Path(filename).stem.lower()
    mid = model_id.lower()
    if mid in {"knn", "svm"} and "hog" in stem:
        return False
    pattern = rf"(?<![a-z0-9]){re.escape(mid)}(?![a-z0-9])"
    return bool(re.search(pattern, stem))


def _task_status(app: Flask, task: str) -> dict[str, Any]:
    """Compute lightweight 4-tier per-model readiness without loading heavy ML libraries."""
    root = _repo_root(app)
    spec = TASKS_CATALOG[task]
    metrics_file = root / spec["metrics_path"]
    charts_file = root / spec["charts_path"]
    models_dir = root / spec["models_dir"]
    csv_path = root / spec["csv_path"] if spec["csv_path"] else None

    module_present = _check_module_exists(spec["module"])
    verified_set: set[tuple[str, str]] = app.extensions.get("verified_predictors", set())

    candidate_artifacts: list[Path] = []
    ignored_non_artifact_files: list[str] = []
    manifest_name: str | None = None
    manifest_map: dict[str, list[str]] | None = None

    if models_dir.is_dir():
        manifest_name, manifest_map = _load_artifact_manifest(models_dir)
        for child in sorted(models_dir.iterdir(), key=lambda p: p.name):
            if child.name.startswith("."):
                continue
            if child.is_file():
                if _is_nonempty_model_file(child):
                    candidate_artifacts.append(child)
                elif manifest_name is None or child.name != manifest_name:
                    ignored_non_artifact_files.append(child.name)

    per_model: dict[str, dict[str, Any]] = {}
    artifact_ready_count = 0
    verified_count = 0
    missing_models: list[str] = []

    for model_meta in spec["models"]:
        mid = model_meta["id"]
        has_artifacts = False
        matched_files: list[str] = []

        if manifest_map is not None:
            declared = manifest_map.get(mid, [])
            valid_declared = [rel for rel in declared if _is_valid_manifest_target(models_dir, rel)]
            if valid_declared:
                has_artifacts = True
                matched_files = valid_declared
        else:
            matches = [p.name for p in candidate_artifacts if _matches_model_token(p.name, mid)]
            if matches:
                has_artifacts = True
                matched_files = matches

        is_verified = (task, mid) in verified_set and has_artifacts and module_present
        if has_artifacts:
            artifact_ready_count += 1
        else:
            missing_models.append(mid)
        if is_verified:
            verified_count += 1

        if is_verified:
            m_state = "verified_ready"
        elif has_artifacts and module_present:
            m_state = "artifacts_present"
        elif has_artifacts:
            m_state = "partially_ready"
        else:
            m_state = "not_ready"

        per_model[mid] = {
            "state": m_state,
            "label": READINESS_LABELS[m_state],
            "artifacts_present": has_artifacts,
            "verified": is_verified,
            "matched_files": matched_files,
        }

    total_models = len(spec["models"])
    all_artifacts_present = total_models > 0 and artifact_ready_count == total_models
    has_any_artifacts = artifact_ready_count > 0

    if all_artifacts_present and module_present and verified_count == total_models:
        readiness_state = "verified_ready"
    elif all_artifacts_present and module_present:
        readiness_state = "artifacts_present"
    elif has_any_artifacts:
        readiness_state = "partially_ready"
    else:
        readiness_state = "not_ready"

    metrics_status, metrics_data, _ = _read_json_artifact(metrics_file)
    charts_status, _, _ = _read_json_artifact(charts_file)
    csv_rows = _count_csv_rows(csv_path) if csv_path else None

    return {
        "task": task,
        "track": spec["track"],
        "title": spec["title"],
        "dataset_name": spec["dataset_name"],
        "model_count": total_models,
        "module_present": module_present,
        "model_artifacts_present": has_any_artifacts,
        "all_artifacts_present": all_artifacts_present,
        "artifact_ready_count": artifact_ready_count,
        "verified_count": verified_count,
        "missing_models": missing_models,
        "manifest_used": manifest_name,
        "ignored_non_artifact_files": ignored_non_artifact_files,
        "per_model": per_model,
        "readiness_state": readiness_state,
        "readiness_label": READINESS_LABELS[readiness_state],
        "predictor_ready": bool(module_present and all_artifacts_present),
        "metrics_ready": metrics_status == "ready",
        "metrics_status": metrics_status,
        "best_model_id": metrics_data.get("best_model_id") if metrics_data else None,
        "test_count": metrics_data.get("test_count") if metrics_data else None,
        "charts_ready": charts_status == "ready",
        "charts_status": charts_status,
        "csv_ready": csv_rows is not None and csv_rows > 0,
        "csv_rows": csv_rows,
    }


# ---------------------------------------------------------------------------
# Flask application factory
# ---------------------------------------------------------------------------


def create_app(test_config: dict[str, Any] | None = None) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.from_mapping(
        ML_STUDIO_ROOT=BASE_DIR,
        MAX_CONTENT_LENGTH=MAX_UPLOAD_BYTES,
        JSON_SORT_KEYS=False,
    )
    if test_config:
        app.config.update(test_config)
    app.extensions["verified_predictors"] = set()

    @app.after_request
    def _security_headers(response: Response) -> Response:
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        # Intentionally avoid X-Frame-Options: SAMEORIGIN so sandbox/live preview
        # iframe embedding continues to work without blocking.
        return response

    @app.context_processor
    def _inject_globals() -> dict[str, Any]:
        return {
            "app_name": "ML Studio",
            "app_subtitle": "Interactive Machine Learning Lab",
            "tasks_catalog": TASKS_CATALOG,
            "current_endpoint": request.endpoint or "",
        }

    # --- Error handlers ---

    @app.errorhandler(RequestEntityTooLarge)
    def _handle_413(_exc):
        if request.path.startswith("/api/"):
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "payload_too_large",
                        "error": "Upload exceeds the 8 MB maximum file size.",
                    }
                ),
                413,
            )
        return render_template("error.html", code=413, title="File Too Large", message="Uploaded file exceeds the 8 MB limit."), 413

    @app.errorhandler(HTTPException)
    def _handle_http_error(exc: HTTPException):
        code = exc.code or 500
        if request.path.startswith("/api/"):
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": f"http_{code}",
                        "error": exc.description or "Request could not be processed.",
                    }
                ),
                code,
            )
        return (
            render_template(
                "error.html",
                code=code,
                title=exc.name or "Error",
                message=exc.description or "Something went wrong while loading this page.",
            ),
            code,
        )

    @app.errorhandler(Exception)
    def _handle_unexpected(exc: Exception):
        logger.exception("Unhandled error on %s", request.path)
        if request.path.startswith("/api/"):
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "internal_error",
                        "error": "An unexpected server error occurred. Please check server logs.",
                    }
                ),
                500,
            )
        return (
            render_template(
                "error.html",
                code=500,
                title="Unexpected Server Error",
                message="An internal error occurred while rendering this page.",
            ),
            500,
        )

    # --- HTML page routes ---

    @app.route("/")
    def page_home():
        statuses = {task: _task_status(app, task) for task in VALID_TASKS}
        return render_template("home.html", statuses=statuses, active_page="home")

    @app.route("/regression")
    def page_regression():
        return render_template(
            "regression.html",
            task=TASKS_CATALOG["regression"],
            status=_task_status(app, "regression"),
            active_page="regression",
        )

    @app.route("/classification")
    def page_classification():
        return render_template(
            "classification.html",
            task=TASKS_CATALOG["classification"],
            status=_task_status(app, "classification"),
            active_page="classification",
        )

    @app.route("/images")
    def page_images():
        return render_template(
            "images.html",
            task=TASKS_CATALOG["images"],
            status=_task_status(app, "images"),
            demo_samples=EXTERNAL_DEMO_SAMPLES,
            active_page="images",
        )

    @app.route("/comparison")
    def page_comparison():
        statuses = {task: _task_status(app, task) for task in VALID_TASKS}
        initial_task = request.args.get("task", "regression")
        if initial_task not in VALID_TASKS:
            initial_task = "regression"
        return render_template(
            "comparison.html",
            statuses=statuses,
            initial_task=initial_task,
            active_page="comparison",
        )

    @app.route("/explorer")
    def page_explorer():
        statuses = {task: _task_status(app, task) for task in VALID_TASKS}
        initial_task = request.args.get("task", "regression")
        if initial_task not in VALID_TASKS:
            initial_task = "regression"
        return render_template(
            "explorer.html",
            statuses=statuses,
            initial_task=initial_task,
            active_page="explorer",
        )

    @app.route("/about")
    def page_about():
        statuses = {task: _task_status(app, task) for task in VALID_TASKS}
        team_slots = [
            {"id": "slot-a1", "track": "A1", "role": "Regression Pipeline & EDA", "name": "", "notes": "UCI Auto MPG (6 models)"},
            {"id": "slot-a2", "track": "A2", "role": "Structured Classification & EDA", "name": "", "notes": "Palmer Penguins (6 models)"},
            {"id": "slot-a3", "track": "A3", "role": "Image Classification & Vision", "name": "", "notes": "Oxford-IIIT Pet (3 models)"},
            {"id": "slot-a4", "track": "A4", "role": "Web Application & Visualization", "name": "", "notes": "Flask UI, Chart.js & Testing"},
            {"id": "slot-a5", "track": "A5", "role": "Central Integration & Presentation", "name": "", "notes": "Packaging, Verification & Demo"},
        ]
        return render_template(
            "about.html",
            statuses=statuses,
            team_slots=team_slots,
            active_page="about",
        )

    @app.route("/favicon.ico")
    def favicon():
        return send_from_directory(app.static_folder or "static", "assets/favicon.svg", mimetype="image/svg+xml")

    # --- Contract API endpoints ---

    def _run_tabular_prediction(task: str):
        if not request.is_json:
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "invalid_content_type",
                        "error": "Expected Content-Type: application/json.",
                    }
                ),
                400,
            )
        payload = request.get_json(silent=True)
        if payload is None:
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "invalid_json",
                        "error": "Request body could not be parsed as valid JSON.",
                    }
                ),
                400,
            )
        try:
            model_id, features = validate_tabular_payload(task, payload)
        except ValueError as exc:
            details = getattr(exc, "details", None)
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "validation_error",
                        "error": str(exc),
                        "details": details or {},
                    }
                ),
                400,
            )

        try:
            predictor = _load_predictor(task)
            raw_result = predictor(features=features, model_id=model_id)
        except (ModuleNotFoundError, ImportError, AttributeError, FileNotFoundError) as exc:
            logger.info("%s predictor not ready (%s): %s", task, model_id, exc)
            return (
                jsonify(
                    {
                        "status": "not_ready",
                        "code": "model_not_ready",
                        "task": task,
                        "model_id": model_id,
                        "error": (
                            f"The {task} model '{model_id}' is not ready yet. "
                            f"Expected module '{TASKS_CATALOG[task]['module']}' and fitted artifacts "
                            f"under '{TASKS_CATALOG[task]['models_dir']}/'."
                        ),
                    }
                ),
                503,
            )
        except ValueError as exc:
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "model_validation_error",
                        "error": str(exc),
                    }
                ),
                400,
            )
        except Exception as exc:
            logger.exception("Prediction failed for %s/%s", task, model_id)
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "prediction_failed",
                        "task": task,
                        "model_id": model_id,
                        "error": "Prediction failed while invoking the model pipeline. Check server logs.",
                    }
                ),
                500,
            )

        if not isinstance(raw_result, dict):
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "invalid_model_output",
                        "error": "Model predictor returned an unexpected response format.",
                    }
                ),
                502,
            )

        if task == "regression":
            raw_pred = raw_result.get("prediction")
            if isinstance(raw_pred, bool) or raw_pred is None:
                return jsonify({"status": "error", "code": "invalid_model_output", "error": "Model returned a non-numeric MPG prediction."}), 502
            try:
                pred_val = float(raw_pred)
            except (TypeError, ValueError):
                return jsonify({"status": "error", "code": "invalid_model_output", "error": "Model returned a non-numeric MPG prediction."}), 502
            if not math.isfinite(pred_val):
                return jsonify({"status": "error", "code": "invalid_model_output", "error": "Model returned a non-finite MPG prediction."}), 502
            app.extensions["verified_predictors"].add((task, model_id))
            return jsonify(
                {
                    "status": "ok",
                    "task": "regression",
                    "model_id": str(raw_result.get("model_id") or model_id),
                    "prediction": round(pred_val, 4),
                    "unit": "MPG",
                    "features": features,
                }
            )

        # classification
        raw_pred = raw_result.get("prediction")
        if not isinstance(raw_pred, str) or not raw_pred.strip():
            return jsonify({"status": "error", "code": "invalid_model_output", "error": "Model returned an invalid species label."}), 502
        probs = _validate_probabilities(raw_result.get("probabilities"))
        app.extensions["verified_predictors"].add((task, model_id))
        return jsonify(
            {
                "status": "ok",
                "task": "classification",
                "model_id": str(raw_result.get("model_id") or model_id),
                "prediction": raw_pred.strip(),
                "probabilities": probs,
                "features": features,
            }
        )

    @app.route("/api/predict/regression", methods=["POST"])
    def api_predict_regression():
        return _run_tabular_prediction("regression")

    @app.route("/api/predict/classification", methods=["POST"])
    def api_predict_classification():
        return _run_tabular_prediction("classification")

    @app.route("/api/predict/images", methods=["POST"])
    def api_predict_images():
        model_id = (request.form.get("model_id") or "").strip()
        if model_id not in _model_ids("images"):
            valid = ", ".join(sorted(_model_ids("images")))
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "validation_error",
                        "error": f"Invalid or missing model_id. Choose one of: {valid}.",
                    }
                ),
                400,
            )

        upload = request.files.get("image")
        if upload is None:
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "validation_error",
                        "error": "No image file provided. Submit multipart form field 'image'.",
                    }
                ),
                400,
            )

        try:
            rgb_image, image_meta = _validate_and_decode_image(upload)
        except ValueError as exc:
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "invalid_image",
                        "error": str(exc),
                    }
                ),
                400,
            )

        try:
            predictor = _load_predictor("images")
            raw_result = predictor(image=rgb_image, model_id=model_id)
        except (ModuleNotFoundError, ImportError, AttributeError, FileNotFoundError) as exc:
            logger.info("images predictor not ready (%s): %s", model_id, exc)
            return (
                jsonify(
                    {
                        "status": "not_ready",
                        "code": "model_not_ready",
                        "task": "images",
                        "model_id": model_id,
                        "image_meta": image_meta,
                        "error": (
                            f"The image model '{model_id}' is not ready yet. "
                            f"Expected module 'src.image_classification' and fitted artifacts "
                            f"under 'models/images/'."
                        ),
                    }
                ),
                503,
            )
        except ValueError as exc:
            return jsonify({"status": "error", "code": "model_validation_error", "error": str(exc)}), 400
        except Exception:
            logger.exception("Image prediction failed for %s", model_id)
            return (
                jsonify(
                    {
                        "status": "error",
                        "code": "prediction_failed",
                        "task": "images",
                        "model_id": model_id,
                        "error": "Prediction failed while invoking the image model pipeline.",
                    }
                ),
                500,
            )
        finally:
            rgb_image.close()

        if not isinstance(raw_result, dict):
            return jsonify({"status": "error", "code": "invalid_model_output", "error": "Model returned an unexpected format."}), 502

        raw_pred = raw_result.get("prediction")
        if not isinstance(raw_pred, str) or not raw_pred.strip():
            return jsonify({"status": "error", "code": "invalid_model_output", "error": "Model returned an invalid class label."}), 502
        pred_clean = raw_pred.strip()
        if pred_clean.lower() not in {"cat", "dog"}:
            return jsonify({"status": "error", "code": "invalid_model_output", "error": "Image classifier must return 'Cat' or 'Dog'."}), 502
        pred_clean = "Cat" if pred_clean.lower() == "cat" else "Dog"

        probs = _validate_probabilities(raw_result.get("probabilities"))
        app.extensions["verified_predictors"].add(("images", model_id))
        return jsonify(
            {
                "status": "ok",
                "task": "images",
                "model_id": str(raw_result.get("model_id") or model_id),
                "prediction": pred_clean,
                "probabilities": probs,
                "image_meta": image_meta,
                "scope_note": "Binary Cat vs. Dog model only — not general object detection.",
            }
        )

    @app.route("/api/metrics/<task>", methods=["GET"])
    def api_metrics(task: str):
        if task not in VALID_TASKS:
            return jsonify({"status": "error", "code": "unknown_task", "error": f"Unknown task '{task}'."}), 404
        spec = TASKS_CATALOG[task]
        path = _repo_root(app) / spec["metrics_path"]
        status, data, message = _read_json_artifact(path)
        if status != "ready":
            http_code = 200 if status == "not_ready" else 503
            return (
                jsonify(
                    {
                        "status": status,
                        "ready": False,
                        "task": task,
                        "expected_path": spec["metrics_path"],
                        "message": message,
                        "test_count": None,
                        "best_model_id": None,
                        "selection_basis": None,
                        "models": [],
                    }
                ),
                http_code,
            )

        models = data.get("models") if isinstance(data.get("models"), list) else []
        return jsonify(
            {
                "status": "ready",
                "ready": True,
                "task": data.get("task") or task,
                "source": spec["metrics_path"],
                "test_count": data.get("test_count"),
                "best_model_id": data.get("best_model_id"),
                "selection_basis": data.get("selection_basis"),
                "partition": data.get("partition") or data.get("evaluation_partition"),
                "protocol": data.get("protocol") or data.get("cv_protocol"),
                "models": models,
                "extra": {
                    k: v
                    for k, v in data.items()
                    if k
                    not in {
                        "task",
                        "test_count",
                        "best_model_id",
                        "selection_basis",
                        "partition",
                        "evaluation_partition",
                        "protocol",
                        "cv_protocol",
                        "models",
                    }
                },
            }
        )

    @app.route("/api/charts/<task>", methods=["GET"])
    def api_charts(task: str):
        if task not in VALID_TASKS:
            return jsonify({"status": "error", "code": "unknown_task", "error": f"Unknown task '{task}'."}), 404
        spec = TASKS_CATALOG[task]
        path = _repo_root(app) / spec["charts_path"]
        status, data, message = _read_json_artifact(path)
        if status != "ready":
            http_code = 200 if status == "not_ready" else 503
            return (
                jsonify(
                    {
                        "status": status,
                        "ready": False,
                        "task": task,
                        "expected_path": spec["charts_path"],
                        "message": message,
                        "charts": {},
                    }
                ),
                http_code,
            )
        return jsonify(
            {
                "status": "ready",
                "ready": True,
                "task": task,
                "source": spec["charts_path"],
                "charts": data,
            }
        )

    # --- Read-only supporting API endpoints ---

    @app.route("/api/status", methods=["GET"])
    def api_status():
        return jsonify(
            {
                "status": "ok",
                "tasks": {task: _task_status(app, task) for task in VALID_TASKS},
            }
        )

    @app.route("/api/metadata", methods=["GET"])
    def api_metadata():
        return jsonify({"tasks": TASKS_CATALOG})

    @app.route("/api/samples/images", methods=["GET"])
    def api_samples_images():
        root = _repo_root(app)
        gallery = _extract_image_gallery(root)
        dataset_samples = [item for item in gallery["items"] if item.get("url")] if gallery["ready"] else []
        return jsonify(
            {
                "status": "ok",
                "external_demo_samples": EXTERNAL_DEMO_SAMPLES,
                "dataset_samples": dataset_samples,
                "dataset_gallery_ready": gallery["ready"],
            }
        )

    @app.route("/api/dataset/<task>", methods=["GET"])
    def api_dataset(task: str):
        if task not in VALID_TASKS:
            return jsonify({"status": "error", "code": "unknown_task", "error": f"Unknown task '{task}'."}), 404
        root = _repo_root(app)
        spec = TASKS_CATALOG[task]

        if task == "images":
            gallery = _extract_image_gallery(root)
            label_filter = (request.args.get("label") or "").strip().lower()
            items = gallery["items"]
            if label_filter in {"cat", "dog"}:
                items = [it for it in items if str(it.get("label", "")).lower() == label_filter]
            return jsonify(
                {
                    "task": "images",
                    "dataset_name": spec["dataset_name"],
                    "dataset_url": spec["dataset_url"],
                    "license": spec["license"],
                    "expected_path": spec["charts_path"],
                    **gallery,
                    "items": items,
                    "filtered_count": len(items),
                }
            )

        csv_path = root / spec["csv_path"]
        if not csv_path.is_file():
            return jsonify(
                {
                    "status": "not_ready",
                    "ready": False,
                    "task": task,
                    "dataset_name": spec["dataset_name"],
                    "dataset_url": spec["dataset_url"],
                    "license": spec["license"],
                    "expected_path": spec["csv_path"],
                    "message": (
                        f"Normalized CSV '{spec['csv_path']}' has not been generated yet by "
                        f"track {spec['track']}. Dataset tables and charts will populate automatically once integrated."
                    ),
                    "columns": [],
                    "numeric_columns": [],
                    "categorical_columns": [],
                    "rows": [],
                    "total_rows": 0,
                    "filtered_rows": 0,
                }
            )

        try:
            columns, all_rows, numeric_cols, cat_cols = _read_normalized_csv(csv_path)
        except OSError:
            logger.exception("Failed reading CSV %s", csv_path)
            return (
                jsonify(
                    {
                        "status": "invalid_artifact",
                        "ready": False,
                        "task": task,
                        "error": f"Could not read dataset file '{spec['csv_path']}'.",
                    }
                ),
                503,
            )

        # Filtering & search
        search = (request.args.get("search") or "").strip().lower()
        filter_col = (request.args.get("filter_col") or "").strip()
        filter_val = (request.args.get("filter_val") or "").strip()
        filtered = all_rows
        if filter_col in columns and filter_val != "":
            filtered = [r for r in filtered if str(r.get(filter_col) if r.get(filter_col) is not None else "").lower() == filter_val.lower()]
        if search:
            filtered = [
                r
                for r in filtered
                if any(search in str(v).lower() for v in r.values() if v is not None)
            ]

        # Sorting
        sort_col = (request.args.get("sort_col") or "").strip()
        sort_dir = (request.args.get("sort_dir") or "asc").strip().lower()
        if sort_col in columns:
            reverse = sort_dir == "desc"

            def _sort_key(row: dict[str, Any]):
                val = row.get(sort_col)
                if val is None:
                    return (1, 0, "")
                if isinstance(val, (int, float)):
                    return (0, float(val), "")
                return (0, 0.0, str(val).lower())

            filtered = sorted(filtered, key=_sort_key, reverse=reverse)

        # Pagination
        try:
            limit = max(1, min(100, int(request.args.get("limit", 15))))
        except ValueError:
            limit = 15
        try:
            offset = max(0, int(request.args.get("offset", 0)))
        except ValueError:
            offset = 0
        page_rows = filtered[offset : offset + limit]

        # Summary stats, histogram, correlation, distributions
        try:
            bins = max(5, min(40, int(request.args.get("bins", 12))))
        except ValueError:
            bins = 12

        feature = (request.args.get("feature") or "").strip()
        if feature not in numeric_cols:
            feature = numeric_cols[0] if numeric_cols else ""

        missing_counts = {
            c: sum(1 for r in all_rows if r.get(c) is None) for c in columns
        }
        numeric_summary = {}
        for c in numeric_cols:
            vals = [r[c] for r in filtered if isinstance(r.get(c), (int, float))]
            numeric_summary[c] = _compute_numeric_stats(vals)

        histogram = (
            _compute_histogram(
                [r[feature] for r in filtered if isinstance(r.get(feature), (int, float))],
                bins=bins,
            )
            if feature
            else {"labels": [], "counts": [], "edges": []}
        )

        # Grouping columns for the explorer charts. Only low-cardinality columns qualify:
        # a 305-value column such as Auto MPG's car_name makes an unreadable colour legend,
        # so grouping defaults to the smallest useful categorical field (e.g. origin).
        cardinality: dict[str, int] = {}
        for c in columns:
            cardinality[c] = len({r.get(c) for r in all_rows if r.get(c) is not None})
        dist_cols = [c for c in cat_cols if 1 <= cardinality.get(c, 0) <= 20]
        for discrete_hint in ("origin", "cylinders", "species", "island", "sex"):
            if discrete_hint in columns and discrete_hint not in dist_cols:
                if 1 <= cardinality.get(discrete_hint, 0) <= 12:
                    dist_cols.append(discrete_hint)
        dist_cols.sort(key=lambda c: (cardinality.get(c, 0), columns.index(c)))
        # Prefer the track's own target class as the default grouping when it is categorical:
        # for the penguins data that is the three-species label rather than an arbitrary field.
        target_col = spec.get("target_name")
        if target_col in dist_cols:
            dist_cols.insert(0, dist_cols.pop(dist_cols.index(target_col)))

        distributions: dict[str, dict[str, int]] = {}
        filter_options: dict[str, list[str]] = {}
        for c in dist_cols:
            counts: dict[str, int] = {}
            for r in filtered:
                k = "Missing" if r.get(c) is None else str(r.get(c))
                counts[k] = counts.get(k, 0) + 1
            distributions[c] = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

            uniq = sorted({str(r.get(c)) for r in all_rows if r.get(c) is not None})
            if len(uniq) <= 20:
                filter_options[c] = uniq

        correlation = _compute_correlation_matrix(filtered, numeric_cols[:10]) if len(numeric_cols) >= 2 else None

        # Grouped boxplot stats for feature split by selected categorical column
        group_col = (request.args.get("group_col") or "").strip()
        if group_col not in dist_cols:
            group_col = "species" if "species" in dist_cols else ("origin" if "origin" in dist_cols else (dist_cols[0] if dist_cols else ""))
        grouped_boxplot: dict[str, Any] | None = None
        if feature and group_col:
            groups: dict[str, list[float]] = {}
            for r in filtered:
                val = r.get(feature)
                if not isinstance(val, (int, float)):
                    continue
                gkey = "Missing" if r.get(group_col) is None else str(r.get(group_col))
                groups.setdefault(gkey, []).append(float(val))
            grouped_boxplot = {
                "feature": feature,
                "group_col": group_col,
                "groups": [
                    {"label": gk, "stats": _compute_numeric_stats(gv), "values": [round(x, 4) for x in gv[:300]]}
                    for gk, gv in sorted(groups.items())
                    if gv
                ],
            }

        include_plot = request.args.get("include_plot_data", "0") == "1"
        plot_rows = filtered[:1000] if include_plot else []

        return jsonify(
            {
                "status": "ready",
                "ready": True,
                "task": task,
                "source": spec["csv_path"],
                "dataset_name": spec["dataset_name"],
                "dataset_url": spec["dataset_url"],
                "license": spec["license"],
                "columns": columns,
                "numeric_columns": numeric_cols,
                "categorical_columns": cat_cols,
                "distribution_columns": dist_cols,
                "filter_options": filter_options,
                "total_rows": len(all_rows),
                "filtered_rows": len(filtered),
                "limit": limit,
                "offset": offset,
                "rows": page_rows,
                "plot_rows": plot_rows,
                "missing_counts": missing_counts,
                "summary": numeric_summary,
                "active_feature": feature,
                "bins": bins,
                "histogram": histogram,
                "distributions": distributions,
                "correlation": correlation,
                "grouped_boxplot": grouped_boxplot,
            }
        )

    @app.route("/api/image-asset/<path:relpath>", methods=["GET"])
    def api_image_asset(relpath: str):
        cleaned = relpath.replace("\\", "/").lstrip("/")
        if ".." in Path(cleaned).parts:
            abort(403)
        root = _repo_root(app)
        allowed_roots = [root / "data" / "images", root / "reports" / "images"]
        candidate = (root / cleaned).resolve()
        if candidate.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
            abort(403)
        if not any(_is_safe_subpath(ar, candidate) for ar in allowed_roots):
            abort(403)
        if not candidate.is_file():
            abort(404)
        return send_from_directory(candidate.parent, candidate.name)

    return app


app = create_app()


if __name__ == "__main__":
    # Default to localhost for safe local execution.
    # Set FLASK_HOST=0.0.0.0 explicitly for container/Arena previews or hosted deployment.
    host = os.environ.get("FLASK_HOST", "127.0.0.1")
    port = int(os.environ.get("FLASK_PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0").lower() in {"1", "true", "yes"}
    app.run(host=host, port=port, debug=debug)

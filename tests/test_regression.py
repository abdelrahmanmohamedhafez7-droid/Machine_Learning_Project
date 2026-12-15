"""Unit and integration tests for the A1 Regression track (UCI Auto MPG)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import regression as reg

SAMPLE_CAR = {
    "cylinders": 4,
    "displacement": 113.0,
    "horsepower": 95.0,
    "weight": 2372.0,
    "acceleration": 15.0,
    "model_year": 70,
    "origin": 3,
}


def test_raw_and_normalized_dataset_integrity() -> None:
    assert reg.RAW_DATA_PATH.exists(), "Raw UCI auto-mpg.data must be preserved."
    assert reg.RAW_NAMES_PATH.exists(), "Raw UCI auto-mpg.names must be preserved."
    assert reg.CSV_PATH.exists(), "Normalized auto_mpg.csv must exist."
    assert reg.DATA_METADATA_PATH.exists(), "Dataset metadata.json must exist."

    meta = json.loads(reg.DATA_METADATA_PATH.read_text(encoding="utf-8"))
    assert meta["license"] == "CC BY 4.0"
    assert reg.sha256_file(reg.RAW_DATA_PATH) == meta["raw_files"]["auto-mpg.data"]["sha256"]

    df = reg.load_dataset()
    assert df.shape == (398, 9)
    assert list(df.columns) == reg.ALL_COLUMNS
    assert int(df["horsepower"].isna().sum()) == 6
    assert int(df.drop(columns=["horsepower"]).isna().sum().sum()) == 0
    assert int(df.duplicated().sum()) == 0
    assert set(df["origin"].unique()) == {1, 2, 3}


def test_split_excludes_car_name_and_is_reproducible() -> None:
    df = reg.load_dataset()
    X_train, X_test, y_train, y_test = reg.split_data(df)
    X_train_2, X_test_2, y_train_2, y_test_2 = reg.split_data(df)

    assert list(X_train.columns) == reg.FEATURE_COLUMNS
    assert "car_name" not in X_train.columns
    assert "mpg" not in X_train.columns
    assert len(X_train) == 318
    assert len(X_test) == 80
    assert set(X_train.index).isdisjoint(set(X_test.index))
    assert X_train.index.equals(X_train_2.index)
    assert X_test.index.equals(X_test_2.index)
    assert y_train.equals(y_train_2)
    assert y_test.equals(y_test_2)


def test_imputer_fits_on_training_split_only() -> None:
    df = reg.load_dataset()
    X_train, _, _, _ = reg.split_data(df)
    train_hp_median = float(X_train["horsepower"].median())

    model = reg.load_model("svr")
    num_imputer = model.named_steps["preprocessor"].named_transformers_["numeric"].named_steps["imputer"]
    # Column order in NUMERIC_FEATURES: cylinders, displacement, horsepower, weight, acceleration, model_year
    hp_idx = reg.NUMERIC_FEATURES.index("horsepower")
    assert math.isclose(float(num_imputer.statistics_[hp_idx]), train_hp_median, rel_tol=1e-9, abs_tol=1e-9)

    # Confirm missing horsepower at inference equals plugging in the training median.
    pred_none = reg.predict(dict(SAMPLE_CAR, horsepower=None), "svr")["prediction"]
    pred_median = reg.predict(dict(SAMPLE_CAR, horsepower=train_hp_median), "svr")["prediction"]
    assert math.isclose(pred_none, pred_median, abs_tol=1e-9)


def test_saved_models_reload_and_match_metrics_json() -> None:
    df = reg.load_dataset()
    _, X_test, _, y_test = reg.split_data(df)
    metrics_report = json.loads(reg.METRICS_PATH.read_text(encoding="utf-8"))

    assert set(metrics_report["models"][i]["id"] for i in range(len(metrics_report["models"]))) == set(
        reg.MODEL_IDS
    )
    for entry in metrics_report["models"]:
        mid = entry["id"]
        path = reg.get_model_path(mid)
        assert path.exists(), f"Missing model artifact: {path}"

        pipeline = reg.load_model(mid)
        preds = pipeline.predict(X_test)
        assert len(preds) == len(X_test)
        assert np.all(np.isfinite(preds))

        computed = reg.compute_regression_metrics(y_test, preds)
        assert computed == entry["metrics"], f"Saved model metrics mismatch for {mid}"


def test_linear_pipeline_reproduces_saved_artifact() -> None:
    df = reg.load_dataset()
    X_train, X_test, y_train, _ = reg.split_data(df)
    fresh = reg.build_model_pipelines(random_state=42)["linear"].fit(X_train, y_train)
    saved = reg.load_model("linear")
    assert np.allclose(fresh.predict(X_test), saved.predict(X_test), atol=1e-9)


@pytest.mark.parametrize("model_id", reg.MODEL_IDS)
def test_predict_interface_returns_contract_shape(model_id: str) -> None:
    out = reg.predict(SAMPLE_CAR, model_id)
    assert set(out.keys()) == {"model_id", "prediction"}
    assert out["model_id"] == model_id
    assert isinstance(out["prediction"], (int, float))
    assert not isinstance(out["prediction"], bool)
    assert math.isfinite(out["prediction"])
    assert 5.0 < out["prediction"] < 60.0


def test_predict_validation_and_missing_model_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="features must be a dict"):
        reg.predict(["not", "a", "dict"], "svr")  # type: ignore[arg-type]

    incomplete = dict(SAMPLE_CAR)
    incomplete.pop("weight")
    with pytest.raises(ValueError, match="Missing required features"):
        reg.predict(incomplete, "svr")

    with pytest.raises(ValueError, match="origin"):
        reg.predict(dict(SAMPLE_CAR, origin=4), "svr")

    with pytest.raises(ValueError, match="boolean"):
        reg.predict(dict(SAMPLE_CAR, cylinders=True), "svr")

    with pytest.raises(ValueError, match="numeric"):
        reg.predict(dict(SAMPLE_CAR, weight="heavy"), "svr")

    with pytest.raises(ValueError, match="finite"):
        reg.predict(dict(SAMPLE_CAR, weight=float("nan")), "svr")

    with pytest.raises(ValueError, match="positive"):
        reg.predict(dict(SAMPLE_CAR, displacement=-10), "svr")

    with pytest.raises(ValueError, match="cannot be null"):
        reg.predict(dict(SAMPLE_CAR, weight=None), "svr")

    with pytest.raises(ValueError, match="Unknown regression model_id"):
        reg.predict(SAMPLE_CAR, "xgboost")

    with pytest.raises(FileNotFoundError, match="Saved model artifact not found"):
        reg.load_model("svr", models_dir=tmp_path)


def test_metrics_json_matches_contract_schema() -> None:
    assert reg.METRICS_PATH.exists()
    data = json.loads(reg.METRICS_PATH.read_text(encoding="utf-8"))

    assert data["task"] == "regression"
    assert isinstance(data["test_count"], int) and data["test_count"] == 80
    assert isinstance(data["best_model_id"], str) and data["best_model_id"] in reg.MODEL_IDS
    assert isinstance(data["selection_basis"], str) and len(data["selection_basis"]) > 0
    assert len(data["models"]) == 6

    required_metric_keys = {"mae", "mse", "rmse", "r2"}
    for entry in data["models"]:
        assert isinstance(entry["id"], str) and entry["id"] in reg.MODEL_IDS
        assert isinstance(entry["name"], str) and len(entry["name"]) > 0
        assert set(entry["metrics"].keys()) == required_metric_keys
        for k, v in entry["metrics"].items():
            assert isinstance(v, (int, float)) and math.isfinite(v), f"Invalid {k} for {entry['id']}"

    best_by_cv = min(data["models"], key=lambda m: m["cv_metrics"]["rmse"])["id"]
    assert data["best_model_id"] == best_by_cv


def test_charts_json_and_figures_integrity() -> None:
    assert reg.CHARTS_PATH.exists()
    charts = json.loads(reg.CHARTS_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(reg.METRICS_PATH.read_text(encoding="utf-8"))

    for key in ("actual_vs_predicted", "residuals", "tuning_comparison"):
        assert key in charts

    for mid in reg.MODEL_IDS:
        avp = charts["actual_vs_predicted"][mid]
        res = charts["residuals"][mid]
        assert len(avp) == 80
        assert len(res) == 80
        for p_avp, p_res in zip(avp, res):
            assert set(p_avp.keys()) == {"actual", "predicted"}
            assert set(p_res.keys()) == {"predicted", "residual"}
            assert math.isclose(p_res["predicted"], p_avp["predicted"], abs_tol=1e-4)
            assert math.isclose(p_res["residual"], p_avp["actual"] - p_avp["predicted"], abs_tol=1e-3)

    tc_by_id = {row["id"]: row for row in charts["tuning_comparison"]}
    assert set(tc_by_id.keys()) == set(reg.MODEL_IDS)
    for entry in metrics["models"]:
        tc = tc_by_id[entry["id"]]
        assert math.isclose(tc["before_rmse"], entry["baseline_cv_metrics"]["rmse"], abs_tol=1e-4)
        assert math.isclose(tc["after_rmse"], entry["cv_metrics"]["rmse"], abs_tol=1e-4)

    expected_plots = (
        "histograms.png",
        "boxplots.png",
        "scatter_features_vs_mpg.png",
        "correlation_matrix.png",
        "actual_vs_predicted.png",
        "residuals.png",
        "model_comparison_before_after.png",
    )
    for filename in expected_plots:
        plot_path = reg.FIGURES_DIR / filename
        assert plot_path.exists(), f"Missing plot {plot_path}"
        assert plot_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert plot_path.stat().st_size > 10_000


def test_cli_predict_smoke() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.regression",
            "predict",
            "--model",
            "svr",
            "--features-json",
            json.dumps(SAMPLE_CAR),
        ],
        cwd=reg.REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["model_id"] == "svr"
    assert isinstance(payload["prediction"], (int, float))
    assert math.isfinite(payload["prediction"])

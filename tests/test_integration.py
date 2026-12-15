"""A5 combined integration tests for the assembled ML Studio application.

Evidence categories used throughout this file:

* REAL      — exercises the committed fitted artifacts, real datasets and real
              report files of tracks A1 and A2 (no fixtures, no stubs).
* SYNTHETIC — builds explicitly labelled fake artifacts/reports inside pytest
              temporary directories. Used only where the real artifact cannot
              exist inside Arena (the owner-local A3 image models).
* GUARD     — asserts a safety property (no training at inference time, no
              network access, honest not-ready behaviour).

Nothing in this module trains a model, downloads data, or writes into the
repository: every path that is written to comes from pytest's tmp_path.
"""

from __future__ import annotations

import io
import json
import socket
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import app as app_module  # noqa: E402
from app import create_app  # noqa: E402
from src import classification as cls_mod  # noqa: E402
from src import image_classification as img_mod  # noqa: E402
from src import regression as reg_mod  # noqa: E402

REG_FEATURES = {
    "cylinders": 4,
    "displacement": 97.0,
    "horsepower": 52.0,
    "weight": 2130.0,
    "acceleration": 24.6,
    "model_year": 82,
    "origin": 2,
}
CLS_FEATURES = {
    "bill_length_mm": 39.1,
    "bill_depth_mm": 18.7,
    "flipper_length_mm": 181.0,
    "body_mass_g": 3750.0,
}

REG_MODEL_IDS = ["linear", "polynomial", "knn", "tree", "forest", "svr"]
CLS_MODEL_IDS = ["logistic", "knn", "tree", "forest", "naive_bayes", "svm"]
IMG_MODEL_IDS = ["hog_knn", "hog_svm", "mobilenetv2"]


@pytest.fixture(scope="module")
def real_client():
    """Client bound to the real repository root (real artifacts and reports)."""
    app = create_app({"TESTING": True, "ML_STUDIO_ROOT": ROOT})
    app.config.update(TESTING=True)
    with app.test_client() as client:
        yield client


@pytest.fixture()
def synthetic_root(tmp_path):
    """Empty repository root used for explicitly synthetic report/artifact fixtures."""
    app = create_app({"TESTING": True, "ML_STUDIO_ROOT": tmp_path})
    with app.test_client() as client:
        yield client, tmp_path


def _png_bytes(color=(90, 140, 200), size=(64, 64)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return buffer.getvalue()


# ===========================================================================
# 1. REAL inference — regression (six models)
# ===========================================================================


@pytest.mark.parametrize("model_id", REG_MODEL_IDS)
def test_real_regression_model_direct_and_api_parity(real_client, model_id):
    direct = reg_mod.predict(dict(REG_FEATURES), model_id)
    assert direct["model_id"] == model_id
    assert isinstance(direct["prediction"], float)
    assert np.isfinite(direct["prediction"])

    response = real_client.post(
        "/api/predict/regression", json={"model_id": model_id, "features": REG_FEATURES}
    )
    assert response.status_code == 200, response.get_json()
    payload = response.get_json()
    assert payload["status"] == "ok"
    assert payload["model_id"] == model_id
    assert payload["unit"] == "MPG"
    assert payload["prediction"] == pytest.approx(round(direct["prediction"], 4), abs=1e-6)
    # A 1982 model with 97 cu.in. displacement should land in a plausible MPG band.
    assert 10 <= payload["prediction"] <= 60


def test_real_regression_all_models_are_distinct_and_reloadable(real_client):
    predictions = {}
    for model_id in REG_MODEL_IDS:
        model_path = ROOT / "models" / "regression" / f"{model_id}.joblib"
        assert model_path.is_file() and model_path.stat().st_size > 0
        predictions[model_id] = reg_mod.predict(dict(REG_FEATURES), model_id)["prediction"]
    # Six different fitted pipelines should not agree exactly on one row.
    assert len({round(v, 6) for v in predictions.values()}) >= 4
    assert predictions["linear"] != predictions["svr"]


def test_regression_input_validation_is_enforced(real_client):
    bad = real_client.post(
        "/api/predict/regression", json={"model_id": "linear", "features": {"cylinders": 4}}
    )
    assert bad.status_code == 400
    assert bad.get_json()["code"] == "validation_error"

    unknown = real_client.post(
        "/api/predict/regression", json={"model_id": "not_a_model", "features": REG_FEATURES}
    )
    assert unknown.status_code == 400

    wrong_type = dict(REG_FEATURES, cylinders="four")
    typed = real_client.post(
        "/api/predict/regression", json={"model_id": "linear", "features": wrong_type}
    )
    assert typed.status_code == 400


# ===========================================================================
# 2. REAL inference — classification (six models)
# ===========================================================================


@pytest.mark.parametrize("model_id", CLS_MODEL_IDS)
def test_real_classification_model_direct_and_api_parity(real_client, model_id):
    direct = cls_mod.predict(dict(CLS_FEATURES), model_id)
    assert direct["model_id"] == model_id
    assert direct["prediction"] in cls_mod.LABELS

    response = real_client.post(
        "/api/predict/classification", json={"model_id": model_id, "features": CLS_FEATURES}
    )
    assert response.status_code == 200, response.get_json()
    payload = response.get_json()
    assert payload["status"] == "ok"
    assert payload["model_id"] == model_id
    assert payload["prediction"] == direct["prediction"]

    probabilities = payload["probabilities"]
    assert isinstance(probabilities, dict) and probabilities, "real pipelines expose probabilities"
    assert set(probabilities) == set(cls_mod.LABELS)
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    assert all(0.0 <= p <= 1.0 for p in probabilities.values())
    # The returned label must be the arg-max of the returned probabilities.
    assert max(probabilities, key=probabilities.get) == payload["prediction"]
    assert probabilities[payload["prediction"]] == pytest.approx(
        max(direct["probabilities"].values()), abs=1e-6
    )


def test_classification_probabilities_track_feature_changes(real_client):
    """A Gentoo-sized penguin must not look like the same bird as an Adelie-sized one."""
    adelie = {
        "bill_length_mm": 38.0,
        "bill_depth_mm": 18.5,
        "flipper_length_mm": 185.0,
        "body_mass_g": 3500.0,
    }
    gentoo = {
        "bill_length_mm": 48.0,
        "bill_depth_mm": 15.0,
        "flipper_length_mm": 220.0,
        "body_mass_g": 5200.0,
    }
    first = real_client.post(
        "/api/predict/classification", json={"model_id": "knn", "features": adelie}
    ).get_json()
    second = real_client.post(
        "/api/predict/classification", json={"model_id": "knn", "features": gentoo}
    ).get_json()
    assert first["probabilities"] != second["probabilities"]
    assert second["prediction"] == "Gentoo"


def test_classification_unknown_label_and_missing_feature_are_rejected(real_client):
    missing = real_client.post(
        "/api/predict/classification",
        json={"model_id": "knn", "features": {"bill_length_mm": 40}},
    )
    assert missing.status_code == 400
    unknown = real_client.post(
        "/api/predict/classification", json={"model_id": "tree", "features": CLS_FEATURES}
    )
    assert unknown.status_code == 200  # tree is a valid model id
    assert real_client.post(
        "/api/predict/classification", json={"model_id": "svm2", "features": CLS_FEATURES}
    ).status_code == 400


# ===========================================================================
# 3. REAL reports — schemas, metrics, honest limitations
# ===========================================================================


def test_regression_report_schema_and_accepted_results(real_client):
    payload = real_client.get("/api/metrics/regression").get_json()
    assert payload["ready"] is True
    assert payload["task"] == "regression"
    assert payload["test_count"] == 80
    assert payload["best_model_id"] == "svr"
    ids = [model["id"] for model in payload["models"]]
    assert ids == REG_MODEL_IDS
    for model in payload["models"]:
        assert set(model["metrics"]) >= {"mae", "mse", "rmse", "r2"}
        assert all(isinstance(v, float) for v in model["metrics"].values())

    svr = next(model for model in payload["models"] if model["id"] == "svr")
    assert svr["metrics"]["r2"] == pytest.approx(0.9272, abs=5e-4)
    assert svr["metrics"]["rmse"] == pytest.approx(1.9790, abs=5e-4)
    # Selection came from training CV, not from the held-out test partition.
    assert "cross-validation" in payload["selection_basis"].lower()
    assert "test" in payload["selection_basis"].lower()


def test_classification_report_schema_and_accepted_results(real_client):
    payload = real_client.get("/api/metrics/classification").get_json()
    assert payload["ready"] is True
    assert payload["test_count"] == 69
    assert payload["best_model_id"] == "knn"
    assert [model["id"] for model in payload["models"]] == CLS_MODEL_IDS
    for model in payload["models"]:
        assert set(model["metrics"]) == {"accuracy", "precision_macro", "recall_macro", "f1_macro"}
    knn = next(model for model in payload["models"] if model["id"] == "knn")
    assert knn["metrics"]["accuracy"] == pytest.approx(1.0)
    basis = payload["selection_basis"].lower()
    assert "cv" in basis or "cross-validation" in basis
    assert "held-out" in basis or "test" in basis


def test_real_chart_schemas_are_present_for_both_tabular_tasks(real_client):
    regression = real_client.get("/api/charts/regression").get_json()
    assert regression["ready"] is True
    reg_keys = set(regression["charts"])
    assert {
        "actual_vs_predicted",
        "residuals",
        "distributions",
        "scatter_vs_mpg",
        "correlation_matrix",
        "tuning_comparison",
        "model_test_comparison",
    } <= reg_keys
    assert set(regression["charts"]["actual_vs_predicted"]) == set(REG_MODEL_IDS)

    classification = real_client.get("/api/charts/classification").get_json()
    assert classification["ready"] is True
    charts = classification["charts"]
    assert set(charts["confusion_matrices"]) == set(CLS_MODEL_IDS)
    for matrix in charts["confusion_matrices"].values():
        assert matrix["labels"] == list(cls_mod.LABELS)
        assert np.array(matrix["matrix"]).shape == (3, 3)
    for key in ("class_distribution", "histograms", "scatter_plots", "box_plots", "correlation"):
        assert key in charts


def test_confusion_matrix_figures_and_report_files_exist():
    for name in (
        "metrics.json",
        "charts.json",
        "classification_reports.json",
        "class_distribution.png",
        "confusion_matrices.png",
        "tuning_comparison.png",
    ):
        path = ROOT / "reports" / "classification" / name
        assert path.is_file() and path.stat().st_size > 0, name
    for name in (
        "metrics.json",
        "charts.json",
        "eda_summary.json",
        "figures/actual_vs_predicted.png",
        "figures/residuals.png",
    ):
        path = ROOT / "reports" / "regression" / name
        assert path.is_file() and path.stat().st_size > 0, name


def test_accepted_artifact_hashes_still_verify():
    """A2 published a full artifact manifest; every listed file must still match."""
    import hashlib

    manifest = json.loads(
        (ROOT / "reports" / "classification" / "artifact_hashes.json").read_text(encoding="utf-8")
    )
    assert manifest["algorithm"] == "sha256"
    artifacts = manifest["artifacts"]
    assert artifacts, "artifact manifest must not be empty"
    for relative, expected in artifacts.items():
        path = ROOT / relative
        assert path.is_file(), f"manifest path missing: {relative}"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == expected, f"hash changed: {relative}"


# ===========================================================================
# 4. REAL datasets and dataset explorer
# ===========================================================================


def test_dataset_explorer_reads_real_csv_files(real_client):
    regression = real_client.get("/api/dataset/regression").get_json()
    assert regression["ready"] is True
    assert regression["total_rows"] == 398
    assert "mpg" in regression["columns"]
    assert regression["rows"]

    classification = real_client.get("/api/dataset/classification").get_json()
    assert classification["ready"] is True
    assert classification["total_rows"] == 344
    assert {"species", "bill_length_mm", "body_mass_g"} <= set(classification["columns"])


def test_dataset_filtering_and_plot_payloads(real_client):
    filtered = real_client.get("/api/dataset/classification?filter_col=species&filter_val=Gentoo")
    assert filtered.status_code == 200
    payload = filtered.get_json()
    assert payload["filtered_rows"] < payload["total_rows"]
    assert {row["species"] for row in payload["rows"]} == {"Gentoo"}
    assert payload["histogram"] and payload["summary"]
    assert payload["correlation"]["cells"] and payload["correlation"]["labels"]
    assert payload["histogram"]["counts"]

    grouped = real_client.get(
        "/api/dataset/classification?feature=body_mass_g&group_col=species"
    ).get_json()
    assert grouped["grouped_boxplot"]["groups"]
    assert all(group["stats"] for group in grouped["grouped_boxplot"]["groups"])

    plotted = real_client.get(
        "/api/dataset/regression?include_plot_data=1&feature=weight&limit=50"
    ).get_json()
    assert plotted["plot_rows"]
    assert plotted["distributions"]


# ===========================================================================
# 5. All fifteen model ids and seven pages
# ===========================================================================


def test_all_fifteen_model_ids_are_exposed(real_client):
    metadata = real_client.get("/api/metadata").get_json()
    tasks = metadata["tasks"]
    collected = [model["id"] for task in tasks.values() for model in task["models"]]
    assert sorted(collected) == sorted(REG_MODEL_IDS + CLS_MODEL_IDS + IMG_MODEL_IDS)
    assert len(collected) == 15
    assert len(tasks) == 3


@pytest.mark.parametrize(
    "path",
    ["/", "/regression", "/classification", "/images", "/comparison", "/explorer", "/about"],
)
def test_all_seven_pages_render_with_real_artifacts(real_client, path):
    response = real_client.get(path)
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "<!DOCTYPE HTML>" in html.upper()
    assert "cdn." not in html and "https://unpkg" not in html
    assert "/static/css/base.css" in html
    assert 'data-theme="' in html  # dark/light theme attribute is server-rendered


def test_regression_page_serves_real_metric_values(real_client):
    html = real_client.get("/regression").get_data(as_text=True)
    assert "UCI Auto MPG" in html
    assert "MPG" in html


def test_offline_assets_are_served_locally(real_client):
    for asset in (
        "/static/vendor/chart.umd.js",
        "/static/vendor/chartjs-plugin-zoom.min.js",
        "/static/vendor/chartjs-chart-boxplot.umd.min.js",
        "/static/vendor/chartjs-chart-matrix.min.js",
        "/static/css/base.css",
        "/static/js/core.js",
        "/static/js/charts.js",
        "/static/js/pages/comparison.js",
        "/static/assets/favicon.svg",
    ):
        response = real_client.get(asset)
        assert response.status_code == 200, asset
        assert response.data


def test_demo_samples_are_listed_and_served(real_client):
    payload = real_client.get("/api/samples/images").get_json()
    assert payload["status"] == "ok"
    assert len(payload["external_demo_samples"]) == 4
    for sample in payload["external_demo_samples"]:
        assert real_client.get(sample["url"]).status_code == 200


# ===========================================================================
# 6. Image track — STATE_A (nothing installed) and STATE_B (owner artifacts)
# ===========================================================================
# The absence scenarios below use isolated temporary repositories, so they stay
# true whether or not the verified owner artifacts are installed in this
# checkout. The acceptance scenarios are skipped explicitly while the owner
# handoff is unavailable and run for real once it is installed.

PINNED_IMAGE_MODELS = {
    "models/images/hog_knn.joblib": (
        "53850ba4c82970125f9a7f6655c28cec938a783ebb1759b0ba56e2b5fbc25e87"
    ),
    "models/images/hog_svm.joblib": (
        "664677f9fafcf5b0edd4229d7bd6c190ed8d32aef95a4239e706c5d99811b18a"
    ),
    "models/images/mobilenetv2.keras": (
        "e0e7611a6010a54867e12018386ccf4076dc0ec4a4eea6d953415674837e7016"
    ),
}
IMAGE_CHECKPOINTS = {
    "models/images/hog_knn.checkpoint.json": "models/images/hog_knn.joblib",
    "models/images/hog_svm.checkpoint.json": "models/images/hog_svm.joblib",
    "models/images/mobilenetv2.checkpoint.json": "models/images/mobilenetv2.keras",
}
IMAGE_REQUIRED_REPORTS = (
    "metrics.json",
    "charts.json",
    "dataset.json",
    "evaluation.json",
    "gallery.png",
    "artifact_sha256.json",
)
DEMO_SAMPLES = (
    ROOT / "static" / "assets" / "samples" / "demo-cat-1.jpg",
    ROOT / "static" / "assets" / "samples" / "demo-dog-1.jpg",
)


def _sha256_path(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _image_artifact_problems(
    root: Path | None = None,
    pinned: dict[str, str] | None = None,
    checkpoints: dict[str, str] | None = None,
    reports: tuple[str, ...] | None = None,
) -> list[str]:
    """Return every reason the verified owner image artifacts are not installed."""
    root = root or ROOT
    pinned = PINNED_IMAGE_MODELS if pinned is None else pinned
    checkpoints = IMAGE_CHECKPOINTS if checkpoints is None else checkpoints
    reports = IMAGE_REQUIRED_REPORTS if reports is None else reports
    problems: list[str] = []
    for relative, expected in pinned.items():
        path = root / relative
        if not path.is_file():
            problems.append(f"missing {relative}")
        elif _sha256_path(path) != expected:
            problems.append(f"hash mismatch {relative}")
    for checkpoint in checkpoints:
        if not (root / checkpoint).is_file():
            problems.append(f"missing {checkpoint}")
    for name in reports:
        if not (root / "reports" / "images" / name).is_file():
            problems.append(f"missing reports/images/{name}")
    return problems


IMAGE_ARTIFACT_PROBLEMS = _image_artifact_problems()
IMAGE_ARTIFACTS_INSTALLED = not IMAGE_ARTIFACT_PROBLEMS


@pytest.fixture()
def owner_image_artifacts():
    """Skip explicitly while the owner-local image handoff is not installed."""
    if not IMAGE_ARTIFACTS_INSTALLED:
        pytest.skip(
            "Real A3 image acceptance pending: the verified owner handoff is not installed "
            "in this checkout (" + "; ".join(IMAGE_ARTIFACT_PROBLEMS[:3]) + "). "
            "Install it with scripts/install_image_artifacts.py and re-run."
        )
    return True


@pytest.fixture()
def empty_models_root(tmp_path):
    """Isolated repository root with an empty models/images directory and no image reports."""
    (tmp_path / "models" / "images").mkdir(parents=True)
    (tmp_path / "models" / "images" / "README.md").write_text("models arrive with the handoff\n")
    client = create_app({"TESTING": True, "ML_STUDIO_ROOT": tmp_path}).test_client()
    return client, tmp_path


def test_isolated_image_task_is_not_ready_without_artifacts(empty_models_root):
    """STATE_A equivalent in an isolated root: a directory alone never means ready."""
    client, root = empty_models_root
    status = client.get("/api/status").get_json()["tasks"]["images"]
    assert status["module_present"] is True
    assert status["artifact_ready_count"] == 0
    assert status["readiness_state"] == "not_ready"
    assert status["predictor_ready"] is False
    assert status["metrics_ready"] is False
    assert status["missing_models"] == IMG_MODEL_IDS
    assert status["ignored_non_artifact_files"] == ["README.md"]

    metrics = client.get("/api/metrics/images").get_json()
    assert metrics["ready"] is False and metrics["status"] == "not_ready"
    assert metrics["models"] == []

    charts = client.get("/api/charts/images").get_json()
    assert charts["ready"] is False and charts["charts"] == {}


@pytest.mark.parametrize("model_id", IMG_MODEL_IDS)
def test_isolated_image_prediction_without_artifacts_is_not_ready(
    empty_models_root, model_id, monkeypatch, tmp_path
):
    """STATE_A equivalent: the prediction path is pointed at an empty models directory."""
    client, _ = empty_models_root
    empty_dir = tmp_path / "empty-image-models"
    empty_dir.mkdir()
    monkeypatch.setattr(img_mod, "MODELS", empty_dir)

    response = client.post(
        "/api/predict/images",
        data={"model_id": model_id, "image": (io.BytesIO(_png_bytes()), "sample.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 503
    payload = response.get_json()
    assert payload["status"] == "not_ready"
    assert "prediction" not in payload and "probabilities" not in payload
    assert payload["image_meta"]["mode_converted"] == "RGB"


def test_repository_image_readiness_matches_artifact_presence(real_client):
    """STATE_A, STATE_B and a half-installed checkout must all report honestly."""
    status = real_client.get("/api/status").get_json()["tasks"]["images"]
    missing_models = [
        problem for problem in IMAGE_ARTIFACT_PROBLEMS if problem.startswith("missing models")
    ]
    if missing_models:
        # STATE_A: nothing installed.
        assert status["artifact_ready_count"] == 0
        assert status["readiness_state"] == "not_ready"
        assert status["predictor_ready"] is False
    elif IMAGE_ARTIFACTS_INSTALLED:
        # STATE_B: the verified owner handoff is installed.
        assert status["artifact_ready_count"] == 3
        assert status["all_artifacts_present"] is True
        assert status["predictor_ready"] is True
        assert status["readiness_state"] in {"artifacts_present", "verified_ready"}
    else:
        # Files are present but are not the verified artifacts: never call it verified.
        assert status["artifact_ready_count"] >= 1
        assert status["readiness_state"] != "verified_ready"


# --- STATE_B: real owner artifacts installed --------------------------------


def test_real_image_artifact_identity(owner_image_artifacts):
    for relative, expected in PINNED_IMAGE_MODELS.items():
        path = ROOT / relative
        assert path.is_file(), relative
        assert _sha256_path(path) == expected, relative

    for checkpoint, model in IMAGE_CHECKPOINTS.items():
        metadata = json.loads((ROOT / checkpoint).read_text(encoding="utf-8"))
        assert metadata["sha256"] == _sha256_path(ROOT / model)
        assert isinstance(metadata["fingerprint"], str) and metadata["fingerprint"]
        if model.endswith(".keras"):
            assert isinstance(metadata["learning_curves"], list)
        else:
            assert isinstance(metadata["tuning"], list) and metadata["tuning"]
            assert isinstance(metadata["best_parameters"], dict)

    manifest = json.loads(
        (ROOT / "reports" / "images" / "artifact_sha256.json").read_text(encoding="utf-8")
    )
    assert manifest == {Path(name).name: digest for name, digest in PINNED_IMAGE_MODELS.items()}


def test_real_image_models_load_and_predict_local_samples(owner_image_artifacts):
    assert DEMO_SAMPLES[0].is_file() and DEMO_SAMPLES[1].is_file()
    for model_id in IMG_MODEL_IDS:
        with Image.open(DEMO_SAMPLES[0]) as image:
            result = img_mod.predict(image, model_id)
        assert result["model_id"] == model_id
        assert result["prediction"] in {"Cat", "Dog"}
        probabilities = result["probabilities"]
        assert set(probabilities) == {"Cat", "Dog"}
        assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-6)
        assert probabilities[result["prediction"]] == pytest.approx(max(probabilities.values()))


def test_real_image_http_matches_direct_inference(owner_image_artifacts, real_client):
    payload_bytes = DEMO_SAMPLES[1].read_bytes()
    for model_id in IMG_MODEL_IDS:
        with Image.open(DEMO_SAMPLES[1]) as image:
            direct = img_mod.predict(image, model_id)
        response = real_client.post(
            "/api/predict/images",
            data={"model_id": model_id, "image": (io.BytesIO(payload_bytes), "demo-dog-1.jpg")},
            content_type="multipart/form-data",
        )
        assert response.status_code == 200, response.get_json()
        payload = response.get_json()
        assert payload["prediction"] == direct["prediction"]
        # The API deliberately rounds probabilities to six decimal places (app.py), so the
        # HTTP payload can differ from direct inference in the last decimal only.
        assert payload["probabilities"] == pytest.approx(direct["probabilities"], abs=1e-6, rel=0)
        assert payload["scope_note"].startswith("Binary Cat vs. Dog model only")


def test_real_image_reports_and_readiness(owner_image_artifacts, real_client):
    metrics = real_client.get("/api/metrics/images").get_json()
    assert metrics["ready"] is True
    assert metrics["test_count"] == 3668
    assert metrics["best_model_id"] == "mobilenetv2"
    assert [model["id"] for model in metrics["models"]] == IMG_MODEL_IDS
    assert {model["id"] for model in metrics["models"]} == set(IMG_MODEL_IDS)

    charts = real_client.get("/api/charts/images").get_json()
    assert charts["ready"] is True
    assert {
        "confusion_matrices",
        "class_distribution",
        "breed_distribution",
        "image_dimension_statistics",
        "learning_curves",
        "tuning_comparison",
        "gallery",
        "prediction_examples",
    } <= set(charts["charts"])
    curve = charts["charts"]["learning_curves"]["mobilenetv2"]
    assert curve and {"epoch", "train_accuracy", "val_accuracy", "train_loss", "val_loss"} <= set(
        curve[0]
    )

    status = real_client.get("/api/status").get_json()["tasks"]["images"]
    assert status["all_artifacts_present"] is True
    assert status["predictor_ready"] is True
    assert status["readiness_state"] in {"artifacts_present", "verified_ready"}

    gallery = real_client.get("/api/dataset/images").get_json()
    assert gallery["status"] == "ready"
    assert gallery["class_counts"]


def test_real_image_prediction_does_not_train_download_or_mutate(owner_image_artifacts, real_client, monkeypatch):
    from sklearn.pipeline import Pipeline

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("fit() was called during image inference")

    def _no_network(*_args, **_kwargs):
        raise AssertionError("network access attempted during image inference")

    import urllib.request

    before = {name: _sha256_path(ROOT / name) for name in PINNED_IMAGE_MODELS}
    monkeypatch.setattr(Pipeline, "fit", _forbidden)
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(urllib.request, "urlopen", _no_network)
    monkeypatch.setattr(urllib.request, "urlretrieve", _no_network)

    payload_bytes = DEMO_SAMPLES[0].read_bytes()
    for model_id in IMG_MODEL_IDS:
        response = real_client.post(
            "/api/predict/images",
            data={"model_id": model_id, "image": (io.BytesIO(payload_bytes), "demo-cat-1.jpg")},
            content_type="multipart/form-data",
        )
        assert response.status_code == 200, response.get_json()

    after = {name: _sha256_path(ROOT / name) for name in PINNED_IMAGE_MODELS}
    assert before == after


def test_image_upload_validation_rejects_bad_files(real_client):
    not_an_image = real_client.post(
        "/api/predict/images",
        data={"model_id": "hog_knn", "image": (io.BytesIO(b"plain text"), "notes.png")},
        content_type="multipart/form-data",
    )
    assert not_an_image.status_code == 400
    assert not_an_image.get_json()["code"] == "invalid_image"

    wrong_extension = real_client.post(
        "/api/predict/images",
        data={"model_id": "hog_knn", "image": (io.BytesIO(_png_bytes()), "sample.gif")},
        content_type="multipart/form-data",
    )
    assert wrong_extension.status_code == 400

    bad_model = real_client.post(
        "/api/predict/images",
        data={"model_id": "resnet", "image": (io.BytesIO(_png_bytes()), "sample.png")},
        content_type="multipart/form-data",
    )
    assert bad_model.status_code == 400

    empty = real_client.post(
        "/api/predict/images",
        data={"model_id": "hog_knn", "image": (io.BytesIO(b""), "empty.png")},
        content_type="multipart/form-data",
    )
    assert empty.status_code == 400


# ===========================================================================
# 7. SYNTHETIC image model fixtures (real A3 code path, fake weights)
# ===========================================================================


@pytest.fixture()
def synthetic_hog_model(tmp_path, monkeypatch):
    """Train a tiny KNN on two synthetic images and expose it as models/images/hog_knn.joblib."""
    import joblib
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    dark = Image.new("RGB", (128, 128), "black")
    striped = Image.fromarray(np.tile(np.arange(128, dtype=np.uint8), (128, 1))).convert("RGB")
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1))
    model.fit([img_mod.hog_features(dark), img_mod.hog_features(striped)], ["Cat", "Dog"])

    models_dir = tmp_path / "images-models"
    models_dir.mkdir()
    joblib.dump(model, models_dir / "hog_knn.joblib")
    monkeypatch.setattr(img_mod, "MODELS", models_dir)
    return dark, striped


def test_synthetic_image_model_end_to_end(real_client, synthetic_hog_model):
    """SYNTHETIC fixture: proves the Flask image path really calls src.image_classification.predict."""
    dark, _ = synthetic_hog_model
    buffer = io.BytesIO()
    dark.save(buffer, format="PNG")
    response = real_client.post(
        "/api/predict/images",
        data={"model_id": "hog_knn", "image": (io.BytesIO(buffer.getvalue()), "dark.png")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200, response.get_json()
    payload = response.get_json()
    assert payload["status"] == "ok"
    assert payload["model_id"] == "hog_knn"
    assert payload["prediction"] in {"Cat", "Dog"}
    assert payload["scope_note"].startswith("Binary Cat vs. Dog model only")

    direct = img_mod.predict(dark, "hog_knn")
    assert payload["prediction"] == direct["prediction"]
    assert payload["probabilities"] == pytest.approx(direct["probabilities"])
    assert sum(payload["probabilities"].values()) == pytest.approx(1.0)
    assert set(payload["probabilities"]) == {"Cat", "Dog"}
    # Confidence values are only ever the ones the model returned.
    assert max(payload["probabilities"].values()) == pytest.approx(
        max(direct["probabilities"].values())
    )


def test_synthetic_image_model_rejects_other_models(real_client, synthetic_hog_model):
    """Only hog_knn exists as a fixture; hog_svm must stay honestly unavailable."""
    dark, _ = synthetic_hog_model
    buffer = io.BytesIO()
    dark.save(buffer, format="JPEG")
    response = real_client.post(
        "/api/predict/images",
        data={"model_id": "hog_svm", "image": (io.BytesIO(buffer.getvalue()), "dark.jpg")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 503
    assert response.get_json()["status"] == "not_ready"


def test_image_model_reload_matches_saved_file(synthetic_hog_model):
    """SYNTHETIC fixture: prediction comes from the saved file, not an in-memory model."""
    import joblib

    dark, striped = synthetic_hog_model
    reloaded = joblib.load(img_mod.MODELS / "hog_knn.joblib")
    features = img_mod.hog_features(dark).reshape(1, -1)
    assert reloaded.predict(features)[0] == img_mod.predict(dark, "hog_knn")["prediction"]
    assert reloaded.predict(img_mod.hog_features(striped).reshape(1, -1))[0] == "Dog"


# ===========================================================================
# 8. SYNTHETIC A3 report schema adaptation (artifacts absent, reports present)
# ===========================================================================


A3_CHARTS = {
    "confusion_matrices": {
        "hog_knn": {"labels": ["Cat", "Dog"], "matrix": [[10, 4], [5, 11]]},
        "hog_svm": {"labels": ["Cat", "Dog"], "matrix": [[12, 2], [3, 13]]},
        "mobilenetv2": {"labels": ["Cat", "Dog"], "matrix": [[15, 0], [1, 14]]},
    },
    "class_distribution": {"Cat": 15, "Dog": 15},
    "breed_distribution": {"Abyssinian": 3, "Beagle": 4},
    "image_dimension_statistics": {"min_width": 200, "max_width": 600, "mean_width": 400.5},
    "learning_curves": {
        "mobilenetv2": [
            {
                "epoch": 1,
                "train_accuracy": 0.61,
                "val_accuracy": 0.64,
                "train_loss": 0.68,
                "val_loss": 0.61,
            },
            {
                "epoch": 2,
                "train_accuracy": 0.78,
                "val_accuracy": 0.75,
                "train_loss": 0.45,
                "val_loss": 0.49,
            },
        ]
    },
    "tuning_comparison": {"hog_svm": [{"params": {"C": 1}, "mean_f1": 0.69}]},
    "gallery": [
        {"id": "s1", "title": "sample-cat", "label": "Cat", "path": "data/images/extracted/images/x.jpg"}
    ],
    "prediction_examples": {
        "mobilenetv2": {
            "correct": [{"name": "a.jpg", "truth": "Cat", "prediction": "Cat", "correct": True}],
            "incorrect": [{"name": "b.jpg", "truth": "Dog", "prediction": "Cat", "correct": False}],
        }
    },
}

A3_METRICS = {
    "task": "images",
    "test_count": 60,
    "best_model_id": "mobilenetv2",
    "selection_basis": "maximum validation macro F1",
    "models": [
        {"id": "hog_knn", "name": "HOG + KNN", "metrics": {"accuracy": 0.67, "f1_macro": 0.5}},
        {"id": "hog_svm", "name": "HOG + SVM", "metrics": {"accuracy": 0.76, "f1_macro": 0.7}},
        {"id": "mobilenetv2", "name": "MobileNetV2", "metrics": {"accuracy": 0.98, "f1_macro": 0.97}},
    ],
}


@pytest.fixture()
def synthetic_a3_reports(synthetic_root):
    """SYNTHETIC A3 report files only — no model binaries are created."""
    client, root = synthetic_root
    reports = root / "reports" / "images"
    reports.mkdir(parents=True)
    (reports / "metrics.json").write_text(json.dumps(A3_METRICS), encoding="utf-8")
    (reports / "charts.json").write_text(json.dumps(A3_CHARTS), encoding="utf-8")
    return client, root


def test_a3_charts_schema_is_passed_through(synthetic_a3_reports):
    client, _ = synthetic_a3_reports
    payload = client.get("/api/charts/images").get_json()
    assert payload["ready"] is True
    charts = payload["charts"]
    assert set(charts) == {
        "confusion_matrices",
        "class_distribution",
        "breed_distribution",
        "image_dimension_statistics",
        "learning_curves",
        "tuning_comparison",
        "gallery",
        "prediction_examples",
    }
    # MobileNetV2 curve fields must be the real ones, per epoch.
    curve = charts["learning_curves"]["mobilenetv2"]
    assert [row["epoch"] for row in curve] == [1, 2]
    for row in curve:
        assert {"epoch", "train_accuracy", "val_accuracy", "train_loss", "val_loss"} <= set(row)


def test_a3_metrics_are_exposed_without_inventing_values(synthetic_a3_reports):
    client, _ = synthetic_a3_reports
    payload = client.get("/api/metrics/images").get_json()
    assert payload["ready"] is True
    assert payload["test_count"] == 60
    assert payload["best_model_id"] == "mobilenetv2"
    assert [model["id"] for model in payload["models"]] == IMG_MODEL_IDS


def test_reports_without_model_artifacts_never_look_verified(synthetic_a3_reports):
    """A metrics file alone must not claim prediction readiness."""
    client, _ = synthetic_a3_reports
    status = client.get("/api/status").get_json()["tasks"]["images"]
    assert status["metrics_ready"] is True
    assert status["charts_ready"] is True
    assert status["artifact_ready_count"] == 0
    assert status["predictor_ready"] is False
    assert status["readiness_state"] == "not_ready"
    assert status["verified_count"] == 0


def test_a3_gallery_and_class_counts_reach_the_explorer(synthetic_a3_reports):
    client, _ = synthetic_a3_reports
    payload = client.get("/api/dataset/images").get_json()
    assert payload["status"] == "ready"
    assert payload["class_counts"] == {"Cat": 15, "Dog": 15}
    assert payload["breed_counts"] == {"Abyssinian": 3, "Beagle": 4}
    assert payload["items"][0]["label"] == "Cat"
    assert payload["items"][0]["url"].startswith("/api/image-asset/")


def test_synthetic_artifact_files_flip_readiness_to_artifacts_present(synthetic_a3_reports):
    """SYNTHETIC placeholder model files prove readiness is driven by real file presence."""
    client, root = synthetic_a3_reports
    models = root / "models" / "images"
    models.mkdir(parents=True)
    for model_id, suffix in (("hog_knn", ".joblib"), ("hog_svm", ".joblib"), ("mobilenetv2", ".keras")):
        (models / f"{model_id}{suffix}").write_bytes(b"synthetic placeholder, not a real model")
    status = client.get("/api/status").get_json()["tasks"]["images"]
    assert status["artifact_ready_count"] == 3
    assert status["all_artifacts_present"] is True
    # Files exist but no genuine prediction has succeeded yet.
    assert status["readiness_state"] == "artifacts_present"
    assert status["verified_count"] == 0


# ===========================================================================
# 9. Missing / corrupt artifacts
# ===========================================================================


def test_corrupt_report_files_are_reported_not_crashed(synthetic_root):
    client, root = synthetic_root
    reports = root / "reports" / "regression"
    reports.mkdir(parents=True)
    (reports / "metrics.json").write_text("{not json", encoding="utf-8")
    (reports / "charts.json").write_text('{"truncated": ', encoding="utf-8")

    metrics = client.get("/api/metrics/regression")
    assert metrics.status_code == 503
    assert metrics.get_json()["ready"] is False
    assert metrics.get_json()["status"] == "invalid_artifact"

    charts = client.get("/api/charts/regression")
    assert charts.status_code == 503
    assert charts.get_json()["status"] == "invalid_artifact"

    status = client.get("/api/status").get_json()["tasks"]["regression"]
    assert status["metrics_ready"] is False
    assert status["metrics_status"] == "invalid_artifact"
    assert status["readiness_state"] == "not_ready"


def test_empty_models_directory_is_not_ready(synthetic_root):
    client, root = synthetic_root
    (root / "models" / "classification").mkdir(parents=True)
    (root / "models" / "classification" / "README.md").write_text("no models yet", encoding="utf-8")
    status = client.get("/api/status").get_json()["tasks"]["classification"]
    assert status["readiness_state"] == "not_ready"
    assert status["ignored_non_artifact_files"] == ["README.md"]


# ===========================================================================
# 10. GUARD: no training and no network during inference
# ===========================================================================


def test_no_model_training_happens_at_inference_time(real_client, monkeypatch):
    """Every prediction must come from a saved checkpoint, never a fresh fit()."""
    import joblib
    from sklearn.pipeline import Pipeline

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("fit() was called during inference — models must be loaded, not trained")

    # Every committed tabular artifact really is a fitted scikit-learn Pipeline.
    for task, ids in (("regression", REG_MODEL_IDS), ("classification", CLS_MODEL_IDS)):
        for model_id in ids:
            loaded = joblib.load(ROOT / "models" / task / f"{model_id}.joblib")
            assert isinstance(loaded, Pipeline), f"{task}/{model_id} is not a Pipeline"

    monkeypatch.setattr(Pipeline, "fit", _forbidden)

    for model_id in REG_MODEL_IDS:
        response = real_client.post(
            "/api/predict/regression", json={"model_id": model_id, "features": REG_FEATURES}
        )
        assert response.status_code == 200, (model_id, response.get_json())
    for model_id in CLS_MODEL_IDS:
        response = real_client.post(
            "/api/predict/classification", json={"model_id": model_id, "features": CLS_FEATURES}
        )
        assert response.status_code == 200, (model_id, response.get_json())


def test_no_network_access_during_inference(real_client, monkeypatch):
    """Predictions must work with sockets and urllib disabled (offline lab machine)."""

    def _no_network(*_args, **_kwargs):
        raise AssertionError("network access attempted during inference")

    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", _no_network)
    monkeypatch.setattr(urllib.request, "urlretrieve", _no_network)

    assert real_client.post(
        "/api/predict/regression", json={"model_id": "svr", "features": REG_FEATURES}
    ).status_code == 200
    assert real_client.post(
        "/api/predict/classification", json={"model_id": "naive_bayes", "features": CLS_FEATURES}
    ).status_code == 200
    assert real_client.get("/api/metrics/classification").status_code == 200
    assert real_client.get("/api/charts/regression").status_code == 200


def test_inference_source_has_no_training_or_download_calls():
    """Static guard: the predict() functions reachable from HTTP never fit or download."""
    import inspect

    for func in (reg_mod.predict, cls_mod.predict, img_mod.predict):
        source = inspect.getsource(func)
        for forbidden in ("fit(", "urlopen", "urlretrieve", "download"):
            assert forbidden not in source, f"{func.__module__}.predict references {forbidden}"

    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    for forbidden in ("import urllib", "import requests", "urlretrieve", "urlopen"):
        assert forbidden not in app_source


def test_model_artifact_files_are_unchanged_by_prediction():
    """Predictions must be read-only on the committed artifacts."""
    import hashlib

    targets = [
        ROOT / "models" / "regression" / f"{model_id}.joblib" for model_id in REG_MODEL_IDS
    ] + [ROOT / "models" / "classification" / f"{model_id}.joblib" for model_id in CLS_MODEL_IDS]
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in targets}

    for model_id in REG_MODEL_IDS:
        reg_mod.predict(dict(REG_FEATURES), model_id)
    for model_id in CLS_MODEL_IDS:
        cls_mod.predict(dict(CLS_FEATURES), model_id)

    after = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in targets}
    assert before == after


def test_repository_relative_paths_only():
    """No machine-specific absolute paths in application or track sources."""
    sources = [ROOT / "app.py"] + sorted((ROOT / "src").glob("*.py"))
    for path in sources:
        text = path.read_text(encoding="utf-8")
        assert "C:\\\\Users" not in text, path
        assert "C:/Users" not in text, path
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or "http" in stripped:
                continue
            assert "/home/" not in stripped, f"{path}: {stripped}"


# ===========================================================================
# 11. Front-end static assets parse and are self-contained
# ===========================================================================


def test_all_javascript_bundles_parse_with_node():
    """Syntax-check every shipped script with Node (headless substitute for a browser)."""
    import shutil
    import subprocess

    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed in this environment")

    scripts = sorted((ROOT / "static" / "js").rglob("*.js")) + sorted(
        (ROOT / "static" / "vendor").glob("*.js")
    )
    assert len(scripts) >= 10
    for path in scripts:
        result = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
        assert result.returncode == 0, f"{path.name} failed to parse:\n{result.stderr}"


def test_chart_vendor_assets_are_local_and_versioned():
    vendor = ROOT / "static" / "vendor"
    for name in (
        "chart.umd.js",
        "chartjs-plugin-zoom.min.js",
        "chartjs-chart-boxplot.umd.min.js",
        "chartjs-chart-matrix.min.js",
        "hammer.min.js",
    ):
        path = vendor / name
        assert path.is_file() and path.stat().st_size > 1000, name
    licenses = vendor / "licenses"
    assert licenses.is_dir() and len(list(licenses.iterdir())) >= 5


def test_templates_never_reference_external_networks():
    for template in sorted((ROOT / "templates").glob("*.html")):
        text = template.read_text(encoding="utf-8")
        for banned in ("https://cdn", "http://cdn", "unpkg.com", "jsdelivr", "fonts.googleapis"):
            assert banned not in text, f"{template.name} references {banned}"


# ===========================================================================
# 12. Installed-state gate (STATE_A / STATE_B detection)
# ===========================================================================


def test_image_state_gate_detects_missing_and_installed_artifacts(tmp_path):
    """The acceptance gate must fail closed on missing/tampered files and open on matches."""
    import hashlib

    payloads = {
        "models/images/hog_knn.joblib": b"synthetic-knn",
        "models/images/hog_svm.joblib": b"synthetic-svm",
        "models/images/mobilenetv2.keras": b"synthetic-keras",
    }
    checkpoints = {
        "models/images/hog_knn.checkpoint.json": "models/images/hog_knn.joblib",
        "models/images/hog_svm.checkpoint.json": "models/images/hog_svm.joblib",
        "models/images/mobilenetv2.checkpoint.json": "models/images/mobilenetv2.keras",
    }
    pinned = {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()}
    reports = ("metrics.json", "charts.json")

    # Nothing installed.
    problems = _image_artifact_problems(tmp_path, pinned, checkpoints, reports)
    assert any(problem.startswith("missing models/images/hog_knn.joblib") for problem in problems)

    # Partially installed: models only, no checkpoints or reports.
    for name, data in payloads.items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    problems = _image_artifact_problems(tmp_path, pinned, checkpoints, reports)
    assert all(problem.startswith("missing models/images/") for problem in problems) is False
    assert any("checkpoint" in problem for problem in problems)
    assert any(problem.startswith("missing reports/images/metrics.json") for problem in problems)

    # Fully installed with matching digests.
    for name in checkpoints:
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "reports" / "images").mkdir(parents=True)
    for name in reports:
        (tmp_path / "reports" / "images" / name).write_text("{}", encoding="utf-8")
    assert _image_artifact_problems(tmp_path, pinned, checkpoints, reports) == []

    # Tampered model file is detected even when every path exists.
    (tmp_path / "models/images/hog_svm.joblib").write_bytes(b"tampered")
    problems = _image_artifact_problems(tmp_path, pinned, checkpoints, reports)
    assert problems == ["hash mismatch models/images/hog_svm.joblib"]

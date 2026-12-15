"""API contract, validation, missing-model, and synthetic-fixture tests (Track A4).

NOTE: All synthetic models, metrics, charts, and CSV rows created inside this test
module exist solely in temporary pytest directories or monkeypatched stubs for
unit verification. They are NEVER shipped or displayed in production.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app import create_app


VALID_REG_FEATURES = {
    "cylinders": 4,
    "displacement": 120,
    "horsepower": 88,
    "weight": 2400,
    "acceleration": 15.5,
    "model_year": 78,
    "origin": 3,
}

VALID_CLS_FEATURES = {
    "bill_length_mm": 44.0,
    "bill_depth_mm": 17.2,
    "flipper_length_mm": 200,
    "body_mass_g": 4200,
}


def _make_image_bytes(fmt: str = "PNG", size=(64, 64), mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    img = Image.new(mode, size, color=(120, 90, 210) if mode == "RGB" else (120, 90, 210, 255))
    img.save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture()
def isolated_app(tmp_path: Path):
    """App pointing ML_STUDIO_ROOT at an empty temp directory (guaranteed not-ready baseline)."""
    app = create_app({"TESTING": True, "ML_STUDIO_ROOT": tmp_path})
    return app, tmp_path


@pytest.fixture()
def client(isolated_app):
    app, _ = isolated_app
    with app.test_client() as c:
        yield c


# ---------------------------------------------------------------------------
# Missing artifacts / not-ready states (no fabricated predictions or metrics)
# ---------------------------------------------------------------------------


def test_missing_models_return_503_not_ready(client):
    r1 = client.post("/api/predict/regression", json={"model_id": "linear", "features": VALID_REG_FEATURES})
    assert r1.status_code == 503
    assert r1.get_json()["status"] == "not_ready"
    assert "prediction" not in r1.get_json()

    r2 = client.post("/api/predict/classification", json={"model_id": "logistic", "features": VALID_CLS_FEATURES})
    assert r2.status_code == 503
    assert r2.get_json()["status"] == "not_ready"
    assert "prediction" not in r2.get_json()

    img_data = {"model_id": "mobilenetv2", "image": (io.BytesIO(_make_image_bytes("JPEG")), "pet.jpg")}
    r3 = client.post("/api/predict/images", data=img_data, content_type="multipart/form-data")
    assert r3.status_code == 503
    assert r3.get_json()["status"] == "not_ready"
    assert "prediction" not in r3.get_json()
    assert r3.get_json()["image_meta"]["mode_converted"] == "RGB"


@pytest.mark.parametrize("task", ["regression", "classification", "images"])
def test_missing_reports_and_datasets_return_not_ready(client, task):
    m = client.get(f"/api/metrics/{task}")
    assert m.status_code == 200
    mj = m.get_json()
    assert mj["ready"] is False and mj["status"] == "not_ready" and mj["models"] == []

    c = client.get(f"/api/charts/{task}")
    assert c.status_code == 200
    cj = c.get_json()
    assert cj["ready"] is False and cj["status"] == "not_ready" and cj["charts"] == {}

    d = client.get(f"/api/dataset/{task}")
    assert d.status_code == 200
    assert d.get_json()["ready"] is False


def test_unknown_task_returns_404(client):
    assert client.get("/api/metrics/nlp").status_code == 404
    assert client.get("/api/charts/nlp").status_code == 404
    assert client.get("/api/dataset/nlp").status_code == 404


def test_status_metadata_and_samples_endpoints(client):
    st = client.get("/api/status").get_json()
    assert st["status"] == "ok"
    assert set(st["tasks"].keys()) == {"regression", "classification", "images"}
    assert st["tasks"]["regression"]["predictor_ready"] is False

    meta = client.get("/api/metadata").get_json()
    assert len(meta["tasks"]["regression"]["models"]) == 6
    assert len(meta["tasks"]["classification"]["models"]) == 6
    assert len(meta["tasks"]["images"]["models"]) == 3

    samples = client.get("/api/samples/images").get_json()
    assert len(samples["external_demo_samples"]) == 4
    assert all(s["in_test_set"] is False for s in samples["external_demo_samples"])
    assert samples["dataset_gallery_ready"] is False


# ---------------------------------------------------------------------------
# Input & upload validation tests
# ---------------------------------------------------------------------------


def test_regression_validation_rejects_bad_payloads(client):
    assert client.post("/api/predict/regression", data="not json", content_type="text/plain").status_code == 400
    assert client.post("/api/predict/regression", data="{bad", content_type="application/json").status_code == 400
    assert client.post("/api/predict/regression", json={"model_id": "xgboost", "features": VALID_REG_FEATURES}).status_code == 400

    missing_feat = dict(VALID_REG_FEATURES)
    missing_feat.pop("weight")
    assert client.post("/api/predict/regression", json={"model_id": "linear", "features": missing_feat}).status_code == 400

    bool_feat = dict(VALID_REG_FEATURES, cylinders=True)
    assert client.post("/api/predict/regression", json={"model_id": "linear", "features": bool_feat}).status_code == 400

    out_of_range = dict(VALID_REG_FEATURES, origin=4)
    assert client.post("/api/predict/regression", json={"model_id": "linear", "features": out_of_range}).status_code == 400

    float_int = dict(VALID_REG_FEATURES, cylinders=4.5)
    assert client.post("/api/predict/regression", json={"model_id": "linear", "features": float_int}).status_code == 400


def test_classification_validation_rejects_bad_payloads(client):
    assert client.post("/api/predict/classification", json={"model_id": "unknown", "features": VALID_CLS_FEATURES}).status_code == 400
    bad_val = dict(VALID_CLS_FEATURES, bill_length_mm="abc")
    assert client.post("/api/predict/classification", json={"model_id": "knn", "features": bad_val}).status_code == 400
    too_heavy = dict(VALID_CLS_FEATURES, body_mass_g=99000)
    assert client.post("/api/predict/classification", json={"model_id": "knn", "features": too_heavy}).status_code == 400


def test_image_upload_validation(client):
    # Invalid model_id
    r0 = client.post(
        "/api/predict/images",
        data={"model_id": "resnet50", "image": (io.BytesIO(_make_image_bytes("PNG")), "a.png")},
        content_type="multipart/form-data",
    )
    assert r0.status_code == 400

    # Missing file
    r1 = client.post("/api/predict/images", data={"model_id": "hog_knn"}, content_type="multipart/form-data")
    assert r1.status_code == 400

    # Disallowed extension
    r2 = client.post(
        "/api/predict/images",
        data={"model_id": "hog_knn", "image": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert r2.status_code == 400

    # Spoofed extension with invalid bytes
    r3 = client.post(
        "/api/predict/images",
        data={"model_id": "hog_knn", "image": (io.BytesIO(b"not really a jpeg"), "fake.jpg")},
        content_type="multipart/form-data",
    )
    assert r3.status_code == 400

    # Too small image (<16x16)
    r4 = client.post(
        "/api/predict/images",
        data={"model_id": "hog_knn", "image": (io.BytesIO(_make_image_bytes("PNG", size=(8, 8))), "tiny.png")},
        content_type="multipart/form-data",
    )
    assert r4.status_code == 400

    # Exceeds MAX_CONTENT_LENGTH (8 MB)
    r5 = client.post(
        "/api/predict/images",
        data={"model_id": "hog_knn", "image": (io.BytesIO(b"\x00" * (8 * 1024 * 1024 + 1024)), "huge.jpg")},
        content_type="multipart/form-data",
    )
    assert r5.status_code == 413
    assert r5.get_json()["code"] == "payload_too_large"


def test_image_asset_blocks_path_traversal(client):
    assert client.get("/api/image-asset/../../app.py").status_code in (403, 404)
    assert client.get("/api/image-asset/data/images/../../app.py").status_code in (403, 404)
    assert client.get("/api/image-asset/data/images/secret.txt").status_code == 403


# ---------------------------------------------------------------------------
# SYNTHETIC FIXTURE TESTS (tests only — verifies lazy integration contracts)
# ---------------------------------------------------------------------------


def test_synthetic_regression_predictor_contract(client, monkeypatch):
    def fake_predict(features: dict, model_id: str) -> dict:
        assert model_id == "forest"
        assert features["origin"] == 3
        return {"model_id": model_id, "prediction": 28.4567}

    monkeypatch.setattr("app._load_predictor", lambda task: fake_predict)
    resp = client.post("/api/predict/regression", json={"model_id": "forest", "features": VALID_REG_FEATURES})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["status"] == "ok"
    assert body["prediction"] == 28.4567
    assert body["unit"] == "MPG"

    # Bad non-numeric model output -> 502
    monkeypatch.setattr("app._load_predictor", lambda task: (lambda features, model_id: {"model_id": model_id, "prediction": "nan"}))
    assert client.post("/api/predict/regression", json={"model_id": "forest", "features": VALID_REG_FEATURES}).status_code == 502


def test_synthetic_classification_predictor_with_and_without_probs(client, monkeypatch):
    def fake_with_probs(features: dict, model_id: str) -> dict:
        return {
            "model_id": model_id,
            "prediction": "Adelie",
            "probabilities": {"Adelie": 0.82, "Chinstrap": 0.14, "Gentoo": 0.04},
        }

    monkeypatch.setattr("app._load_predictor", lambda task: fake_with_probs)
    r1 = client.post("/api/predict/classification", json={"model_id": "logistic", "features": VALID_CLS_FEATURES})
    assert r1.status_code == 200
    assert r1.get_json()["probabilities"]["Adelie"] == 0.82

    def fake_no_probs(features: dict, model_id: str) -> dict:
        return {"model_id": model_id, "prediction": "Gentoo"}

    monkeypatch.setattr("app._load_predictor", lambda task: fake_no_probs)
    r2 = client.post("/api/predict/classification", json={"model_id": "svm", "features": VALID_CLS_FEATURES})
    assert r2.status_code == 200
    # Must never fabricate missing probabilities
    assert r2.get_json()["probabilities"] is None


def test_synthetic_image_predictor_converts_rgba_to_rgb(client, monkeypatch):
    seen = {}

    def fake_img_predict(image: Image.Image, model_id: str) -> dict:
        seen["mode"] = image.mode
        seen["size"] = image.size
        return {"model_id": model_id, "prediction": "Cat", "probabilities": {"Cat": 0.91, "Dog": 0.09}}

    monkeypatch.setattr("app._load_predictor", lambda task: fake_img_predict)
    rgba_bytes = _make_image_bytes("PNG", size=(80, 60), mode="RGBA")
    resp = client.post(
        "/api/predict/images",
        data={"model_id": "mobilenetv2", "image": (io.BytesIO(rgba_bytes), "rgba_cat.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["prediction"] == "Cat"
    assert seen["mode"] == "RGB"
    assert seen["size"] == (80, 60)
    assert "scope_note" in body


def test_synthetic_metrics_charts_and_malformed_json(isolated_app):
    app, root = isolated_app
    # Create synthetic metrics.json (preserving explicit null)
    rep_dir = root / "reports" / "regression"
    rep_dir.mkdir(parents=True)
    (rep_dir / "metrics.json").write_text(
        json.dumps(
            {
                "task": "regression",
                "test_count": 10,
                "best_model_id": "forest",
                "selection_basis": "5-fold CV (synthetic test fixture)",
                "models": [
                    {"id": "forest", "name": "Random Forest", "metrics": {"mae": 1.5, "mse": 3.0, "rmse": 1.73, "r2": None}},
                ],
            }
        ),
        encoding="utf-8",
    )
    (rep_dir / "charts.json").write_text("{corrupt", encoding="utf-8")

    with app.test_client() as c:
        m = c.get("/api/metrics/regression")
        assert m.status_code == 200
        mj = m.get_json()
        assert mj["ready"] is True
        assert mj["models"][0]["metrics"]["r2"] is None  # never coerced to 0

        ch = c.get("/api/charts/regression")
        assert ch.status_code == 503
        assert ch.get_json()["status"] == "invalid_artifact"


def test_synthetic_csv_explorer_and_image_gallery(isolated_app):
    app, root = isolated_app
    cls_dir = root / "data" / "classification"
    cls_dir.mkdir(parents=True)
    (cls_dir / "penguins.csv").write_text(
        "species,bill_length_mm,bill_depth_mm,flipper_length_mm,body_mass_g\n"
        "Adelie,39.1,18.7,181,3750\n"
        "Adelie,39.5,17.4,186,3800\n"
        "Chinstrap,46.5,17.9,192,3500\n"
        "Gentoo,46.1,13.2,211,4500\n",
        encoding="utf-8",
    )

    img_dir = root / "data" / "images" / "samples"
    img_dir.mkdir(parents=True)
    (img_dir / "sample_cat.jpg").write_bytes(_make_image_bytes("JPEG", (32, 32)))
    (root / "reports" / "images").mkdir(parents=True)
    (root / "reports" / "images" / "charts.json").write_text(
        json.dumps(
            {
                "total_images": 2,
                "class_distribution": {"Cat": 1, "Dog": 1},
                "sample_gallery": [
                    {"id": "1", "title": "Cat 1", "label": "Cat", "path": "data/images/samples/sample_cat.jpg"},
                    {"id": "2", "title": "Dog 1", "label": "Dog", "path": "data/images/samples/sample_dog.jpg"},
                ],
            }
        ),
        encoding="utf-8",
    )

    with app.test_client() as c:
        d = c.get("/api/dataset/classification?include_plot_data=1&bins=6&filter_col=species&filter_val=Adelie")
        assert d.status_code == 200
        dj = d.get_json()
        assert dj["ready"] is True
        assert dj["total_rows"] == 4
        assert dj["filtered_rows"] == 2
        assert len(dj["plot_rows"]) == 2
        assert dj["correlation"] is not None
        assert dj["grouped_boxplot"] is not None

        ig = c.get("/api/dataset/images?label=cat")
        assert ig.status_code == 200
        igj = ig.get_json()
        assert igj["ready"] is True
        assert igj["filtered_count"] == 1
        assert igj["items"][0]["label"] == "Cat"

        # Safe allowlisted asset serving
        asset = c.get("/api/image-asset/data/images/samples/sample_cat.jpg")
        assert asset.status_code == 200
        assert asset.mimetype == "image/jpeg"

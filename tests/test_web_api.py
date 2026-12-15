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


def test_missing_models_return_503_not_ready(client, monkeypatch):
    """A missing track predictor must degrade to an explicit not_ready state.

    A5 integration note: on the integrated branch the A1/A2 predictor modules and
    their fitted artifacts do exist, so this test simulates the pre-integration
    condition by making the lazy predictor import fail. The genuine
    artifacts-absent case for the image track is covered by
    tests/test_integration.py against the real repository state.
    """
    import app as app_module

    def _missing(_task):
        raise ModuleNotFoundError("simulated missing track module")

    monkeypatch.setattr(app_module, "_load_predictor", _missing)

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


# ---------------------------------------------------------------------------
# A4-R2 Regression Tests (Task 1–5) — synthetic fixtures strictly for tests
# ---------------------------------------------------------------------------


def test_readiness_ignores_readme_empty_and_unrelated_files(isolated_app, monkeypatch):
    app, root = isolated_app
    models_dir = root / "models" / "regression"
    models_dir.mkdir(parents=True)
    (models_dir / "README.md").write_text("# Model docs only\n", encoding="utf-8")
    (models_dir / "notes.txt").write_text("todo", encoding="utf-8")
    (models_dir / ".gitkeep").write_text("", encoding="utf-8")
    (models_dir / "metadata.json").write_text('{"note": "not a model"}', encoding="utf-8")
    (models_dir / "linear.joblib").write_bytes(b"")  # zero-byte placeholder must NOT count

    # Ensure /api/status never triggers heavy predictor imports
    def fail_import(_task):
        raise AssertionError("/api/status must not import predictor modules")

    monkeypatch.setattr("app._load_predictor", fail_import)
    monkeypatch.setattr("app._check_module_exists", lambda _mod: True)

    with app.test_client() as c:
        st = c.get("/api/status").get_json()["tasks"]["regression"]
        assert st["readiness_state"] == "not_ready"
        assert st["readiness_label"] == "Not ready"
        assert st["predictor_ready"] is False
        assert st["artifact_ready_count"] == 0
        assert st["model_artifacts_present"] is False
        assert "README.md" in st["ignored_non_artifact_files"]
        assert "linear.joblib" in st["ignored_non_artifact_files"]


def test_readiness_partial_artifacts_present_and_verified_progression(isolated_app, monkeypatch):
    app, root = isolated_app
    img_models = root / "models" / "images"
    img_models.mkdir(parents=True)
    # 1 of 3 artifacts present, and 'hog_knn' must NOT satisfy 'knn' in another track
    (img_models / "hog_knn.joblib").write_bytes(b"synthetic-artifact-bytes")
    monkeypatch.setattr("app._check_module_exists", lambda _mod: True)

    with app.test_client() as c:
        st1 = c.get("/api/status").get_json()["tasks"]["images"]
        assert st1["readiness_state"] == "partially_ready"
        assert st1["artifact_ready_count"] == 1
        assert st1["predictor_ready"] is False
        assert st1["per_model"]["hog_knn"]["state"] == "artifacts_present"
        assert st1["per_model"]["hog_svm"]["state"] == "not_ready"
        assert st1["per_model"]["mobilenetv2"]["state"] == "not_ready"

        # Add remaining 2 artifacts, but simulate missing module first
        (img_models / "hog_svm.joblib").write_bytes(b"synthetic-artifact-bytes")
        (img_models / "mobilenetv2.pt").write_bytes(b"synthetic-weights-bytes")
        monkeypatch.setattr("app._check_module_exists", lambda _mod: False)
        st2 = c.get("/api/status").get_json()["tasks"]["images"]
        assert st2["readiness_state"] == "partially_ready"
        assert st2["all_artifacts_present"] is True
        assert st2["predictor_ready"] is False

        # Now module exists -> artifacts_present (not yet runtime-verified)
        monkeypatch.setattr("app._check_module_exists", lambda _mod: True)
        st3 = c.get("/api/status").get_json()["tasks"]["images"]
        assert st3["readiness_state"] == "artifacts_present"
        assert st3["predictor_ready"] is True
        assert st3["verified_count"] == 0

        # Successful real prediction calls mark individual models -> verified_ready
        monkeypatch.setattr(
            "app._load_predictor",
            lambda _task: (lambda image, model_id: {"model_id": model_id, "prediction": "Cat"}),
        )
        for mid in ("hog_knn", "hog_svm", "mobilenetv2"):
            r = c.post(
                "/api/predict/images",
                data={"model_id": mid, "image": (io.BytesIO(_make_image_bytes("PNG")), "cat.png")},
                content_type="multipart/form-data",
            )
            assert r.status_code == 200

        st4 = c.get("/api/status").get_json()["tasks"]["images"]
        assert st4["readiness_state"] == "verified_ready"
        assert st4["verified_count"] == 3


def test_readiness_manifest_validation_and_token_boundary(isolated_app, monkeypatch):
    app, root = isolated_app
    cls_dir = root / "models" / "classification"
    cls_dir.mkdir(parents=True)
    (cls_dir / "README.md").write_text("docs", encoding="utf-8")
    (cls_dir / "logistic_v1.pkl").write_bytes(b"fake-pkl")
    (cls_dir / "hog_knn.pkl").write_bytes(b"wrong-track-file")
    (cls_dir / "manifest.json").write_text(
        json.dumps(
            {
                "models": {
                    "logistic": "logistic_v1.pkl",
                    "tree": "README.md",  # Must be rejected!
                    "forest": "missing.joblib",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr("app._check_module_exists", lambda _mod: True)

    with app.test_client() as c:
        st = c.get("/api/status").get_json()["tasks"]["classification"]
        assert st["manifest_used"] == "manifest.json"
        assert st["readiness_state"] == "partially_ready"
        assert st["artifact_ready_count"] == 1
        assert st["per_model"]["logistic"]["artifacts_present"] is True
        assert st["per_model"]["tree"]["artifacts_present"] is False
        assert st["per_model"]["forest"]["artifacts_present"] is False
        assert st["per_model"]["knn"]["artifacts_present"] is False


def test_image_breed_distribution_and_mistakes_contract(isolated_app):
    app, root = isolated_app
    rep_dir = root / "reports" / "images"
    rep_dir.mkdir(parents=True)
    img_dir = root / "data" / "images" / "mistakes"
    img_dir.mkdir(parents=True)
    (img_dir / "miss1.jpg").write_bytes(_make_image_bytes("JPEG", (32, 32)))

    (rep_dir / "charts.json").write_text(
        json.dumps(
            {
                "total_images": 100,
                "split_counts": {"trainval": 70, "test": 30},
                "class_distribution": {"Cat": 48, "Dog": 52},
                "breed_distribution": {"Abyssinian": 12, "Beagle": 15, "Persian": 9},
                "confusion_matrices": {
                    "mobilenetv2": {"labels": ["Cat", "Dog"], "matrix": [[14, 1], [2, 13]]},
                    "hog_svm": {"labels": ["Cat", "Dog"], "matrix": [[11, 4], [5, 10]]},
                },
                "learning_curves": {
                    "mobilenetv2": [
                        {"epoch": 1, "accuracy": 0.72, "val_accuracy": 0.78, "loss": 0.58, "val_loss": 0.44},
                        {"epoch": 2, "accuracy": 0.86, "val_accuracy": 0.84, "loss": 0.34, "val_loss": 0.37},
                    ]
                },
                "sample_mistakes": [
                    {
                        "id": "m1",
                        "title": "Fluffy miss",
                        "label": "Cat",
                        "predicted_label": "Dog",
                        "model_id": "hog_svm",
                        "breed": "Persian",
                        "path": "data/images/mistakes/miss1.jpg",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with app.test_client() as c:
        ds = c.get("/api/dataset/images").get_json()
        assert ds["ready"] is True
        assert ds["breed_counts"] == {"Abyssinian": 12, "Beagle": 15, "Persian": 9}
        assert len(ds["mistakes"]) == 1
        assert ds["mistakes"][0]["predicted_label"] == "Dog"
        assert c.get(ds["mistakes"][0]["url"]).status_code == 200

        ch = c.get("/api/charts/images").get_json()
        assert ch["ready"] is True
        assert "mobilenetv2" in ch["charts"]["learning_curves"]
        assert "hog_svm" in ch["charts"]["confusion_matrices"]


def test_metrics_preserves_partition_protocol_and_best_model_id(isolated_app):
    app, root = isolated_app
    rep_dir = root / "reports" / "regression"
    rep_dir.mkdir(parents=True)
    (rep_dir / "metrics.json").write_text(
        json.dumps(
            {
                "task": "regression",
                "test_count": 80,
                "best_model_id": "forest",
                "selection_basis": "5-fold CV RMSE (synthetic test fixture)",
                "partition": "held_out_test",
                "protocol": "5-fold CV",
                "models": [
                    {"id": "forest", "name": "Random Forest", "metrics": {"mae": 1.9, "mse": 6.0, "rmse": 2.45, "r2": 0.86}},
                    {"id": "svr", "name": "SVR", "metrics": {"mae": 1.85, "mse": 5.9, "rmse": 2.42, "r2": 0.87}},
                    {"id": "knn", "name": "KNN", "metrics": {"mae": None, "mse": None, "rmse": None, "r2": None}},
                ],
            }
        ),
        encoding="utf-8",
    )
    with app.test_client() as c:
        mj = c.get("/api/metrics/regression").get_json()
        assert mj["best_model_id"] == "forest"  # Preserved from CV, not re-picked from test SVR
        assert mj["partition"] == "held_out_test"
        assert mj["protocol"] == "5-fold CV"
        knn = next(m for m in mj["models"] if m["id"] == "knn")
        assert knn["metrics"]["rmse"] is None


def test_js_adapters_learning_curves_tuning_and_null_sorting():
    """Execute real comparison.js pure adapters in Node.js against synthetic fixtures."""
    import shutil
    import subprocess

    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")

    script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const ctx = { window: {}, console };
vm.createContext(ctx);
vm.runInContext(fs.readFileSync("static/js/pages/comparison.js", "utf8"), ctx);
const A = ctx.window.MLStudioAdapters;

// 1) Null-safe number parsing & leaderboard sorting (null must NEVER rank as 0!)
assert.strictEqual(A.toFiniteNumber(null), null);
assert.strictEqual(A.toFiniteNumber(""), null);
assert.strictEqual(A.toFiniteNumber(undefined), null);
assert.strictEqual(A.toFiniteNumber(false), null);
assert.strictEqual(A.toFiniteNumber(0), 0);

const norm = v => JSON.parse(JSON.stringify(v));

const ranked = A.sortLeaderboardModels([
  { id: "missing", metrics: { rmse: null } },
  { id: "b", metrics: { rmse: 2.8 } },
  { id: "a", metrics: { rmse: 2.1 } },
], "rmse", false);
assert.deepStrictEqual(norm(ranked.map(r => [r.model.id, r.rank])), [["a", 1], ["b", 2], ["missing", null]]);

// 2) Learning curve Format 1: Model ID -> array of epoch records
const f1 = A.normalizeLearningCurves({
  learning_curves: {
    mobilenetv2: [
      { epoch: 1, accuracy: 0.70, val_accuracy: 0.75, loss: 0.62, val_loss: 0.50 },
      { epoch: 2, accuracy: 0.85, val_accuracy: null, loss: 0.35, val_loss: 0.41 },
    ],
    hog_svm: [
      { epoch: 1, train_accuracy: 0.60, val_accuracy: 0.58 },
    ],
  },
});
assert.deepStrictEqual(norm(f1.modelIds), ["mobilenetv2", "hog_svm"]);
assert.strictEqual(f1.histories.mobilenetv2.accuracySeries.length, 2);
assert.strictEqual(f1.histories.mobilenetv2.lossSeries.length, 2);
assert.strictEqual(f1.histories.mobilenetv2.accuracySeries[1].data[1], null); // never fabricated

// 3) Learning curve Format 2: Model ID -> history dictionary
const f2 = A.normalizeLearningCurves({
  learning_curves: {
    mobilenetv2: {
      epochs: [1, 2, 3],
      train_accuracy: [0.6, 0.7, 0.8],
      val_accuracy: [0.62, 0.71, 0.79],
      train_loss: [0.8, 0.5, 0.3],
      val_loss: [0.75, 0.48, 0.35],
    },
  },
});
assert.deepStrictEqual(norm(f2.modelIds), ["mobilenetv2"]);
assert.strictEqual(f2.histories.mobilenetv2.accuracySeries.length, 2);
assert.strictEqual(f2.histories.mobilenetv2.lossSeries.length, 2);

// 4) Learning curve Format 3: Flat training_history dictionary
const f3 = A.normalizeLearningCurves({
  training_history: { epoch: [1, 2], accuracy: [0.7, 0.8], loss: [0.5, 0.3] },
});
assert.deepStrictEqual(norm(f3.modelIds), ["default"]);
assert.deepStrictEqual(norm(f3.histories.default.labels), [1, 2]);
assert.strictEqual(f3.histories.default.accuracySeries[0].label, "Accuracy");
assert.strictEqual(f3.histories.default.lossSeries[0].label, "Loss");

// 5) Learning curve Format 4: Generic labels & series
const f4 = A.normalizeLearningCurves({
  learning_curves: {
    labels: [20, 40, 60],
    x_label: "Train Size",
    series: [
      { label: "Train R2", data: [0.95, 0.90, 0.88] },
      { label: "Validation Loss", data: [0.4, 0.32, 0.29] },
    ],
  },
});
assert.strictEqual(f4.histories.default.xLabel, "Train Size");
assert.strictEqual(f4.histories.default.accuracySeries.length, 1);
assert.strictEqual(f4.histories.default.lossSeries.length, 1);

// 6) Tuning comparability guard — reject CV vs Test, reject protocol mismatch, accept matching CV
const badPart = A.extractComparableTuning(
  { tuning_comparison: [{ id: "forest", before: { rmse: 2.9 }, after: { rmse: 2.4 }, before_partition: "cv", after_partition: "test", protocol: "5-fold CV" }] },
  [], "rmse", { partition: "test" }, new Set(["forest"])
);
assert.strictEqual(badPart.status, "incompatible");

const badProto = A.extractComparableTuning(
  { tuning_comparison: [{ id: "forest", before: { rmse: 2.9 }, after: { rmse: 2.4 }, partition: "cv", before_protocol: "3-fold CV", after_protocol: "5-fold CV" }] },
  [], "rmse", { partition: "test" }, new Set(["forest"])
);
assert.strictEqual(badProto.status, "incompatible");

const badInline = A.extractComparableTuning(
  {},
  [{ id: "forest", name: "Forest", baseline_metrics: { rmse: 2.8 }, metrics: { rmse: 2.4 } }],
  "rmse", { partition: "test" }, new Set(["forest"])
);
assert.strictEqual(badInline.status, "incompatible");

const goodCv = A.extractComparableTuning(
  {},
  [{ id: "forest", name: "Forest", baseline_cv_metrics: { rmse: 2.9 }, tuned_cv_metrics: { rmse: 2.5 }, cv_protocol: "5-fold CV" }],
  "rmse", { partition: "test", protocol: "5-fold CV" }, new Set(["forest"])
);
assert.strictEqual(goodCv.status, "comparable");
assert.strictEqual(goodCv.rows[0].before, 2.9);
assert.strictEqual(goodCv.rows[0].after, 2.5);

console.log("JS_ADAPTERS_OK");
"""
    res = subprocess.run([node_bin, "-e", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node test failed:\n{res.stdout}\n{res.stderr}"
    assert "JS_ADAPTERS_OK" in res.stdout


def test_probability_rounding_justifies_the_image_parity_tolerance():
    """The API rounds probabilities to six decimals.

    ``tests/test_integration.py::test_real_image_http_matches_direct_inference`` therefore
    compares HTTP payloads against direct inference with ``abs=1e-6, rel=0``; this pins the
    production behaviour that tolerance is derived from.
    """
    from app import _validate_probabilities

    direct = {"Cat": 0.123456789, "Dog": 0.876543211}
    served = _validate_probabilities(direct)

    assert served == {"Cat": 0.123457, "Dog": 0.876543}
    assert served == pytest.approx(direct, abs=1e-6, rel=0)
    assert served != pytest.approx(direct, abs=1e-9, rel=0)


def test_app_defaults_localhost_and_debug_off():
    src = Path("app.py").read_text(encoding="utf-8")
    assert 'os.environ.get("FLASK_HOST", "127.0.0.1")' in src
    assert 'os.environ.get("FLASK_DEBUG", "0")' in src

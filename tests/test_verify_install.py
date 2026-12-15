"""Tests for scripts/verify_install.py image-track verification and --strict mode.

The image-track checks are exercised against synthetic temporary repositories whose
digests are supplied through monkeypatched constants, so the gate is proven in both
directions without the owner-local weights (which are not available in Arena).

The real pinned constants are additionally asserted to be unchanged, and the real
committed (unexecuted) notebook must be rejected as "not executed".
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import install_image_artifacts as handoff  # noqa: E402
import verify_install as verify  # noqa: E402
from notebook_reference import immutable_notebook_bytes  # noqa: E402

MODEL_BYTES = {
    "hog_knn.joblib": b"synthetic-knn-weights",
    "hog_svm.joblib": b"synthetic-svm-weights",
    "mobilenetv2.keras": b"synthetic-keras-weights",
}

CODE_CELL = "print('synthetic cell {index}')\n"


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _notebook(executed: bool) -> dict:
    cells = [{"cell_type": "markdown", "metadata": {}, "source": ["# Synthetic\n"]}]
    for index in range(1, 16):
        cells.append(
            {
                "cell_type": "code",
                "execution_count": index if executed else None,
                "metadata": {},
                "outputs": ([{"name": "stdout", "output_type": "stream", "text": ["ok\n"]}] if executed else []),
                "source": [CODE_CELL.format(index=index)],
            }
        )
    return {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def _write_synthetic_handoff(root: Path, executed_notebook: bool = True) -> dict:
    """Create a synthetic installed image handoff and return its pinned digest map."""
    models_dir = root / "models" / "images"
    reports_dir = root / "reports" / "images"
    models_dir.mkdir(parents=True)
    reports_dir.mkdir(parents=True)

    for name, data in MODEL_BYTES.items():
        (models_dir / name).write_bytes(data)
    for name, data in MODEL_BYTES.items():
        metadata = {
            "fingerprint": f"synthetic-{name}",
            "sha256": _digest(data),
            "tuning": [{"parameters": {"n_neighbors": 3}}],
            "best_parameters": {"n_neighbors": 3},
        }
        if name.endswith(".keras"):
            metadata["learning_curves"] = [{"epoch": 1, "train_accuracy": 0.5, "val_accuracy": 0.5}]
        (models_dir / name.replace(".joblib", ".checkpoint.json").replace(".keras", ".checkpoint.json")).write_text(
            json.dumps(metadata), encoding="utf-8"
        )

    metrics = {
        "task": "images",
        "test_count": 12,
        "best_model_id": "mobilenetv2",
        "selection_basis": "synthetic fixture",
        "models": [
            {"id": mid, "name": mid, "metrics": {"accuracy": 0.5}}
            for mid in ("hog_knn", "hog_svm", "mobilenetv2")
        ],
    }
    charts = {
        "confusion_matrices": {},
        "class_distribution": {"Cat": 1, "Dog": 1},
        "breed_distribution": {},
        "image_dimension_statistics": {},
        "learning_curves": {
            "mobilenetv2": [
                {"epoch": 1, "train_accuracy": 0.5, "val_accuracy": 0.5, "train_loss": 1.0, "val_loss": 1.0}
            ]
        },
        "tuning_comparison": {},
        "gallery": [],
        "prediction_examples": {},
    }
    (reports_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (reports_dir / "charts.json").write_text(json.dumps(charts), encoding="utf-8")
    (reports_dir / "dataset.json").write_text("{}", encoding="utf-8")
    (reports_dir / "evaluation.json").write_text("{}", encoding="utf-8")
    (reports_dir / "gallery.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"synthetic")

    notebook_path = root / "notebooks" / "03_Image_Classification.ipynb"
    notebook_path.parent.mkdir(parents=True)
    notebook_path.write_text(json.dumps(_notebook(executed_notebook), indent=1), encoding="utf-8")

    pinned = {name: _digest(data) for name, data in MODEL_BYTES.items()}
    (reports_dir / "artifact_sha256.json").write_text(json.dumps(pinned), encoding="utf-8")
    return pinned


@pytest.fixture()
def synthetic_install(tmp_path, monkeypatch):
    """Point verify_install at a synthetic repo with matching synthetic pinned digests."""
    pinned = _write_synthetic_handoff(tmp_path)
    notebook = _notebook(executed=True)
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    monkeypatch.setattr(verify, "IMAGE_MODEL_HASHES", pinned)
    monkeypatch.setattr(handoff, "ACCEPTED_NOTEBOOK_CODE_CELLS", 15)
    monkeypatch.setattr(
        handoff, "ACCEPTED_SOURCE_NOTEBOOK_SIGNATURE", handoff.notebook_signature(notebook)
    )
    monkeypatch.setattr(
        handoff,
        "EXPECTED",
        replace(
            handoff.EXPECTED,
            notebook=replace(
                handoff.EXPECTED.notebook,
                source_signature=handoff.notebook_signature(notebook),
                code_cells=15,
            ),
        ),
    )
    verify.FAILURES.clear()
    verify.PENDING.clear()
    return tmp_path


def test_preparation_mode_pending_when_artifacts_are_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    verify.FAILURES.clear()
    verify.PENDING.clear()

    assert verify.check_image_track(strict=False) is False
    assert verify.FAILURES == []
    assert any("not installed yet" in item for item in verify.PENDING)


def test_strict_mode_fails_when_artifacts_are_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    verify.FAILURES.clear()
    verify.PENDING.clear()

    assert verify.check_image_track(strict=True) is False
    assert any("STRICT MODE" in item for item in verify.FAILURES)


def test_complete_synthetic_handoff_passes(synthetic_install):
    assert verify.check_image_track(strict=True) is True
    assert verify.FAILURES == []
    assert verify.PENDING == []


def test_tampered_model_fails_even_when_every_path_exists(synthetic_install):
    (synthetic_install / "models" / "images" / "hog_svm.joblib").write_bytes(b"tampered")
    assert verify.check_image_track(strict=True) is False
    assert any("hash mismatch" in item for item in verify.FAILURES)


def test_unexecuted_notebook_is_not_accepted(synthetic_install, monkeypatch):
    notebook_path = synthetic_install / "notebooks" / "03_Image_Classification.ipynb"
    notebook_path.write_text(json.dumps(_notebook(executed=False), indent=1), encoding="utf-8")
    verify.FAILURES.clear()
    verify.PENDING.clear()

    assert verify.check_image_track(strict=True) is False
    assert any("execution_count" in item or "not verified" in item for item in verify.PENDING)


def test_missing_learning_curves_in_charts_fails(synthetic_install):
    charts_path = synthetic_install / "reports" / "images" / "charts.json"
    charts = json.loads(charts_path.read_text(encoding="utf-8"))
    del charts["learning_curves"]
    charts_path.write_text(json.dumps(charts), encoding="utf-8")
    verify.FAILURES.clear()

    assert verify.check_image_track(strict=True) is False
    assert any("learning_curves" in item for item in verify.FAILURES)


def test_pinned_constants_are_not_synthetic(tmp_path):
    assert verify.IMAGE_MODEL_HASHES == {
        "hog_knn.joblib": "53850ba4c82970125f9a7f6655c28cec938a783ebb1759b0ba56e2b5fbc25e87",
        "hog_svm.joblib": "664677f9fafcf5b0edd4229d7bd6c190ed8d32aef95a4239e706c5d99811b18a",
        "mobilenetv2.keras": "e0e7611a6010a54867e12018386ccf4076dc0ec4a4eea6d953415674837e7016",
    }
    assert verify.IMAGE_CHECKPOINTS == {
        "hog_knn.checkpoint.json": "hog_knn.joblib",
        "hog_svm.checkpoint.json": "hog_svm.joblib",
        "mobilenetv2.checkpoint.json": "mobilenetv2.keras",
    }
    # The immutable A3 source notebook is the unexecuted version: it must not pass the
    # executed-notebook gate, which is why real image acceptance stays pending in Arena.
    # It is read from Git because the working tree may hold the installed executed copy.
    source_path = tmp_path / "03_Image_Classification.ipynb"
    source_path.write_bytes(immutable_notebook_bytes())
    notebook = handoff.load_notebook(source_path)
    code_cells = handoff.notebook_code_cells(notebook)
    assert len(code_cells) == handoff.ACCEPTED_NOTEBOOK_CODE_CELLS == 15
    assert all(cell.get("execution_count") is None for cell in code_cells)
    with pytest.raises(handoff.InstallError, match="was not executed"):
        handoff.validate_executed_notebook(notebook, handoff.EXPECTED.notebook)

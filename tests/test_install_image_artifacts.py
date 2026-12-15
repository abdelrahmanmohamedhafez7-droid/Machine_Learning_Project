"""Security, integrity and installation tests for scripts/install_image_artifacts.py.

Every archive used here is an explicitly synthetic fixture built in a pytest
temporary directory. No owner artifact, model binary or real handoff ZIP is used,
and nothing is installed into the repository.

The synthetic fixtures reproduce the **exact fourteen-member production layout**
of the owner handoff:

    models/images/{hog_knn,hog_svm}.joblib + .checkpoint.json
    models/images/mobilenetv2.keras + .checkpoint.json
    reports/images/{artifact_sha256,charts,dataset,evaluation,metrics}.json
    reports/images/gallery.png
    notebooks/03_Image_Classification.ipynb
    SOURCE_COMMIT.txt

Synthetic digests are supplied through the HandoffExpectation testing interface;
the production constants (archive size, archive SHA-256, source commit, model
digests, notebook identity) are never replaced by synthetic values.
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import install_image_artifacts as installer  # noqa: E402
from notebook_reference import immutable_notebook_bytes  # noqa: E402

SOURCE_COMMIT = "0000000000000000000000000000000000000000"

SYNTHETIC_MODELS = {
    "models/images/hog_knn.joblib": b"synthetic-hog-knn-not-a-real-model",
    "models/images/hog_svm.joblib": b"synthetic-hog-svm-not-a-real-model",
    "models/images/mobilenetv2.keras": b"synthetic-keras-not-a-real-model",
}

CHECKPOINT_FOR_MODEL = {
    "models/images/hog_knn.joblib": "models/images/hog_knn.checkpoint.json",
    "models/images/hog_svm.joblib": "models/images/hog_svm.checkpoint.json",
    "models/images/mobilenetv2.keras": "models/images/mobilenetv2.checkpoint.json",
}

NOTEBOOK_DESTINATION = "notebooks/03_Image_Classification.ipynb"
CODE_CELL_SOURCE = (
    "print('synthetic cell {index}')\nvalue = {index} * 2\nprint(value)\n"
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Synthetic notebook fixtures
# ---------------------------------------------------------------------------


def _synthetic_notebook(executed: bool = False, cells: int = 15) -> dict:
    """Build a minimal nbformat-4 notebook with N code cells and two markdown cells."""
    notebook_cells: list[dict] = [
        {"cell_type": "markdown", "metadata": {}, "source": ["# Synthetic image notebook\n"]},
    ]
    for index in range(1, cells + 1):
        cell = {
            "cell_type": "code",
            "execution_count": index if executed else None,
            "metadata": {},
            "outputs": (
                [
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": [f"synthetic cell {index}\n{index * 2}\n"],
                    }
                ]
                if executed
                else []
            ),
            "source": [CODE_CELL_SOURCE.format(index=index)],
        }
        notebook_cells.append(cell)
    notebook_cells.append(
        {"cell_type": "markdown", "metadata": {}, "source": ["Finished.\n"]}
    )
    return {
        "cells": notebook_cells,
        "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def _notebook_bytes(executed: bool = False, cells: int = 15) -> bytes:
    return json.dumps(_synthetic_notebook(executed, cells), indent=1).encode("utf-8")


# ---------------------------------------------------------------------------
# Synthetic fourteen-member archive contents
# ---------------------------------------------------------------------------


def _checkpoint_bytes(model: str) -> bytes:
    payload = SYNTHETIC_MODELS[model]
    metadata = {
        "fingerprint": f"synthetic-run-key-{Path(model).stem}",
        "sha256": _sha256(payload),
        "synthetic_fixture": True,
    }
    if model.endswith(".keras"):
        metadata["learning_curves"] = [
            {"epoch": 1, "train_accuracy": 0.5, "val_accuracy": 0.5}
        ]
    else:
        metadata["tuning"] = [{"parameters": {"n_neighbors": 3}, "mean_cv_f1_macro": 0.5}]
        metadata["best_parameters"] = {"n_neighbors": 3}
    return json.dumps(metadata, indent=2).encode("utf-8")


SYNTHETIC_METRICS = {
    "task": "images",
    "test_count": 12,
    "best_model_id": "mobilenetv2",
    "selection_basis": "synthetic fixture",
    "models": [
        {"id": "hog_knn", "name": "HOG + KNN", "metrics": {"accuracy": 0.5}},
        {"id": "hog_svm", "name": "HOG + SVM", "metrics": {"accuracy": 0.6}},
        {"id": "mobilenetv2", "name": "MobileNetV2", "metrics": {"accuracy": 0.7}},
    ],
}

SYNTHETIC_CHARTS = {
    "confusion_matrices": {},
    "class_distribution": {"Cat": 6, "Dog": 6},
    "breed_distribution": {},
    "image_dimension_statistics": {"mean_width": 400},
    "learning_curves": {"mobilenetv2": [{"epoch": 1, "train_accuracy": 0.5, "val_accuracy": 0.5}]},
    "tuning_comparison": {},
    "gallery": [],
    "prediction_examples": {},
}

PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"synthetic-not-a-real-image-but-a-png-signature"


def _report_members() -> dict[str, bytes]:
    return {
        "reports/images/artifact_sha256.json": json.dumps(
            {Path(name).name: _sha256(data) for name, data in SYNTHETIC_MODELS.items()}, indent=2
        ).encode(),
        "reports/images/charts.json": json.dumps(SYNTHETIC_CHARTS).encode(),
        "reports/images/dataset.json": json.dumps({"counts": {"train": 6, "test": 6}}).encode(),
        "reports/images/evaluation.json": json.dumps({"classification_reports": {}}).encode(),
        "reports/images/gallery.png": PNG_BYTES,
        "reports/images/metrics.json": json.dumps(SYNTHETIC_METRICS).encode(),
    }


def _base_members(executed: bool = True, notebook_cells: int = 15) -> dict[str, bytes]:
    """The exact fourteen members of the production handoff layout."""
    members: dict[str, bytes] = dict(SYNTHETIC_MODELS)
    for model in SYNTHETIC_MODELS:
        members[CHECKPOINT_FOR_MODEL[model]] = _checkpoint_bytes(model)
    members.update(_report_members())
    members[NOTEBOOK_DESTINATION] = _notebook_bytes(executed=executed, cells=notebook_cells)
    members["SOURCE_COMMIT.txt"] = f"A3 source commit: {SOURCE_COMMIT}\n".encode()
    return members


def _write_zip(path: Path, members: dict[str, bytes] | list[tuple[str, bytes]]) -> Path:
    items = list(members.items()) if isinstance(members, dict) else list(members)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in items:
            zf.writestr(name, data)
    return path


_DEFAULT = object()


def _expectation(archive: Path, member_count=_DEFAULT, notebook_cells: int = 15):
    """Build the expected identity for a synthetic archive (member_count=None disables the check)."""
    notebook = _synthetic_notebook(executed=False, cells=notebook_cells)
    return installer.HandoffExpectation(
        name=archive.name,
        size=archive.stat().st_size,
        sha256=_sha256(archive.read_bytes()),
        source_commit=SOURCE_COMMIT,
        model_hashes={name: _sha256(data) for name, data in SYNTHETIC_MODELS.items()},
        member_count=len(_base_members()) if member_count is _DEFAULT else member_count,
        checkpoints=dict(installer.MODEL_CHECKPOINTS),
        report_manifest="reports/images/artifact_sha256.json",
        notebook=installer.NotebookExpectation(
            destination=NOTEBOOK_DESTINATION,
            source_sha256=_sha256(_notebook_bytes(executed=False, cells=notebook_cells)),
            source_signature=installer.notebook_signature(notebook),
            code_cells=notebook_cells,
        ),
        required_members=installer.REQUIRED_MEMBERS,
    )


def _seed_source_notebook(repo: Path, notebook_cells: int = 15) -> Path:
    """Create the clean-checkout unexecuted source notebook inside the temp repository."""
    target = repo / NOTEBOOK_DESTINATION
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(_notebook_bytes(executed=False, cells=notebook_cells))
    return target


@pytest.fixture()
def handoff(tmp_path: Path):
    """A valid synthetic handoff archive, its expectation, and a clean temp checkout."""
    archive = _write_zip(tmp_path / "handoff.zip", _base_members())
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_source_notebook(repo)
    return archive, expectation, repo


@pytest.fixture()
def handoff_no_notebook(tmp_path: Path):
    """A valid synthetic handoff whose checkout has no notebook yet."""
    archive = _write_zip(tmp_path / "handoff.zip", _base_members())
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    return archive, expectation, repo


# ---------------------------------------------------------------------------
# D01 — the exact fourteen-member production layout
# ---------------------------------------------------------------------------


def test_d01_production_layout_is_exactly_fourteen_members():
    members = _base_members()
    assert len(members) == 14
    assert installer.EXPECTED.member_count == 14
    assert set(installer.REQUIRED_MEMBERS) == set(members) - {"SOURCE_COMMIT.txt"}
    assert set(installer.EXPECTED.checkpoints) == {
        "models/images/hog_knn.checkpoint.json",
        "models/images/hog_svm.checkpoint.json",
        "models/images/mobilenetv2.checkpoint.json",
    }


def test_d01_checkpoint_members_are_required_by_the_policy():
    for checkpoint in installer.EXPECTED.checkpoints:
        assert checkpoint in installer.REQUIRED_MEMBERS
        assert installer._destination_for(checkpoint) == checkpoint


def test_d01_old_policy_rejection_is_reproduced_and_now_accepted(tmp_path):
    """Reproduce the reported failure, then show the corrected installer accepts it."""

    def legacy_destination_for(member: str):
        """The A5 destination rule: model *binaries* only, no checkpoint metadata."""
        legacy_models = {
            "models/images/hog_knn.joblib",
            "models/images/hog_svm.joblib",
            "models/images/mobilenetv2.keras",
        }
        if member in legacy_models:
            return member
        if member.startswith("reports/images/") and member.endswith((".json", ".png")):
            return member
        if member == NOTEBOOK_DESTINATION:
            return member
        if member == "SOURCE_COMMIT.txt":
            return None
        raise installer.InstallError(f"Unexpected archive member {member!r}.")

    checkpoint = "models/images/hog_knn.checkpoint.json"
    with pytest.raises(installer.InstallError, match="Unexpected"):
        legacy_destination_for(checkpoint)  # the independently reported defect

    assert installer._destination_for(checkpoint) == checkpoint

    archive = _write_zip(tmp_path / "handoff.zip", _base_members())
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_source_notebook(repo)
    with zipfile.ZipFile(archive) as zf:
        plan, _, _ = installer.check_members(zf.infolist(), expectation)
    assert checkpoint in {destination for _, destination in plan}
    installer.install(archive, repo_root=repo, expectation=expectation)
    assert (repo / checkpoint).is_file()


def test_d01_checkpoint_digest_must_match_its_model(tmp_path):
    members = _base_members()
    metadata = json.loads(members["models/images/hog_svm.checkpoint.json"])
    metadata["sha256"] = "0" * 64
    members["models/images/hog_svm.checkpoint.json"] = json.dumps(metadata).encode()
    archive = _write_zip(tmp_path / "bad-checkpoint.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="describes a different model file"):
        installer.install(archive, repo_root=repo, expectation=expectation)
    assert not (repo / "models").exists()


@pytest.mark.parametrize("missing_key", ["fingerprint", "sha256"])
def test_d01_checkpoint_required_keys(tmp_path, missing_key):
    members = _base_members()
    metadata = json.loads(members["models/images/hog_knn.checkpoint.json"])
    del metadata[missing_key]
    members["models/images/hog_knn.checkpoint.json"] = json.dumps(metadata).encode()
    archive = _write_zip(tmp_path / "bad-checkpoint.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="sha256|fingerprint"):
        installer.install(archive, repo_root=repo, expectation=expectation)


def test_d01_classical_checkpoint_needs_tuning_metadata(tmp_path):
    members = _base_members()
    metadata = json.loads(members["models/images/hog_svm.checkpoint.json"])
    metadata["tuning"] = []
    members["models/images/hog_svm.checkpoint.json"] = json.dumps(metadata).encode()
    archive = _write_zip(tmp_path / "bad-checkpoint.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="tuning results"):
        installer.install(archive, repo_root=repo, expectation=expectation)


def test_d01_keras_checkpoint_needs_learning_curves(tmp_path):
    members = _base_members()
    metadata = json.loads(members["models/images/mobilenetv2.checkpoint.json"])
    del metadata["learning_curves"]
    members["models/images/mobilenetv2.checkpoint.json"] = json.dumps(metadata).encode()
    archive = _write_zip(tmp_path / "bad-checkpoint.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="learning_curves"):
        installer.install(archive, repo_root=repo, expectation=expectation)


def test_d01_missing_checkpoint_member_is_rejected(tmp_path):
    members = _base_members()
    del members["models/images/mobilenetv2.checkpoint.json"]
    archive = _write_zip(tmp_path / "missing.zip", members)
    expectation = _expectation(archive, member_count=len(members))
    with pytest.raises(installer.InstallError, match="missing required members"):
        with zipfile.ZipFile(archive) as zf:
            installer.check_members(zf.infolist(), expectation)


def test_d01_unknown_model_member_is_still_rejected(tmp_path):
    members = _base_members()
    members["models/images/extra.checkpoint.json"] = b"{}"
    archive = _write_zip(tmp_path / "extra.zip", members)
    expectation = _expectation(archive, member_count=None)
    with pytest.raises(installer.InstallError, match="Unexpected model member"):
        with zipfile.ZipFile(archive) as zf:
            installer.check_members(zf.infolist(), expectation)


def test_d01_artifact_manifest_must_list_the_three_models(tmp_path):
    members = _base_members()
    manifest = json.loads(members["reports/images/artifact_sha256.json"])
    del manifest["hog_svm.joblib"]
    members["reports/images/artifact_sha256.json"] = json.dumps(manifest).encode()
    archive = _write_zip(tmp_path / "bad-manifest.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="exactly the three model files"):
        installer.install(archive, repo_root=repo, expectation=expectation)


def test_d01_artifact_manifest_digest_must_match_pinned(tmp_path):
    members = _base_members()
    manifest = json.loads(members["reports/images/artifact_sha256.json"])
    manifest["hog_knn.joblib"] = "a" * 64
    members["reports/images/artifact_sha256.json"] = json.dumps(manifest).encode()
    archive = _write_zip(tmp_path / "bad-manifest.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="pinned digest"):
        installer.install(archive, repo_root=repo, expectation=expectation)


# ---------------------------------------------------------------------------
# Happy path + repeat safety
# ---------------------------------------------------------------------------


def test_install_installs_every_required_file(handoff):
    archive, expectation, repo = handoff
    result = installer.install(archive, repo_root=repo, expectation=expectation)

    for name in installer.REQUIRED_MEMBERS:
        assert (repo / name).is_file(), f"{name} was not installed"
    assert (repo / "SOURCE_COMMIT.txt").exists() is False  # metadata is never copied
    assert result["receipt"]["reports"]["test_count"] == 12
    assert result["receipt"]["reports"]["best_model_id"] == "mobilenetv2"
    assert sorted(result["receipt"]["installed"]) == sorted(installer.REQUIRED_MEMBERS)
    for name, data in SYNTHETIC_MODELS.items():
        assert (repo / name).read_bytes() == data
    for checkpoint in CHECKPOINT_FOR_MODEL.values():
        assert (repo / checkpoint).is_file()
    evidence = result["receipt"]["evidence"]
    assert set(evidence["checkpoints"]) == set(installer.MODEL_CHECKPOINTS)
    assert set(evidence["report_manifest"]) == set(SYNTHETIC_MODELS)
    assert evidence["notebook"]["code_cells"] == 15


def test_repeat_run_is_idempotent(handoff):
    archive, expectation, repo = handoff
    installer.install(archive, repo_root=repo, expectation=expectation)
    before = {name: _sha256((repo / name).read_bytes()) for name in installer.REQUIRED_MEMBERS}

    second = installer.install(archive, repo_root=repo, expectation=expectation)
    assert second["receipt"]["copied"] == []
    assert second["receipt"]["notebook_replacements"] == []
    assert sorted(second["receipt"]["identical"]) == sorted(installer.REQUIRED_MEMBERS)
    after = {name: _sha256((repo / name).read_bytes()) for name in installer.REQUIRED_MEMBERS}
    assert before == after


def test_dry_run_writes_nothing(handoff):
    archive, expectation, repo = handoff
    result = installer.install(archive, repo_root=repo, expectation=expectation, dry_run=True)
    assert result["dry_run"] is True
    assert sorted(result["to_install"]) == sorted(installer.REQUIRED_MEMBERS)
    assert result["notebook_replacements"] == [NOTEBOOK_DESTINATION]
    assert not (repo / "models").exists()
    # The seeded source notebook is untouched by a dry run.
    assert (repo / NOTEBOOK_DESTINATION).read_bytes() == _notebook_bytes(executed=False)


def test_reports_and_metadata_are_validated_before_any_copy(tmp_path):
    members = _base_members()
    members["reports/images/charts.json"] = b"{not json"
    archive = _write_zip(tmp_path / "bad-report.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="not valid JSON"):
        installer.install(archive, repo_root=repo, expectation=expectation)
    assert not (repo / "models").exists()
    assert not (repo / "reports").exists()


def test_invalid_gallery_png_is_rejected(tmp_path):
    members = _base_members()
    members["reports/images/gallery.png"] = b"not-a-png"
    archive = _write_zip(tmp_path / "bad-png.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="not a valid PNG"):
        installer.install(archive, repo_root=repo, expectation=expectation)


# ---------------------------------------------------------------------------
# Tampered / mismatched archives
# ---------------------------------------------------------------------------


def test_size_and_hash_mismatch_is_refused(handoff):
    archive, _, repo = handoff
    with pytest.raises(installer.InstallError, match="size mismatch"):
        installer.install(archive, repo_root=repo, expectation=installer.EXPECTED)

    real_expectation = _expectation(archive)
    tampered = archive.with_name("tampered.zip")
    tampered.write_bytes(archive.read_bytes() + b"\x00")
    with pytest.raises(installer.InstallError, match="size mismatch"):
        installer.install(tampered, repo_root=repo, expectation=real_expectation)


def test_tampered_model_content_is_refused_by_hash(tmp_path):
    members = _base_members()
    members["models/images/hog_svm.joblib"] = b"replaced-model-payload"
    archive = _write_zip(tmp_path / "tampered.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="Model hash mismatch"):
        installer.install(archive, repo_root=repo, expectation=expectation)
    assert not (repo / "models").exists()


def test_archive_sha_mismatch_is_refused(handoff):
    archive, expectation, repo = handoff
    tampered = archive.with_name("tampered-2.zip")
    data = archive.read_bytes()
    tampered.write_bytes(data[: len(data) // 2] + bytes([data[len(data) // 2] ^ 0xFF]) + data[len(data) // 2 + 1:])
    with pytest.raises(installer.InstallError, match="SHA-256 mismatch|Bad CRC|CRC mismatch|size mismatch"):
        installer.install(tampered, repo_root=repo, expectation=expectation)


def test_corrupt_zip_is_refused(tmp_path):
    bad = tmp_path / "not-a-zip.zip"
    bad.write_bytes(b"PK\x03\x04 broken")
    expectation = installer.HandoffExpectation(
        name=bad.name,
        size=bad.stat().st_size,
        sha256=_sha256(bad.read_bytes()),
        source_commit=SOURCE_COMMIT,
        model_hashes={},
    )
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(zipfile.BadZipFile):
        installer.install(bad, repo_root=repo, expectation=expectation)


# ---------------------------------------------------------------------------
# Unsafe member paths / unexpected members
# ---------------------------------------------------------------------------


def _members_with(extra: dict[str, bytes]) -> dict[str, bytes]:
    members = _base_members()
    members.update(extra)
    return members


@pytest.mark.parametrize(
    "bad_name",
    [
        "../escape.txt",
        "models/../../escape.txt",
        "/etc/passwd",
        "C:/windows/system32/evil.dll",
        "models\\images\\hog_knn.joblib",
        "reports/images/../../app.py",
    ],
)
def test_unsafe_member_names_are_rejected(tmp_path, bad_name):
    archive = _write_zip(tmp_path / "unsafe.zip", _members_with({bad_name: b"x"}))
    expectation = _expectation(archive, member_count=None)
    with pytest.raises(installer.InstallError, match="Unsafe|escapes|Unexpected|Duplicate"):
        with zipfile.ZipFile(archive) as zf:
            installer.check_members(zf.infolist(), expectation)


def test_duplicate_members_are_rejected(tmp_path):
    items = list(_base_members().items())
    items.append(("reports/images/metrics.json", b'{"duplicate": true}'))
    archive = _write_zip(tmp_path / "dupes.zip", items)
    expectation = _expectation(archive, member_count=len(items))
    with pytest.raises(installer.InstallError, match="Duplicate archive member"):
        with zipfile.ZipFile(archive) as zf:
            installer.check_members(zf.infolist(), expectation)


def test_case_insensitive_duplicate_is_rejected(tmp_path):
    items = list(_base_members().items())
    # Same destination as the required metrics report once case-folded, as on Windows.
    items.append(("reports/images/METRICS.json", b"{}"))
    archive = _write_zip(tmp_path / "case-dupes.zip", items)
    expectation = _expectation(archive, member_count=len(items))
    with pytest.raises(installer.InstallError, match="Duplicate archive member"):
        with zipfile.ZipFile(archive) as zf:
            installer.check_members(zf.infolist(), expectation)


def test_symlink_member_is_rejected(tmp_path):
    archive = tmp_path / "symlink.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name, data in _base_members().items():
            zf.writestr(name, data)
        info = zipfile.ZipInfo("reports/images/link.png")
        info.external_attr = (0o120777 << 16)
        zf.writestr(info, b"")
    expectation = _expectation(archive, member_count=len(_base_members()) + 1)
    with pytest.raises(installer.InstallError, match="symlink"):
        with zipfile.ZipFile(archive) as zf:
            installer.check_members(zf.infolist(), expectation)


@pytest.mark.parametrize(
    "unexpected",
    [
        "src/evil_module.py",
        "models/images/extra_model.joblib",
        "models/hog_knn.joblib",
        "app.py",
        "templates/index.html",
    ],
)
def test_unexpected_members_are_rejected(tmp_path, unexpected):
    archive = _write_zip(tmp_path / "unexpected.zip", _members_with({unexpected: b"payload"}))
    expectation = _expectation(archive, member_count=None)
    with pytest.raises(installer.InstallError, match="Unexpected"):
        with zipfile.ZipFile(archive) as zf:
            installer.check_members(zf.infolist(), expectation)


def test_missing_required_member_is_rejected(tmp_path):
    members = _base_members()
    del members["reports/images/charts.json"]
    archive = _write_zip(tmp_path / "missing.zip", members)
    expectation = _expectation(archive, member_count=len(members))
    with pytest.raises(installer.InstallError, match="missing required members"):
        with zipfile.ZipFile(archive) as zf:
            installer.check_members(zf.infolist(), expectation)


def test_member_count_mismatch_is_rejected(handoff):
    archive, expectation, _ = handoff
    strict = installer.HandoffExpectation(
        name=expectation.name,
        size=expectation.size,
        sha256=expectation.sha256,
        source_commit=expectation.source_commit,
        model_hashes=expectation.model_hashes,
        member_count=99,
    )
    with pytest.raises(installer.InstallError, match="entries"):
        with zipfile.ZipFile(archive) as zf:
            installer.check_members(zf.infolist(), strict)


# ---------------------------------------------------------------------------
# SOURCE_COMMIT verification
# ---------------------------------------------------------------------------


def test_missing_source_commit_is_rejected(tmp_path):
    members = _base_members()
    del members["SOURCE_COMMIT.txt"]
    archive = _write_zip(tmp_path / "no-commit.zip", members)
    expectation = _expectation(archive, member_count=len(members))
    with pytest.raises(installer.InstallError, match="SOURCE_COMMIT.txt"):
        with zipfile.ZipFile(archive) as zf:
            installer.check_members(zf.infolist(), expectation)


def test_wrong_source_commit_is_rejected(tmp_path):
    members = _base_members()
    members["SOURCE_COMMIT.txt"] = b"deadbeefdeadbeefdeadbeefdeadbeefdeadbeef\n"
    archive = _write_zip(tmp_path / "wrong-commit.zip", members)
    expectation = _expectation(archive)
    with pytest.raises(installer.InstallError, match="does not name the accepted A3 source commit"):
        installer.read_source_commit(archive, expectation)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="does not name the accepted A3 source commit"):
        installer.install(archive, repo_root=repo, expectation=expectation)


def test_source_commit_is_read_from_the_archive(handoff):
    archive, expectation, _ = handoff
    assert installer.read_source_commit(archive, expectation) == f"A3 source commit: {SOURCE_COMMIT}"


# ---------------------------------------------------------------------------
# D02 — notebook replacement
# ---------------------------------------------------------------------------


def test_d02_clean_checkout_notebook_is_replaced_and_preserved(handoff):
    archive, expectation, repo = handoff
    source = repo / NOTEBOOK_DESTINATION
    original = source.read_bytes()

    result = installer.install(archive, repo_root=repo, expectation=expectation)

    assert result["receipt"]["notebook_replacements"] == [NOTEBOOK_DESTINATION]
    installed = json.loads(source.read_text(encoding="utf-8"))
    assert all(cell["execution_count"] for cell in installed["cells"] if cell["cell_type"] == "code")
    assert result["receipt"]["evidence"]["notebook"]["action"] == "replace_source_notebook"

    backups = result["receipt"]["backups"]
    assert NOTEBOOK_DESTINATION in backups
    backup = repo / backups[NOTEBOOK_DESTINATION]
    assert backup.is_file() and backup.read_bytes() == original
    # The backup lives outside normal Git tracking.
    assert ".notebook-backups" in str(backup)


def test_d02_install_into_a_checkout_without_a_notebook(handoff_no_notebook):
    archive, expectation, repo = handoff_no_notebook
    result = installer.install(archive, repo_root=repo, expectation=expectation)
    assert result["receipt"]["evidence"]["notebook"]["action"] == "install_new"
    assert (repo / NOTEBOOK_DESTINATION).read_bytes() == _notebook_bytes(executed=True)
    assert result["receipt"]["backups"] == {}


def test_d02_repeated_installation_keeps_the_executed_notebook(handoff):
    archive, expectation, repo = handoff
    installer.install(archive, repo_root=repo, expectation=expectation)
    installed = (repo / NOTEBOOK_DESTINATION).read_bytes()
    backups_after_first = sorted((repo / installer.NOTEBOOK_BACKUP_DIR).iterdir())

    second = installer.install(archive, repo_root=repo, expectation=expectation)
    assert second["receipt"]["copied"] == []
    assert second["receipt"]["backups"] == {}
    assert (repo / NOTEBOOK_DESTINATION).read_bytes() == installed
    assert sorted((repo / installer.NOTEBOOK_BACKUP_DIR).iterdir()) == backups_after_first


def test_d02_locally_modified_notebook_is_refused_without_authorization(handoff):
    archive, expectation, repo = handoff
    target = repo / NOTEBOOK_DESTINATION
    modified = _synthetic_notebook(executed=False)
    modified["cells"][1]["source"] = ["print('locally edited by the student')\n"]
    target.write_bytes(json.dumps(modified, indent=1).encode())
    before = target.read_bytes()

    with pytest.raises(installer.InstallError, match="local modifications"):
        installer.install(archive, repo_root=repo, expectation=expectation)
    assert target.read_bytes() == before
    assert not (repo / "models").exists()


def test_d02_authorized_replacement_of_a_modified_notebook(handoff):
    archive, expectation, repo = handoff
    target = repo / NOTEBOOK_DESTINATION
    modified = _synthetic_notebook(executed=False)
    modified["cells"][1]["source"] = ["print('locally edited by the student')\n"]
    target.write_bytes(json.dumps(modified, indent=1).encode())
    before = target.read_bytes()

    result = installer.install(
        archive, repo_root=repo, expectation=expectation, replace_notebook=True
    )
    assert NOTEBOOK_DESTINATION in result["receipt"]["notebook_replacements"]
    assert result["receipt"]["evidence"]["notebook"]["action"] == (
        "replace_local_modification_authorized"
    )
    backup = repo / result["receipt"]["backups"][NOTEBOOK_DESTINATION]
    assert backup.read_bytes() == before


def test_d02_incoming_notebook_with_modified_code_is_refused(tmp_path):
    members = _base_members(executed=True)
    tampered = _synthetic_notebook(executed=True)
    tampered["cells"][3]["source"] = ["print('code changed in the archive')\n"]
    members[NOTEBOOK_DESTINATION] = json.dumps(tampered, indent=1).encode()
    archive = _write_zip(tmp_path / "code-change.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_source_notebook(repo)
    with pytest.raises(installer.InstallError, match="cell sources or cell order differ"):
        installer.install(archive, repo_root=repo, expectation=expectation)


@pytest.mark.parametrize("cell_index", [1, 8, 14])
def test_d02_incoming_notebook_with_unexecuted_cell_is_refused(tmp_path, cell_index):
    members = _base_members(executed=True)
    partial = _synthetic_notebook(executed=True)
    partial["cells"][cell_index]["execution_count"] = None
    partial["cells"][cell_index]["outputs"] = []
    members[NOTEBOOK_DESTINATION] = json.dumps(partial, indent=1).encode()
    archive = _write_zip(tmp_path / "partial.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="was not executed"):
        installer.install(archive, repo_root=repo, expectation=expectation)


def test_d02_incoming_notebook_with_error_output_is_refused(tmp_path):
    members = _base_members(executed=True)
    failed = _synthetic_notebook(executed=True)
    failed["cells"][2]["outputs"] = [
        {"output_type": "error", "ename": "RuntimeError", "evalue": "boom", "traceback": []}
    ]
    members[NOTEBOOK_DESTINATION] = json.dumps(failed, indent=1).encode()
    archive = _write_zip(tmp_path / "failed.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="raised an error"):
        installer.install(archive, repo_root=repo, expectation=expectation)


def test_d02_incoming_notebook_with_wrong_cell_count_is_refused(tmp_path):
    members = _base_members(executed=True, notebook_cells=14)
    archive = _write_zip(tmp_path / "short.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="code cells"):
        installer.install(archive, repo_root=repo, expectation=expectation)


def test_d02_unrelated_other_conflicts_still_require_force(handoff):
    archive, expectation, repo = handoff
    target = repo / "reports/images/metrics.json"
    target.parent.mkdir(parents=True)
    target.write_text('{"user": "local edit"}', encoding="utf-8")
    with pytest.raises(installer.InstallError, match="Refusing to overwrite"):
        installer.install(archive, repo_root=repo, expectation=expectation)
    assert target.read_text(encoding="utf-8") == '{"user": "local edit"}'


# ---------------------------------------------------------------------------
# Overwrite protection (non-notebook files)
# ---------------------------------------------------------------------------


def test_conflicting_file_is_not_overwritten_without_force(handoff):
    archive, expectation, repo = handoff
    target = repo / "models/images/hog_knn.joblib"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"student replaced this model")
    original = target.read_bytes()

    with pytest.raises(installer.InstallError, match="Refusing to overwrite"):
        installer.install(archive, repo_root=repo, expectation=expectation)
    assert target.read_bytes() == original
    assert not (repo / "models/images/hog_svm.joblib").exists()


def test_force_overwrites_and_is_reported(handoff):
    archive, expectation, repo = handoff
    target = repo / "reports/images/metrics.json"
    target.parent.mkdir(parents=True)
    target.write_text('{"user": "local edit"}', encoding="utf-8")

    result = installer.install(archive, repo_root=repo, expectation=expectation, force=True)
    assert "reports/images/metrics.json" in result["receipt"]["copied"]
    installed = json.loads(target.read_text(encoding="utf-8"))
    assert installed["task"] == "images"


def test_existing_directory_at_file_path_is_refused(handoff):
    archive, expectation, repo = handoff
    (repo / "models/images/hog_knn.joblib").mkdir(parents=True)
    with pytest.raises(installer.InstallError, match="not a regular file"):
        installer.install(archive, repo_root=repo, expectation=expectation)


# ---------------------------------------------------------------------------
# Report structure validation + CLI behaviour
# ---------------------------------------------------------------------------


def test_bad_report_structure_is_rejected_after_copy(tmp_path):
    members = _base_members()
    members["reports/images/metrics.json"] = json.dumps({"task": "regression", "models": []}).encode()
    archive = _write_zip(tmp_path / "bad-report.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="does not describe the images task"):
        installer.install(archive, repo_root=repo, expectation=expectation)


def test_missing_chart_groups_are_rejected(tmp_path):
    members = _base_members()
    charts = dict(SYNTHETIC_CHARTS)
    del charts["learning_curves"]
    members["reports/images/charts.json"] = json.dumps(charts).encode()
    archive = _write_zip(tmp_path / "bad-charts.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    with pytest.raises(installer.InstallError, match="charts.json is missing"):
        installer.install(archive, repo_root=repo, expectation=expectation)


def test_cli_returns_zero_on_success_and_prints_receipt(handoff, capsys, monkeypatch):
    archive, expectation, repo = handoff
    monkeypatch.setattr(installer, "EXPECTED", expectation)
    assert installer.main([str(archive), "--repo-root", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "A3 IMAGE ARTIFACT INSTALLATION RECEIPT" in out
    assert "Needs re-training : no" in out
    assert "Verified checkpoint metadata" in out
    assert "code cells executed" in out
    assert (repo / "models/images/mobilenetv2.keras").is_file()
    assert (repo / "models/images/mobilenetv2.checkpoint.json").is_file()


def test_cli_refuses_wrong_archive_and_returns_one(tmp_path, capsys):
    bogus = tmp_path / "A3-Verified-Handoff.zip"
    bogus.write_bytes(b"not the handoff")
    repo = tmp_path / "repo"
    repo.mkdir()
    assert installer.main([str(bogus), "--repo-root", str(repo)]) == 1
    assert "INSTALLATION REFUSED" in capsys.readouterr().err
    assert not any(repo.iterdir())


def test_cli_list_audits_without_installing(handoff, capsys):
    archive, expectation, repo = handoff
    assert installer.list_archive(archive, expectation) == 0
    out = capsys.readouterr().out
    assert "models/images/hog_knn.joblib" in out
    assert "models/images/hog_knn.checkpoint.json" in out
    assert "Entries : 14" in out
    assert "metadata" in out
    # Auditing writes nothing: no models, no reports, untouched seeded notebook.
    assert not (repo / "models").exists()
    assert not (repo / "reports").exists()
    assert (repo / NOTEBOOK_DESTINATION).read_bytes() == _notebook_bytes(executed=False)


def test_cli_replace_notebook_flag(handoff, monkeypatch):
    archive, expectation, repo = handoff
    monkeypatch.setattr(installer, "EXPECTED", expectation)
    target = repo / NOTEBOOK_DESTINATION
    modified = _synthetic_notebook(executed=False)
    modified["cells"][1]["source"] = ["print('local edit')\n"]
    target.write_bytes(json.dumps(modified, indent=1).encode())
    assert installer.main([str(archive), "--repo-root", str(repo)]) == 1
    assert installer.main(
        [str(archive), "--repo-root", str(repo), "--replace-notebook"]
    ) == 0


# ---------------------------------------------------------------------------
# The real pinned production identity must stay stable
# ---------------------------------------------------------------------------


def test_pinned_owner_identity_constants_are_recorded():
    assert installer.EXPECTED.size == 198151566
    assert installer.EXPECTED.sha256 == (
        "08da343c0dca2b0a2a2d092c7ba18f8eb5111698c80156b71890456815fb952b"
    )
    assert installer.EXPECTED.source_commit == "54120e2a73c10b9a1747a8c0034c696daaf2cffc"
    assert installer.EXPECTED.member_count == 14
    assert installer.EXPECTED.model_hashes == {
        "models/images/hog_knn.joblib": "53850ba4c82970125f9a7f6655c28cec938a783ebb1759b0ba56e2b5fbc25e87",
        "models/images/hog_svm.joblib": "664677f9fafcf5b0edd4229d7bd6c190ed8d32aef95a4239e706c5d99811b18a",
        "models/images/mobilenetv2.keras": "e0e7611a6010a54867e12018386ccf4076dc0ec4a4eea6d953415674837e7016",
    }
    assert installer.EXPECTED.checkpoints == {
        "models/images/hog_knn.checkpoint.json": "models/images/hog_knn.joblib",
        "models/images/hog_svm.checkpoint.json": "models/images/hog_svm.joblib",
        "models/images/mobilenetv2.checkpoint.json": "models/images/mobilenetv2.keras",
    }
    assert installer.EXPECTED.report_manifest == "reports/images/artifact_sha256.json"


def test_accepted_source_notebook_constants_match_the_repository():
    """The accepted notebook identity must describe the immutable A3 source notebook.

    The working tree copy is the unexecuted source in a clean checkout but the executed
    copy after a verified installation, so the reference is read from Git at the pinned
    A3 commit instead of from the working tree.
    """
    committed = immutable_notebook_bytes()
    assert _sha256(committed) == installer.ACCEPTED_SOURCE_NOTEBOOK_SHA256
    notebook = json.loads(committed)
    assert installer.notebook_signature(notebook) == installer.ACCEPTED_SOURCE_NOTEBOOK_SIGNATURE
    code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == installer.ACCEPTED_NOTEBOOK_CODE_CELLS == 15
    # The accepted source notebook is the unexecuted version.
    assert all(cell.get("execution_count") is None for cell in code_cells)
    # Whatever the working tree holds must still be that source or its installed executed copy.
    assert installer.is_accepted_source_notebook(
        ROOT / installer.NOTEBOOK_DESTINATION, installer.EXPECTED.notebook
    )


def test_synthetic_archive_is_refused_by_the_real_owner_identity(handoff):
    archive, _, repo = handoff
    with pytest.raises(installer.InstallError):
        installer.install(archive, repo_root=repo, expectation=installer.EXPECTED)
    assert not (repo / "models").exists()
    assert not (repo / "reports").exists()
    assert (repo / NOTEBOOK_DESTINATION).read_bytes() == _notebook_bytes(executed=False)


def test_optional_top_level_folder_is_stripped(tmp_path):
    members = {f"A3-Verified-Handoff/{name}": data for name, data in _base_members().items()}
    archive = _write_zip(tmp_path / "foldered.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    _seed_source_notebook(repo)
    installer.install(archive, repo_root=repo, expectation=expectation)
    assert (repo / "models/images/hog_knn.joblib").is_file()
    assert (repo / "models/images/hog_knn.checkpoint.json").is_file()
    assert not (repo / "A3-Verified-Handoff").exists()

"""Security and integrity tests for scripts/install_image_artifacts.py.

Every archive used here is an explicitly synthetic fixture built in a pytest
temporary directory. No owner artifact, model binary or real handoff ZIP is
used, and nothing is installed into the repository.

The synthetic tests use their own HandoffExpectation so that the real owner
handoff identity (size, SHA-256, pinned model digests) is exercised separately
without needing the owner ZIP, which is not available inside Arena.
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

SOURCE_COMMIT = "0000000000000000000000000000000000000000"

SYNTHETIC_MODELS = {
    "models/images/hog_knn.joblib": b"synthetic-hog-knn-not-a-real-model",
    "models/images/hog_svm.joblib": b"synthetic-hog-svm-not-a-real-model",
    "models/images/mobilenetv2.keras": b"synthetic-keras-not-a-real-model",
}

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
    "learning_curves": {"mobilenetv2": [{"epoch": 1, "train_accuracy": 0.5, "val_accuracy": 0.5}]},
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _base_members() -> dict[str, bytes]:
    members = dict(SYNTHETIC_MODELS)
    members.update(
        {
            "reports/images/metrics.json": json.dumps(SYNTHETIC_METRICS).encode(),
            "reports/images/charts.json": json.dumps(SYNTHETIC_CHARTS).encode(),
            "reports/images/artifact_sha256.json": json.dumps(
                {Path(name).name: _sha256(data) for name, data in SYNTHETIC_MODELS.items()}
            ).encode(),
            "notebooks/03_Image_Classification.ipynb": b'{"cells": [], "nbformat": 4}',
            "SOURCE_COMMIT.txt": f"A3 source commit: {SOURCE_COMMIT}\n".encode(),
        }
    )
    return members


def _write_zip(path: Path, members: dict[str, bytes] | list[tuple[str, bytes]]) -> Path:
    items = list(members.items()) if isinstance(members, dict) else list(members)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in items:
            zf.writestr(name, data)
    return path


_DEFAULT = object()


def _expectation(archive: Path, member_count=_DEFAULT) -> installer.HandoffExpectation:
    """Build the expected identity for a synthetic archive (member_count=None disables the check)."""
    return installer.HandoffExpectation(
        name=archive.name,
        size=archive.stat().st_size,
        sha256=_sha256(archive.read_bytes()),
        source_commit=SOURCE_COMMIT,
        model_hashes={name: _sha256(data) for name, data in SYNTHETIC_MODELS.items()},
        member_count=len(_base_members()) if member_count is _DEFAULT else member_count,
    )


@pytest.fixture()
def handoff(tmp_path: Path):
    """A valid synthetic handoff archive plus its expectation and install root."""
    archive = _write_zip(tmp_path / "handoff.zip", _base_members())
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    return archive, expectation, repo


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


def test_repeat_run_is_idempotent(handoff):
    archive, expectation, repo = handoff
    installer.install(archive, repo_root=repo, expectation=expectation)
    before = {name: _sha256((repo / name).read_bytes()) for name in installer.REQUIRED_MEMBERS}

    second = installer.install(archive, repo_root=repo, expectation=expectation)
    assert second["receipt"]["copied"] == []
    assert sorted(second["receipt"]["identical"]) == sorted(installer.REQUIRED_MEMBERS)
    after = {name: _sha256((repo / name).read_bytes()) for name in installer.REQUIRED_MEMBERS}
    assert before == after


def test_dry_run_writes_nothing(handoff):
    archive, expectation, repo = handoff
    result = installer.install(archive, repo_root=repo, expectation=expectation, dry_run=True)
    assert result["dry_run"] is True
    assert sorted(result["to_install"]) == sorted(installer.REQUIRED_MEMBERS)
    assert not any((repo / name).exists() for name in installer.REQUIRED_MEMBERS)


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
# Unsafe member paths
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
    with pytest.raises(installer.InstallError, match="Unexpected archive member"):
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
# Overwrite protection
# ---------------------------------------------------------------------------


def test_conflicting_file_is_not_overwritten_without_force(handoff):
    archive, expectation, repo = handoff
    target = repo / "reports/images/metrics.json"
    target.parent.mkdir(parents=True)
    target.write_text('{"user": "local edit"}', encoding="utf-8")
    original = target.read_bytes()

    with pytest.raises(installer.InstallError, match="Refusing to overwrite"):
        installer.install(archive, repo_root=repo, expectation=expectation)
    assert target.read_bytes() == original
    assert not (repo / "models/images/hog_knn.joblib").exists()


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


def test_cli_returns_zero_on_success_and_prints_receipt(handoff, capsys, monkeypatch):
    archive, expectation, repo = handoff
    monkeypatch.setattr(installer, "EXPECTED", expectation)
    assert installer.main([str(archive), "--repo-root", str(repo)]) == 0
    out = capsys.readouterr().out
    assert "A3 IMAGE ARTIFACT INSTALLATION RECEIPT" in out
    assert "Needs re-training : no" in out
    assert (repo / "models/images/mobilenetv2.keras").is_file()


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
    assert "metadata" in out
    assert not any(repo.iterdir())


# ---------------------------------------------------------------------------
# The real pinned identity must stay stable and must not match fakes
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


def test_synthetic_archive_is_refused_by_the_real_owner_identity(handoff):
    archive, _, repo = handoff
    with pytest.raises(installer.InstallError):
        installer.install(archive, repo_root=repo, expectation=installer.EXPECTED)
    assert not any(repo.iterdir())


def test_optional_top_level_folder_is_stripped(tmp_path):
    members = {f"A3-Verified-Handoff/{name}": data for name, data in _base_members().items()}
    archive = _write_zip(tmp_path / "foldered.zip", members)
    expectation = _expectation(archive)
    repo = tmp_path / "repo"
    repo.mkdir()
    installer.install(archive, repo_root=repo, expectation=expectation)
    assert (repo / "models/images/hog_knn.joblib").is_file()
    assert not (repo / "A3-Verified-Handoff").exists()

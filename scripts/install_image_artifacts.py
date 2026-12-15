"""Install the owner-verified A3 image-classification handoff ZIP (Windows friendly).

The A3 image models were trained on the owner's own computer, not inside Arena.
They travel as a single ZIP that the owner creates locally.  This script checks
that ZIP byte-for-byte, then copies the three saved models, their checkpoint
metadata, the reports and the executed notebook into their repository paths.  It
never trains anything and never downloads anything.

The production handoff contains exactly these fourteen members::

    models/images/hog_knn.joblib
    models/images/hog_knn.checkpoint.json
    models/images/hog_svm.joblib
    models/images/hog_svm.checkpoint.json
    models/images/mobilenetv2.keras
    models/images/mobilenetv2.checkpoint.json
    reports/images/artifact_sha256.json
    reports/images/charts.json
    reports/images/dataset.json
    reports/images/evaluation.json
    reports/images/gallery.png
    reports/images/metrics.json
    notebooks/03_Image_Classification.ipynb
    SOURCE_COMMIT.txt

Usage (Windows CMD, from the repository root, virtual environment active):

    python scripts\\install_image_artifacts.py E:\\ML-Studio-Local\\A3-Verified-Handoff.zip

    python scripts\\install_image_artifacts.py --list  <zip>     # audit only
    python scripts\\install_image_artifacts.py --dry-run <zip>   # verify, write nothing
    python scripts\\install_image_artifacts.py --force <zip>     # replace differing files
    python scripts\\install_image_artifacts.py --replace-notebook <zip>

Safety rules enforced here:

1.  The archive size and SHA-256 must match the owner-reported handoff exactly.
2.  The archive must be a readable ZIP whose CRCs verify.
3.  Every member path must be a plain relative path (no ``..``, no drive letter,
    no backslash, no absolute path) and must land on an allowed destination.
4.  Duplicate member paths (case-insensitively, as on Windows) are rejected.
5.  Symlinks, encrypted members and directory-escaping members are rejected.
6.  Exactly the three known model files and their three checkpoint metadata files
    are accepted under ``models/images/``; each model must match its pinned
    SHA-256 before anything is copied.
7.  Each checkpoint JSON must describe its own model file: its ``sha256`` entry
    must equal that model's digest, and the metadata the training code writes
    (``fingerprint`` plus ``tuning``/``best_parameters`` or ``learning_curves``)
    must be present.
8.  ``reports/images/artifact_sha256.json`` must list exactly the three model
    files with exactly the pinned digests.
9.  The embedded ``SOURCE_COMMIT.txt`` must name the accepted A3 source commit.
10. The incoming executed notebook must have the accepted source cells in the
    accepted order, all fifteen code cells executed without error, and may
    replace the repository's unexecuted source notebook (which is preserved as a
    backup and remains in Git).  A locally modified notebook is only replaced
    when ``--replace-notebook`` is given explicitly.
11. Files are extracted to a private staging directory first, validated there,
    then copied into place atomically.
12. An existing different file is never overwritten silently: the run stops
    unless ``--force`` is given, and an identical file is simply skipped so
    repeated runs are safe.
13. The installed files are re-hashed and a receipt is printed.

Exit codes: 0 = installed or already up to date, 1 = refused or failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Pinned owner handoff identity (see docs/A5/HANDOFF.md, CP04 and R2/D01)
# ---------------------------------------------------------------------------

A3_SOURCE_COMMIT = "54120e2a73c10b9a1747a8c0034c696daaf2cffc"

# Accepted A3 source notebook (the unexecuted file committed by track A3).
# source_sha256 : whole-file digest of the committed source notebook
# source_signature : digest of (cell type, cell source) in order, which ignores
#                    outputs, execution counts and normal execution metadata
ACCEPTED_SOURCE_NOTEBOOK_SHA256 = "3bf6e2521a24ba3855ced24b8654246307eab1624d2e9c3d1660a13cf4f98617"
ACCEPTED_SOURCE_NOTEBOOK_SIGNATURE = "c8e377291e3bae9c3a6ee91bfeb057a5cd16c48350194b4cb37cd71f06ce3c9a"
ACCEPTED_NOTEBOOK_CODE_CELLS = 15
NOTEBOOK_DESTINATION = "notebooks/03_Image_Classification.ipynb"
NOTEBOOK_BACKUP_DIR = "notebooks/.notebook-backups"


@dataclass(frozen=True)
class NotebookExpectation:
    """Identity of the accepted source notebook that the handoff may replace."""

    destination: str
    source_sha256: str
    source_signature: str
    code_cells: int


@dataclass(frozen=True)
class HandoffExpectation:
    """Everything that must match for a handoff archive to be accepted."""

    name: str
    size: int
    sha256: str
    source_commit: str
    model_hashes: dict[str, str]
    member_count: int | None = None
    max_members: int = 40
    max_total_bytes: int = 400 * 1024 * 1024
    checkpoints: dict[str, str] = field(default_factory=dict)
    report_manifest: str | None = None
    notebook: NotebookExpectation | None = None
    required_members: tuple[str, ...] = ()


MODEL_CHECKPOINTS = {
    "models/images/hog_knn.checkpoint.json": "models/images/hog_knn.joblib",
    "models/images/hog_svm.checkpoint.json": "models/images/hog_svm.joblib",
    "models/images/mobilenetv2.checkpoint.json": "models/images/mobilenetv2.keras",
}

# Members that must be present in the production archive (13 installed files;
# SOURCE_COMMIT.txt is the fourteenth member and is required separately).
REQUIRED_MEMBERS = (
    "models/images/hog_knn.joblib",
    "models/images/hog_knn.checkpoint.json",
    "models/images/hog_svm.joblib",
    "models/images/hog_svm.checkpoint.json",
    "models/images/mobilenetv2.keras",
    "models/images/mobilenetv2.checkpoint.json",
    "reports/images/artifact_sha256.json",
    "reports/images/charts.json",
    "reports/images/dataset.json",
    "reports/images/evaluation.json",
    "reports/images/gallery.png",
    "reports/images/metrics.json",
    NOTEBOOK_DESTINATION,
)

EXPECTED = HandoffExpectation(
    name="A3-Verified-Handoff.zip",
    size=198151566,
    sha256="08da343c0dca2b0a2a2d092c7ba18f8eb5111698c80156b71890456815fb952b",
    source_commit=A3_SOURCE_COMMIT,
    model_hashes={
        "models/images/hog_knn.joblib": "53850ba4c82970125f9a7f6655c28cec938a783ebb1759b0ba56e2b5fbc25e87",
        "models/images/hog_svm.joblib": "664677f9fafcf5b0edd4229d7bd6c190ed8d32aef95a4239e706c5d99811b18a",
        "models/images/mobilenetv2.keras": "e0e7611a6010a54867e12018386ccf4076dc0ec4a4eea6d953415674837e7016",
    },
    member_count=14,
    checkpoints=dict(MODEL_CHECKPOINTS),
    report_manifest="reports/images/artifact_sha256.json",
    notebook=NotebookExpectation(
        destination=NOTEBOOK_DESTINATION,
        source_sha256=ACCEPTED_SOURCE_NOTEBOOK_SHA256,
        source_signature=ACCEPTED_SOURCE_NOTEBOOK_SIGNATURE,
        code_cells=ACCEPTED_NOTEBOOK_CODE_CELLS,
    ),
    required_members=REQUIRED_MEMBERS,
)

SOURCE_COMMIT_MEMBER = "SOURCE_COMMIT.txt"
SOURCE_COMMIT_KEY = SOURCE_COMMIT_MEMBER.casefold()

# Plain-text metadata files that may sit at the archive root. They are checked
# but never copied into the repository.
ROOT_METADATA = frozenset(
    {"source_commit.txt", "manifest.json", "sha256sums.txt", "readme.md", "readme.txt", "install.txt"}
)

# Non-executable report file types that may accompany the required reports.
REPORT_SUFFIXES = frozenset({".json", ".png", ".md", ".txt"})

# A single optional top-level folder is accepted and stripped (owner conveniences).
STRIPPABLE_ROOTS = frozenset({"a3-verified-handoff", "a3_verified_handoff", "a3_handoff", "handoff"})

TEMP_SUFFIX = ".a3install.tmp"

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
HEX_DIGITS = set("0123456789abcdef")


class InstallError(RuntimeError):
    """Raised when the handoff archive is missing, unsafe, or inconsistent."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path, chunk: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value.lower()) <= HEX_DIGITS


def _human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"


def describe_bytes(value: int) -> str:
    return _human_bytes(value)


# ---------------------------------------------------------------------------
# Notebook helpers (shared by the installer and scripts/verify_install.py)
# ---------------------------------------------------------------------------


def notebook_cell_source(cell: dict[str, Any]) -> str:
    """Return one cell's source with normalised line endings."""
    source = cell.get("source", "")
    if isinstance(source, list):
        source = "".join(str(part) for part in source)
    return str(source).replace("\r\n", "\n").replace("\r", "\n")


def notebook_signature(notebook: dict[str, Any]) -> str:
    """Digest of cell types and cell sources in order, ignoring outputs/metadata."""
    cells = notebook.get("cells")
    if not isinstance(cells, list):
        raise InstallError("Notebook has no cell list.")
    structure = [
        [str(cell.get("cell_type", "")), notebook_cell_source(cell)]
        for cell in cells
        if isinstance(cell, dict)
    ]
    payload = json.dumps(structure, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def notebook_code_cells(notebook: dict[str, Any]) -> list[dict[str, Any]]:
    return [cell for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"]


def validate_executed_notebook(
    notebook: dict[str, Any], expectation: NotebookExpectation | None
) -> dict[str, Any]:
    """Validate an executed notebook against the accepted source notebook identity."""
    if expectation is None:
        raise InstallError("This installation has no accepted source notebook to compare against.")
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise InstallError("Incoming notebook is not a valid nbformat 4 document.")
    if notebook.get("nbformat") != 4:
        raise InstallError(f"Incoming notebook nbformat is {notebook.get('nbformat')}, expected 4.")

    code_cells = notebook_code_cells(notebook)
    if len(code_cells) != expectation.code_cells:
        raise InstallError(
            f"Incoming notebook has {len(code_cells)} code cells; the accepted source "
            f"notebook has {expectation.code_cells}."
        )

    signature = notebook_signature(notebook)
    if signature != expectation.source_signature:
        raise InstallError(
            "Incoming notebook code does not match the accepted source notebook "
            "(cell sources or cell order differ). Refusing to install a notebook with "
            "modified code."
        )

    for index, cell in enumerate(code_cells, start=1):
        count = cell.get("execution_count")
        if not isinstance(count, int) or isinstance(count, bool):
            raise InstallError(
                f"Code cell {index} was not executed (execution_count is {count!r}). "
                "Install the executed notebook created during training."
            )
        for output in cell.get("outputs") or []:
            if isinstance(output, dict) and output.get("output_type") == "error":
                raise InstallError(
                    f"Code cell {index} raised an error during execution "
                    f"({output.get('ename')}: {output.get('evalue')})."
                )

    return {
        "signature": signature,
        "code_cells": len(code_cells),
        "execution_counts": [cell.get("execution_count") for cell in code_cells],
    }


def load_notebook(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InstallError(f"Notebook is not valid JSON: {path} ({exc})") from exc


def is_accepted_source_notebook(path: Path, expectation: NotebookExpectation | None) -> bool:
    """True when an existing notebook is the accepted source (or an executed copy of it)."""
    if expectation is None or not path.is_file():
        return False
    if sha256_file(path) == expectation.source_sha256:
        return True
    try:
        return notebook_signature(load_notebook(path)) == expectation.source_signature
    except InstallError:
        return False


# ---------------------------------------------------------------------------
# 1. Archive identity
# ---------------------------------------------------------------------------


def verify_archive_identity(
    archive: Path, expectation: HandoffExpectation | None = None
) -> dict[str, Any]:
    """Check the archive exists and matches the pinned size and SHA-256."""
    expectation = expectation or EXPECTED
    if not archive.is_file():
        raise InstallError(f"Handoff archive not found: {archive}")
    size = archive.stat().st_size
    digest = sha256_file(archive)
    if size != expectation.size:
        raise InstallError(
            f"Archive size mismatch: expected {expectation.size} bytes "
            f"({describe_bytes(expectation.size)}), found {size} bytes. "
            "This is not the verified handoff package."
        )
    if digest != expectation.sha256:
        raise InstallError(
            "Archive SHA-256 mismatch.\n"
            f"  expected {expectation.sha256}\n"
            f"  actual   {digest}\n"
            "Refusing to install: the package is not the verified handoff."
        )
    return {"path": str(archive), "size": size, "sha256": digest, "name": archive.name}


# ---------------------------------------------------------------------------
# 2. Member policy
# ---------------------------------------------------------------------------


def _is_symlink(info: zipfile.ZipInfo) -> bool:
    return (info.external_attr >> 16) & 0o170000 == 0o120000


def _strip_optional_prefix(normalized: str) -> str:
    parts = normalized.split("/")
    if len(parts) > 1 and parts[0].casefold() in STRIPPABLE_ROOTS:
        return "/".join(parts[1:])
    return normalized


def _check_member_name(info: zipfile.ZipInfo) -> str:
    """Validate one raw ZIP member name and return it normalised (forward slashes)."""
    raw = info.filename
    if not raw or raw != raw.strip():
        raise InstallError(f"Unsafe archive member name (blank or padded): {raw!r}")
    if "\\" in raw:
        raise InstallError(f"Unsafe archive member uses a backslash: {raw!r}")
    if raw.startswith("/"):
        raise InstallError(f"Unsafe archive member is an absolute path: {raw!r}")
    if len(raw) > 1 and raw[1] == ":":
        raise InstallError(f"Unsafe archive member uses a drive letter: {raw!r}")
    if info.flag_bits & 0x1:
        raise InstallError(f"Encrypted archive member is not supported: {raw!r}")
    if _is_symlink(info):
        raise InstallError(f"Archive member is a symlink, refusing to extract: {raw!r}")
    parts = [p for p in PurePosixPath(raw.rstrip("/")).parts if p not in (".",)]
    if any(part == ".." for part in parts):
        raise InstallError(f"Archive member escapes the extraction root: {raw!r}")
    return "/".join(parts)


def _destination_for(member: str) -> str | None:
    """Map an archive member to a repository-relative destination (None = metadata only)."""
    stripped = _strip_optional_prefix(member)
    if stripped.casefold() in ROOT_METADATA and "/" not in stripped:
        return None
    if stripped in REQUIRED_MEMBERS:
        return stripped
    if stripped.startswith("models/images/"):
        # Execution formats are only accepted at the three pinned model paths and
        # their three checkpoint metadata files.
        raise InstallError(
            f"Unexpected model member {member!r}. Only the three pinned model files and "
            "their three .checkpoint.json metadata files are accepted under models/images/."
        )
    if stripped.startswith("reports/images/"):
        suffix = PurePosixPath(stripped).suffix.lower()
        if suffix in REPORT_SUFFIXES:
            return stripped
    raise InstallError(
        f"Unexpected archive member {member!r}. Allowed: the three pinned models with "
        "their checkpoint metadata, reports/images/*.json|png|md|txt, "
        "notebooks/03_Image_Classification.ipynb, and root-level metadata files."
    )


def check_members(
    infos: list[zipfile.ZipInfo], expectation: HandoffExpectation | None = None
) -> tuple[list[tuple[zipfile.ZipInfo, str]], set[str], bool]:
    """Validate every member and return (files to install, metadata names, saw_source_commit)."""
    expectation = expectation or EXPECTED
    if not infos:
        raise InstallError("The archive is empty.")
    if len(infos) > expectation.max_members:
        raise InstallError(
            f"Archive has {len(infos)} members; at most {expectation.max_members} are allowed."
        )
    if expectation.member_count is not None and len(infos) != expectation.member_count:
        raise InstallError(
            f"Archive has {len(infos)} entries; the verified handoff has "
            f"{expectation.member_count}. Refusing to install."
        )

    total_bytes = sum(info.file_size for info in infos)
    if total_bytes > expectation.max_total_bytes:
        raise InstallError(
            f"Archive expands to {describe_bytes(total_bytes)}, above the "
            f"{describe_bytes(expectation.max_total_bytes)} safety limit."
        )

    plan: list[tuple[zipfile.ZipInfo, str]] = []
    metadata: set[str] = set()
    seen: dict[str, str] = {}
    saw_source_commit = False

    for info in infos:
        member = _check_member_name(info)
        is_dir_member = info.filename.endswith("/")
        # Directory placeholders carry no data; validate the name, then ignore them.
        destination = None if is_dir_member else _destination_for(member)
        key = (destination or _strip_optional_prefix(member)).casefold()
        if key in seen:
            raise InstallError(
                f"Duplicate archive member path: {member!r} conflicts with {seen[key]!r}."
            )
        seen[key] = member
        if is_dir_member:
            continue
        if destination is None:
            metadata.add(_strip_optional_prefix(member).casefold())
            if _strip_optional_prefix(member).casefold() == SOURCE_COMMIT_KEY:
                saw_source_commit = True
            continue
        plan.append((info, destination))

    installed = {destination for _, destination in plan}
    required = expectation.required_members or REQUIRED_MEMBERS
    missing = [name for name in required if name not in installed]
    if missing:
        raise InstallError("The archive is missing required members: " + ", ".join(missing))
    if not saw_source_commit:
        raise InstallError(f"The archive is missing the required {SOURCE_COMMIT_MEMBER} entry.")
    return plan, metadata, saw_source_commit


# ---------------------------------------------------------------------------
# 3. Staging + staged validation
# ---------------------------------------------------------------------------


def stage_members(
    archive: Path,
    plan: list[tuple[zipfile.ZipInfo, str]],
    staging: Path,
    expectation: HandoffExpectation | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract planned members into a private staging directory and hash them."""
    staged: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(archive) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise InstallError(f"ZIP integrity check failed on member {bad!r} (CRC mismatch).")
        for info, destination in plan:
            target = staging / destination
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            written = 0
            with zf.open(info) as source, target.open("wb") as sink:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    written += len(block)
                    if written > info.file_size:
                        raise InstallError(f"Member {info.filename!r} grew while reading.")
                    digest.update(block)
                    sink.write(block)
            if written != info.file_size:
                raise InstallError(f"Member {info.filename!r} was truncated while reading.")
            staged[destination] = {
                "sha256": digest.hexdigest(),
                "size": written,
                "staged_path": target,
                "archive_name": info.filename,
            }
    return staged


def verify_staged_hashes(
    staged: dict[str, dict[str, Any]], expectation: HandoffExpectation | None = None
) -> None:
    """Confirm the three pinned model digests before anything reaches the repository."""
    expectation = expectation or EXPECTED
    for destination, expected_hash in expectation.model_hashes.items():
        record = staged.get(destination)
        if record is None:
            raise InstallError(f"Required model artifact missing from archive: {destination}")
        if record["sha256"] != expected_hash:
            raise InstallError(
                f"Model hash mismatch for {destination}.\n"
                f"  expected {expected_hash}\n"
                f"  actual   {record['sha256']}"
            )


def _load_json_member(staged: dict[str, dict[str, Any]], destination: str) -> Any:
    record = staged.get(destination)
    if record is None:
        raise InstallError(f"Required archive member missing: {destination}")
    try:
        return json.loads(record["staged_path"].read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise InstallError(f"{destination} is not valid JSON: {exc}") from exc


def validate_staged_checkpoints(
    staged: dict[str, dict[str, Any]], expectation: HandoffExpectation | None = None
) -> dict[str, dict[str, Any]]:
    """Validate every checkpoint JSON against its own model file digest and shape."""
    expectation = expectation or EXPECTED
    summary: dict[str, dict[str, Any]] = {}
    for checkpoint, model in expectation.checkpoints.items():
        model_record = staged.get(model)
        if model_record is None:
            raise InstallError(f"Checkpoint {checkpoint} has no matching model file {model}.")
        metadata = _load_json_member(staged, checkpoint)
        if not isinstance(metadata, dict):
            raise InstallError(f"{checkpoint} must contain a JSON object.")
        recorded = metadata.get("sha256")
        if not _is_sha256(recorded):
            raise InstallError(f"{checkpoint} has no valid sha256 field.")
        if recorded != model_record["sha256"]:
            raise InstallError(
                f"{checkpoint} describes a different model file.\n"
                f"  checkpoint sha256 {recorded}\n"
                f"  actual model      {model_record['sha256']}"
            )
        fingerprint = metadata.get("fingerprint")
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            raise InstallError(f"{checkpoint} has no checkpoint fingerprint.")

        if model.endswith(".keras"):
            if not isinstance(metadata.get("learning_curves"), list):
                raise InstallError(
                    f"{checkpoint} must include the measured learning_curves list."
                )
        else:
            if not isinstance(metadata.get("tuning"), list) or not metadata["tuning"]:
                raise InstallError(f"{checkpoint} must include the training tuning results.")
            if not isinstance(metadata.get("best_parameters"), dict):
                raise InstallError(f"{checkpoint} must include the selected best_parameters.")

        summary[checkpoint] = {
            "model": model,
            "sha256": recorded,
            "fingerprint": fingerprint,
            "keys": sorted(metadata),
        }
    return summary


def validate_staged_report_manifest(
    staged: dict[str, dict[str, Any]], expectation: HandoffExpectation | None = None
) -> dict[str, str]:
    """Validate reports/images/artifact_sha256.json against the pinned model digests."""
    expectation = expectation or EXPECTED
    destination = expectation.report_manifest
    if not destination:
        return {}
    manifest = _load_json_member(staged, destination)
    if not isinstance(manifest, dict):
        raise InstallError(f"{destination} must contain a JSON object of filename -> sha256.")
    expected_names = {Path(model).name for model in expectation.model_hashes}
    if set(manifest) != expected_names:
        raise InstallError(
            f"{destination} must list exactly the three model files; found {sorted(manifest)}."
        )
    for name, expected_hash in expectation.model_hashes.items():
        recorded = manifest[Path(name).name]
        if recorded != expected_hash:
            raise InstallError(
                f"{destination} disagrees with the pinned digest for {Path(name).name}.\n"
                f"  manifest {recorded}\n  pinned   {expected_hash}"
            )
        staged_hash = staged[name]["sha256"]
        if recorded != staged_hash:
            raise InstallError(f"{destination} disagrees with the archive's own {name} digest.")
    return {name: manifest[Path(name).name] for name in expectation.model_hashes}


def validate_staged_reports(staged: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Validate every staged report file before anything is copied into the repository."""
    summary: dict[str, Any] = {"json": [], "png": []}
    for destination, record in sorted(staged.items()):
        if not destination.startswith("reports/images/"):
            continue
        suffix = PurePosixPath(destination).suffix.lower()
        if suffix == ".json":
            _load_json_member(staged, destination)
            summary["json"].append(destination)
        elif suffix == ".png":
            with record["staged_path"].open("rb") as handle:
                if handle.read(8) != PNG_MAGIC:
                    raise InstallError(f"{destination} is not a valid PNG image.")
            summary["png"].append(destination)
    if "reports/images/metrics.json" not in summary["json"]:
        raise InstallError("reports/images/metrics.json is required.")
    if "reports/images/charts.json" not in summary["json"]:
        raise InstallError("reports/images/charts.json is required.")
    return summary


def validate_staged_notebook(
    staged: dict[str, dict[str, Any]],
    repo_root: Path,
    expectation: HandoffExpectation | None = None,
    replace_notebook: bool = False,
) -> dict[str, Any]:
    """Validate the incoming executed notebook and decide whether it may replace the local one."""
    expectation = expectation or EXPECTED
    notebook_expectation = expectation.notebook
    if notebook_expectation is None:
        raise InstallError("This installation has no accepted source notebook identity.")
    record = staged.get(notebook_expectation.destination)
    if record is None:
        raise InstallError(f"Required archive member missing: {notebook_expectation.destination}")

    incoming = load_notebook(record["staged_path"])
    details = validate_executed_notebook(incoming, notebook_expectation)

    existing = repo_root / notebook_expectation.destination
    if not existing.is_file():
        action = "install_new"
    elif sha256_file(existing) == record["sha256"]:
        action = "identical"
    elif is_accepted_source_notebook(existing, notebook_expectation):
        action = "replace_source_notebook"
    elif replace_notebook:
        action = "replace_local_modification_authorized"
    else:
        raise InstallError(
            f"{notebook_expectation.destination} has local modifications that do not match "
            "the accepted source notebook or an executed copy of it. Re-run with "
            "--replace-notebook only if you intend to overwrite that local work."
        )
    if action == "replace_local_modification_authorized":
        details["warning"] = "A locally modified notebook will be replaced (authorized)."
    details["action"] = action
    details["staged_sha256"] = record["sha256"]
    return details


def validate_staged(
    staged: dict[str, dict[str, Any]],
    repo_root: Path,
    expectation: HandoffExpectation | None = None,
    replace_notebook: bool = False,
) -> dict[str, Any]:
    """Run every pre-copy validation and return the collected evidence."""
    expectation = expectation or EXPECTED
    verify_staged_hashes(staged, expectation)
    return {
        "models": {
            name: staged[name]["sha256"] for name in expectation.model_hashes
        },
        "checkpoints": validate_staged_checkpoints(staged, expectation),
        "report_manifest": validate_staged_report_manifest(staged, expectation),
        "reports": validate_staged_reports(staged),
        "notebook": validate_staged_notebook(staged, repo_root, expectation, replace_notebook),
    }


def read_source_commit(archive: Path, expectation: HandoffExpectation | None = None) -> str:
    """Read SOURCE_COMMIT.txt from the archive and verify it names the accepted A3 commit."""
    expectation = expectation or EXPECTED
    with zipfile.ZipFile(archive) as zf:
        candidates = [
            info for info in zf.infolist()
            if _strip_optional_prefix(_check_member_name(info)).casefold() == SOURCE_COMMIT_KEY
        ]
        if not candidates:
            raise InstallError(f"The archive is missing the required {SOURCE_COMMIT_MEMBER} entry.")
        if len(candidates) > 1:
            raise InstallError(f"The archive contains more than one {SOURCE_COMMIT_MEMBER} entry.")
        info = candidates[0]
        if info.file_size > 64 * 1024:
            raise InstallError(f"{SOURCE_COMMIT_MEMBER} is unexpectedly large.")
        text = zf.read(info).decode("utf-8", errors="strict")
    if expectation.source_commit not in text:
        raise InstallError(
            f"{SOURCE_COMMIT_MEMBER} does not name the accepted A3 source commit "
            f"{expectation.source_commit}. Found: {text.strip()[:200]!r}"
        )
    return text.strip()


# ---------------------------------------------------------------------------
# 4. Installation plan and copy
# ---------------------------------------------------------------------------


def plan_installation(
    staged: dict[str, dict[str, Any]],
    repo_root: Path,
    force: bool = False,
    expectation: HandoffExpectation | None = None,
    notebook_verdict: dict[str, Any] | None = None,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return (to_install, identical, conflicts, verified_notebook_replacements)."""
    expectation = expectation or EXPECTED
    notebook_destination = (
        expectation.notebook.destination if expectation.notebook is not None else None
    )
    to_install: list[str] = []
    identical: list[str] = []
    conflicts: list[str] = []
    notebook_replacements: list[str] = []
    approved_notebook_action = (notebook_verdict or {}).get("action")

    for destination, record in sorted(staged.items()):
        target = (repo_root / destination).resolve()
        if not target.is_relative_to(repo_root.resolve()):
            raise InstallError(f"Refusing to write outside the repository: {destination}")
        if target.is_file():
            if sha256_file(target) == record["sha256"]:
                identical.append(destination)
                continue
            if destination == notebook_destination and approved_notebook_action in {
                "replace_source_notebook",
                "replace_local_modification_authorized",
            }:
                # The only verified in-place replacement: the accepted source notebook
                # (or a previously installed executed copy) is upgraded to the executed
                # version. The original stays in Git and is also backed up before the copy.
                to_install.append(destination)
                notebook_replacements.append(destination)
                continue
            conflicts.append(destination)
            continue
        if target.exists() and not target.is_file():
            raise InstallError(f"Destination exists but is not a regular file: {destination}")
        to_install.append(destination)

    if conflicts and not force:
        raise InstallError(
            "Refusing to overwrite existing files with different content:\n  "
            + "\n  ".join(conflicts)
            + "\nRe-run with --force only if you intend to replace them."
        )
    return to_install + conflicts, identical, conflicts, notebook_replacements


def backup_notebook(repo_root: Path, destination: str) -> Path | None:
    """Copy an existing notebook into a timestamped backup before it is replaced."""
    target = repo_root / destination
    if not target.is_file():
        return None
    import time

    backup_dir = repo_root / NOTEBOOK_BACKUP_DIR
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    digest8 = sha256_file(target)[:8]
    backup = backup_dir / f"{Path(destination).stem}.{stamp}.{digest8}.ipynb"
    shutil.copyfile(target, backup)
    if sha256_file(backup) != sha256_file(target):
        raise InstallError(f"Notebook backup verification failed: {backup}")
    return backup


def copy_into_place(
    staged: dict[str, dict[str, Any]],
    destinations: list[str],
    repo_root: Path,
    notebook_replacements: list[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Copy staged files atomically (temp file + os.replace) into the repository."""
    copied: list[str] = []
    backups: dict[str, str] = {}
    for destination in destinations:
        record = staged[destination]
        target = repo_root / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        if notebook_replacements and destination in notebook_replacements:
            backup = backup_notebook(repo_root, destination)
            if backup is not None:
                backups[destination] = str(backup.relative_to(repo_root))
        temp = target.with_name(target.name + TEMP_SUFFIX)
        try:
            shutil.copyfile(record["staged_path"], temp)
            os.replace(temp, target)
        finally:
            if temp.exists():
                temp.unlink(missing_ok=True)
        copied.append(destination)
    return copied, backups


def verify_installed(
    staged: dict[str, dict[str, Any]],
    repo_root: Path,
    expectation: HandoffExpectation | None = None,
) -> dict[str, str]:
    """Re-hash every installed file and re-check the pinned model digests."""
    expectation = expectation or EXPECTED
    installed: dict[str, str] = {}
    for destination, record in sorted(staged.items()):
        target = repo_root / destination
        if not target.is_file():
            raise InstallError(f"Installed file is missing after copy: {destination}")
        actual = sha256_file(target)
        if actual != record["sha256"]:
            raise InstallError(f"Installed file does not match the staged copy: {destination}")
        installed[destination] = actual
    for destination, expected_hash in expectation.model_hashes.items():
        if installed.get(destination) != expected_hash:
            raise InstallError(f"Installed model hash check failed: {destination}")
    return installed


def validate_installed_reports(repo_root: Path) -> dict[str, Any]:
    """Structural check of the installed reports (never invents values)."""
    summary: dict[str, Any] = {}
    metrics_path = repo_root / "reports" / "images" / "metrics.json"
    charts_path = repo_root / "reports" / "images" / "charts.json"
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InstallError(f"Installed reports/images/metrics.json is not valid JSON: {exc}") from exc
    if not isinstance(metrics, dict) or metrics.get("task") != "images":
        raise InstallError("Installed metrics.json does not describe the images task.")
    model_ids = sorted(
        str(entry.get("id")) for entry in metrics.get("models", []) if isinstance(entry, dict)
    )
    if model_ids != ["hog_knn", "hog_svm", "mobilenetv2"]:
        raise InstallError(f"metrics.json model list is unexpected: {model_ids}")
    summary["test_count"] = metrics.get("test_count")
    summary["best_model_id"] = metrics.get("best_model_id")
    summary["models"] = model_ids
    try:
        charts = json.loads(charts_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InstallError(f"Installed reports/images/charts.json is not valid JSON: {exc}") from exc
    if not isinstance(charts, dict):
        raise InstallError("Installed charts.json must contain a JSON object.")
    missing_charts = [
        key
        for key in (
            "confusion_matrices",
            "class_distribution",
            "learning_curves",
            "tuning_comparison",
            "gallery",
            "prediction_examples",
        )
        if key not in charts
    ]
    if missing_charts:
        raise InstallError(f"Installed charts.json is missing: {', '.join(missing_charts)}")
    summary["chart_keys"] = sorted(charts)
    return summary


# ---------------------------------------------------------------------------
# 5. Listing + receipt
# ---------------------------------------------------------------------------


def list_archive(archive: Path, expectation: HandoffExpectation | None = None) -> int:
    """Print the archive contents and policy decision for each member (no extraction)."""
    expectation = expectation or EXPECTED
    size = archive.stat().st_size
    print(f"Archive : {archive}")
    print(f"Size    : {size} bytes (expected {expectation.size}, "
          f"{'MATCH' if size == expectation.size else 'MISMATCH'})")
    print(f"SHA-256 : {sha256_file(archive)}")
    print(f"Expected: {expectation.sha256}")
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        print(f"Entries : {len(infos)} (expected {expectation.member_count})")
        for info in infos:
            verdict = "<directory entry>" if info.filename.endswith("/") else ""
            if not verdict:
                try:
                    member = _check_member_name(info)
                    destination = _destination_for(member)
                    verdict = "metadata" if destination is None else destination
                except InstallError as exc:
                    verdict = f"REJECTED: {exc}"
            print(f"  {info.file_size:>12}  {info.filename:<60} -> {verdict}")
    return 0


def print_receipt(
    identity: dict[str, Any],
    source_commit: str,
    copied: list[str],
    identical: list[str],
    forced: list[str],
    installed: dict[str, str],
    report_summary: dict[str, Any],
    repo_root: Path,
    evidence: dict[str, Any] | None = None,
    backups: dict[str, str] | None = None,
) -> None:
    """Print a clear, copy-pasteable installation receipt."""
    evidence = evidence or {}
    print()
    print("=" * 78)
    print("A3 IMAGE ARTIFACT INSTALLATION RECEIPT")
    print("=" * 78)
    print(f"Repository        : {repo_root}")
    print(f"Archive           : {identity['path']}")
    print(f"Archive size      : {identity['size']} bytes")
    print(f"Archive SHA-256   : {identity['sha256']}")
    print(f"SOURCE_COMMIT.txt : {source_commit}")
    print(f"Needs re-training : no (saved checkpoints copied as-is)")
    print("-" * 78)
    if copied:
        print("Installed files:")
        for name in copied:
            print(f"  + {name}  ({installed[name][:16]}...)")
    else:
        print("Installed files   : none (everything was already in place)")
    if identical:
        print("Already identical (skipped):")
        for name in identical:
            print(f"  = {name}")
    if forced:
        print("Overwritten with --force:")
        for name in forced:
            print(f"  ! {name}")
    print("-" * 78)
    print("Verified model hashes:")
    for name in sorted(EXPECTED.model_hashes):
        print(f"  OK {name} {installed[name]}")
    checkpoints = evidence.get("checkpoints", {})
    if checkpoints:
        print("Verified checkpoint metadata:")
        for name, info in sorted(checkpoints.items()):
            print(f"  OK {name} -> {Path(info['model']).name} (fingerprint {info['fingerprint'][:12]}...)")
    manifest = evidence.get("report_manifest") or {}
    if manifest:
        print("Verified reports/images/artifact_sha256.json against pinned model digests.")
    notebook = evidence.get("notebook") or {}
    if notebook:
        print(
            f"Notebook          : {notebook.get('code_cells')} code cells executed, "
            f"source cells match the accepted notebook ({notebook.get('action')})"
        )
        if backups:
            for destination, backup in sorted(backups.items()):
                print(f"  original {destination} preserved at {backup}")
    print("-" * 78)
    print(f"Report test_count : {report_summary.get('test_count')}")
    print(f"Report best model : {report_summary.get('best_model_id')}")
    print(f"Report models     : {', '.join(report_summary.get('models', []))}")
    print(f"Chart keys        : {', '.join(report_summary.get('chart_keys', []))}")
    print("-" * 78)
    print("These numbers are owner-local Windows training evidence. They are")
    print("reported, not re-measured inside Arena, and are not a guarantee of")
    print("accuracy on new photographs.")
    print("Next: python scripts\\verify_install.py --strict")
    print("      python app.py   ->  http://127.0.0.1:5000/images")
    print("=" * 78)


# ---------------------------------------------------------------------------
# 6. Main entry point
# ---------------------------------------------------------------------------


def install(
    archive: Path,
    repo_root: Path = REPO_ROOT,
    force: bool = False,
    expectation: HandoffExpectation | None = None,
    dry_run: bool = False,
    replace_notebook: bool = False,
) -> dict[str, Any]:
    """Run the full verified installation and return a result summary."""
    expectation = expectation or EXPECTED
    identity = verify_archive_identity(archive, expectation)
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        plan, _metadata, _ = check_members(infos, expectation)
        source_commit = read_source_commit(archive, expectation)

    with tempfile.TemporaryDirectory(prefix="a3-handoff-stage-") as staging_name:
        staging = Path(staging_name)
        staged = stage_members(archive, plan, staging, expectation)
        evidence = validate_staged(staged, repo_root, expectation, replace_notebook)
        notebook_verdict = evidence["notebook"]
        to_install, identical, conflicts, notebook_replacements = plan_installation(
            staged, repo_root, force, expectation, notebook_verdict
        )
        if dry_run:
            print(
                f"Dry run: {len(to_install)} file(s) would be installed, "
                f"{len(identical)} identical, {len(notebook_replacements)} verified notebook "
                f"replacement(s)."
            )
            for name in to_install:
                marker = " (verified notebook replacement)" if name in notebook_replacements else ""
                print(f"  -> {name}{marker}")
            return {
                "dry_run": True,
                "to_install": to_install,
                "identical": identical,
                "notebook_replacements": notebook_replacements,
                "evidence": evidence,
            }
        copied, backups = copy_into_place(
            staged, to_install, repo_root, notebook_replacements
        )
        installed = verify_installed(staged, repo_root, expectation)

    report_summary = validate_installed_reports(repo_root)
    forced = [name for name in copied if name in conflicts]
    print_receipt(
        identity,
        source_commit,
        copied,
        identical,
        forced,
        installed,
        report_summary,
        repo_root,
        evidence,
        backups,
    )
    return {
        "receipt": {
            "archive": identity,
            "source_commit": source_commit,
            "copied": copied,
            "identical": identical,
            "installed": installed,
            "reports": report_summary,
            "evidence": evidence,
            "notebook_replacements": notebook_replacements,
            "backups": backups,
        }
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify and install the owner-verified A3 image-classification handoff ZIP "
            "without retraining."
        )
    )
    parser.add_argument("archive", help="Path to A3-Verified-Handoff.zip")
    parser.add_argument(
        "--repo-root",
        default=str(REPO_ROOT),
        help="Repository root to install into (default: this checkout).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing files that differ from the handoff (never silent).",
    )
    parser.add_argument(
        "--replace-notebook",
        action="store_true",
        help=(
            "Also replace notebooks/03_Image_Classification.ipynb if it was modified "
            "locally. Not needed for a clean checkout or a repeated install."
        ),
    )
    parser.add_argument(
        "--list",
        dest="list_only",
        action="store_true",
        help="Only list and audit archive members; install nothing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify everything and report what would be installed, without writing.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    archive = Path(args.archive).expanduser()
    repo_root = Path(args.repo_root).expanduser().resolve()
    try:
        if args.list_only:
            return list_archive(archive)
        install(
            archive,
            repo_root=repo_root,
            force=args.force,
            dry_run=args.dry_run,
            replace_notebook=args.replace_notebook,
        )
    except InstallError as exc:
        print(f"INSTALLATION REFUSED\n{exc}", file=sys.stderr)
        return 1
    except (zipfile.BadZipFile, OSError, UnicodeDecodeError) as exc:
        print(f"INSTALLATION REFUSED\n{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

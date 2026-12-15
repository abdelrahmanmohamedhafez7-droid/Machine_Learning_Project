"""Verify an installed ML Studio checkout (Windows-friendly, read-only).

Run from the repository root inside the virtual environment:

    python scripts\\verify_install.py

It checks, in order:

1. Python version (3.11 expected) and that the unified dependency set imports.
2. The two tabular datasets are present.
3. All six regression checkpoints load and produce a real prediction.
4. All six classification checkpoints load and report real probabilities.
5. The A2 artifact hash manifest still matches the committed files.
6. The tabular report files exist and are valid JSON with the expected schema.
7. Image-track readiness: the three A3 artifacts and their hashes, if the
   owner-local handoff has been installed with scripts/install_image_artifacts.py.

Nothing is written, trained or downloaded; the script only reads local files.
Exit code 0 means the tabular application is ready. The image track is reported
as READY or PENDING OWNER HANDOFF without failing the run, because the image
weights are owner-local artifacts that never ship in Git.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Allow `python scripts\verify_install.py` from any working directory.
sys.path.insert(0, str(ROOT))

FAILURES: list[str] = []
PENDING: list[str] = []


def ok(message: str) -> None:
    print(f"[ OK ] {message}")


def fail(message: str) -> None:
    FAILURES.append(message)
    print(f"[FAIL] {message}")


def pending(message: str) -> None:
    PENDING.append(message)
    print(f"[WAIT] {message}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_python() -> None:
    version = sys.version_info
    label = f"Python {version.major}.{version.minor}.{version.micro} ({sys.executable})"
    (ok if version[:2] == (3, 11) else fail)(label)


def check_dependencies() -> None:
    import importlib.metadata as metadata

    required = {
        "numpy": "1.26.4",
        "pandas": "2.2.3",
        "scikit-learn": "1.6.1",
        "scipy": "1.15.3",
        "joblib": "1.4.2",
        "matplotlib": "3.9.4",
        "seaborn": "0.13.2",
        "pytest": "8.4.2",
        "nbformat": "5.11.1",
        "ipykernel": "6.31.0",
        "nbconvert": "7.18.0",
        "nbclient": "0.10.2",
        "Pillow": "11.3.0",
        "scikit-image": "0.25.2",
        "Flask": "3.1.3",
        "Werkzeug": "3.1.9",
    }
    for package, expected in required.items():
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            fail(f"{package} is not installed (expected {expected}); run pip install -r requirements.txt")
            continue
        if installed == expected:
            ok(f"{package}=={installed}")
        else:
            fail(f"{package} is {installed}, requirements.txt pins {expected}")
    for heavy in ("tensorflow", "keras"):
        try:
            ok(f"{heavy}=={metadata.version(heavy)}")
        except metadata.PackageNotFoundError:
            pending(f"{heavy} is not installed; the image track cannot run without it")


def check_datasets() -> None:
    for relative, minimum_rows in (
        ("data/regression/auto_mpg.csv", 390),
        ("data/classification/penguins.csv", 340),
    ):
        path = ROOT / relative
        if not path.is_file():
            fail(f"dataset missing: {relative}")
            continue
        rows = sum(1 for _ in path.open(encoding="utf-8")) - 1
        (ok if rows >= minimum_rows else fail)(f"{relative} ({rows} data rows)")


def check_regression_models() -> None:
    from src import regression

    sample = {
        "cylinders": 4,
        "displacement": 97.0,
        "horsepower": 52.0,
        "weight": 2130.0,
        "acceleration": 24.6,
        "model_year": 82,
        "origin": 2,
    }
    for model_id in regression.MODEL_IDS:
        path = ROOT / "models" / "regression" / f"{model_id}.joblib"
        if not path.is_file():
            fail(f"regression checkpoint missing: {path.relative_to(ROOT)}")
            continue
        result = regression.predict(dict(sample), model_id)
        ok(f"regression/{model_id}: {result['prediction']:.2f} MPG from the saved pipeline")


def check_classification_models() -> None:
    from src import classification

    sample = {
        "bill_length_mm": 39.1,
        "bill_depth_mm": 18.7,
        "flipper_length_mm": 181.0,
        "body_mass_g": 3750.0,
    }
    for model_id in classification.MODEL_IDS:
        path = ROOT / "models" / "classification" / f"{model_id}.joblib"
        if not path.is_file():
            fail(f"classification checkpoint missing: {path.relative_to(ROOT)}")
            continue
        result = classification.predict(dict(sample), model_id)
        top = max(result["probabilities"].items(), key=lambda item: item[1])
        ok(
            f"classification/{model_id}: {result['prediction']} "
            f"(p={top[1]:.3f} for {top[0]})"
        )


def check_artifact_manifest() -> None:
    manifest_path = ROOT / "reports" / "classification" / "artifact_hashes.json"
    if not manifest_path.is_file():
        fail("reports/classification/artifact_hashes.json is missing")
        return
    artifacts = json.loads(manifest_path.read_text(encoding="utf-8"))["artifacts"]
    checked = 0
    for relative, expected in artifacts.items():
        path = ROOT / relative
        if not path.is_file():
            fail(f"manifest path missing: {relative}")
            continue
        if sha256(path) != expected:
            fail(f"hash mismatch for {relative}")
            continue
        checked += 1
    ok(f"A2 artifact manifest verified: {checked}/{len(artifacts)} files unchanged")


def check_reports() -> None:
    expected = {
        "reports/regression/metrics.json": "regression",
        "reports/regression/charts.json": None,
        "reports/classification/metrics.json": "classification",
        "reports/classification/charts.json": None,
    }
    for relative, task in expected.items():
        path = ROOT / relative
        if not path.is_file():
            fail(f"report missing: {relative}")
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            fail(f"report is not valid JSON: {relative} ({exc})")
            continue
        if task is not None and data.get("task") != task:
            fail(f"{relative} does not describe the {task} task")
            continue
        if task is not None:
            ok(
                f"{relative}: best={data.get('best_model_id')} "
                f"test_count={data.get('test_count')}"
            )
        else:
            ok(f"{relative}: {len(data)} chart groups")


def check_image_track() -> None:
    expected_hashes = {
        "hog_knn.joblib": "53850ba4c82970125f9a7f6655c28cec938a783ebb1759b0ba56e2b5fbc25e87",
        "hog_svm.joblib": "664677f9fafcf5b0edd4229d7bd6c190ed8d32aef95a4239e706c5d99811b18a",
        "mobilenetv2.keras": "e0e7611a6010a54867e12018386ccf4076dc0ec4a4eea6d953415674837e7016",
    }
    models_dir = ROOT / "models" / "images"
    present = {name: (models_dir / name) for name in expected_hashes}
    if not any(path.is_file() for path in present.values()):
        pending(
            "A3 image artifacts are not installed yet; run "
            "python scripts\\install_image_artifacts.py A3-Verified-Handoff.zip"
        )
        return

    for name, expected in expected_hashes.items():
        path = present[name]
        if not path.is_file():
            pending(f"image artifact {name} is not installed")
            continue
        actual = sha256(path)
        if actual == expected:
            ok(f"image artifact {name} matches the owner-verified SHA-256")
        else:
            fail(f"image artifact {name} hash mismatch (found {actual})")

    for report in ("metrics.json", "charts.json"):
        path = ROOT / "reports" / "images" / report
        if path.is_file():
            ok(f"image report present: reports/images/{report}")
        else:
            pending(f"image report missing: reports/images/{report}")

    notebook = ROOT / "notebooks" / "03_Image_Classification.ipynb"
    (ok if notebook.is_file() else pending)(
        "executed image notebook present" if notebook.is_file() else "executed image notebook missing"
    )


def main() -> int:
    print("ML Studio — installation verification")
    print(f"Repository: {ROOT}")
    print("-" * 70)
    print("Environment")
    check_python()
    check_dependencies()
    print("-" * 70)
    print("Datasets")
    check_datasets()
    print("-" * 70)
    print("Regression models and reports")
    check_regression_models()
    print("-" * 70)
    print("Classification models and reports")
    check_classification_models()
    check_artifact_manifest()
    print("-" * 70)
    print("Report artifacts")
    check_reports()
    print("-" * 70)
    print("Image track (owner-local handoff)")
    check_image_track()
    print("-" * 70)
    if PENDING:
        print("Pending (not counted as failures):")
        for item in PENDING:
            print(f"  - {item}")
    if FAILURES:
        print(f"VERIFICATION FAILED: {len(FAILURES)} problem(s)")
        return 1
    print("VERIFICATION PASSED: tabular application is ready to run.")
    print("Start it with:  python app.py   ->  http://127.0.0.1:5000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

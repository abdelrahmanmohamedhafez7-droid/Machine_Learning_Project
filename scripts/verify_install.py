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
7. Image-track readiness: the three A3 model artifacts and their pinned hashes,
   their three checkpoint metadata files, the required image reports
   (metrics/charts/dataset/evaluation/gallery.png/artifact_sha256.json) and the
   executed image notebook (15 executed code cells, source cells unchanged).

Nothing is written, trained or downloaded; the script only reads local files.

Exit codes:
  0  the tabular application is ready, and (in --strict mode) the complete
     fifteen-model picture is ready too.
  1  something required by the current mode is missing, invalid or changed.

Without --strict a clean checkout with no A3 artifacts still passes, which is
the correct state for preparation. With --strict the owner-local acceptance run
fails unless all fifteen models and the executed notebook are installed and
verified.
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


IMAGE_MODEL_HASHES = {
    "hog_knn.joblib": "53850ba4c82970125f9a7f6655c28cec938a783ebb1759b0ba56e2b5fbc25e87",
    "hog_svm.joblib": "664677f9fafcf5b0edd4229d7bd6c190ed8d32aef95a4239e706c5d99811b18a",
    "mobilenetv2.keras": "e0e7611a6010a54867e12018386ccf4076dc0ec4a4eea6d953415674837e7016",
}
IMAGE_CHECKPOINTS = {
    "hog_knn.checkpoint.json": "hog_knn.joblib",
    "hog_svm.checkpoint.json": "hog_svm.joblib",
    "mobilenetv2.checkpoint.json": "mobilenetv2.keras",
}
IMAGE_REPORTS = ("metrics.json", "charts.json", "dataset.json", "evaluation.json")
IMAGE_CHART_KEYS = (
    "confusion_matrices",
    "class_distribution",
    "learning_curves",
    "tuning_comparison",
    "gallery",
    "prediction_examples",
)
IMAGE_NOTEBOOK = Path("notebooks") / "03_Image_Classification.ipynb"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _load_handoff_module():
    """Import the installer so verification reuses exactly its pinned identities."""
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import install_image_artifacts

    return install_image_artifacts


def _check_image_models(handoff) -> bool:
    models_dir = ROOT / "models" / "images"
    complete = True
    for name, expected in IMAGE_MODEL_HASHES.items():
        path = models_dir / name
        if not path.is_file():
            pending(f"image model missing: models/images/{name} (install the A3 handoff ZIP)")
            complete = False
            continue
        actual = sha256(path)
        if actual == expected:
            ok(f"image model {name} matches the owner-verified SHA-256")
        else:
            fail(f"image model {name} hash mismatch (found {actual})")
            complete = False
    return complete


def _check_image_checkpoints(handoff) -> bool:
    models_dir = ROOT / "models" / "images"
    complete = True
    for checkpoint, model in IMAGE_CHECKPOINTS.items():
        path = models_dir / checkpoint
        model_path = models_dir / model
        if not path.is_file():
            pending(f"image checkpoint missing: models/images/{checkpoint}")
            complete = False
            continue
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            fail(f"{checkpoint} is not valid JSON ({exc})")
            complete = False
            continue
        if not isinstance(metadata, dict):
            fail(f"{checkpoint} must contain a JSON object")
            complete = False
            continue
        if model_path.is_file() and metadata.get("sha256") != sha256(model_path):
            fail(f"{checkpoint} does not match the digest of {model}")
            complete = False
            continue
        if not isinstance(metadata.get("fingerprint"), str) or not metadata["fingerprint"].strip():
            fail(f"{checkpoint} has no checkpoint fingerprint")
            complete = False
            continue
        if model.endswith(".keras"):
            if not isinstance(metadata.get("learning_curves"), list):
                fail(f"{checkpoint} has no learning_curves")
                complete = False
                continue
        else:
            if not isinstance(metadata.get("tuning"), list) or not metadata["tuning"]:
                fail(f"{checkpoint} has no tuning results")
                complete = False
                continue
            if not isinstance(metadata.get("best_parameters"), dict):
                fail(f"{checkpoint} has no best_parameters")
                complete = False
                continue
        ok(f"checkpoint {checkpoint} matches {model} and carries the expected metadata")
    return complete


def _check_image_reports(handoff) -> bool:
    reports_dir = ROOT / "reports" / "images"
    complete = True
    for name in IMAGE_REPORTS:
        path = reports_dir / name
        if not path.is_file():
            pending(f"image report missing: reports/images/{name}")
            complete = False
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            fail(f"reports/images/{name} is not valid JSON ({exc})")
            complete = False
            continue
        if name == "metrics.json":
            if not isinstance(data, dict) or data.get("task") != "images":
                fail("reports/images/metrics.json does not describe the images task")
                complete = False
                continue
            ids = sorted(
                str(entry.get("id")) for entry in data.get("models", []) if isinstance(entry, dict)
            )
            if ids != ["hog_knn", "hog_svm", "mobilenetv2"]:
                fail(f"reports/images/metrics.json model list is unexpected: {ids}")
                complete = False
                continue
            ok(
                "reports/images/metrics.json: best={} test_count={} "
                "(owner-local held-out evaluation)".format(
                    data.get("best_model_id"), data.get("test_count")
                )
            )
        elif name == "charts.json":
            if not isinstance(data, dict):
                fail("reports/images/charts.json must contain a JSON object")
                complete = False
                continue
            missing = [key for key in IMAGE_CHART_KEYS if key not in data]
            if missing:
                fail(f"reports/images/charts.json is missing: {', '.join(missing)}")
                complete = False
                continue
            curve = (data.get("learning_curves") or {}).get("mobilenetv2") or []
            if curve and not {"epoch", "train_accuracy", "val_accuracy"} <= set(curve[0]):
                fail("reports/images/charts.json learning curves lack the expected fields")
                complete = False
                continue
            ok(f"reports/images/charts.json: {len(data)} chart groups, {len(curve)} MobileNetV2 epochs")
        else:
            ok(f"reports/images/{name}: valid JSON")

    gallery = reports_dir / "gallery.png"
    if not gallery.is_file():
        pending("image report missing: reports/images/gallery.png")
        complete = False
    elif gallery.open("rb").read(8) != PNG_MAGIC:
        fail("reports/images/gallery.png is not a valid PNG image")
        complete = False
    else:
        ok("reports/images/gallery.png: valid PNG")

    manifest_path = reports_dir / "artifact_sha256.json"
    if not manifest_path.is_file():
        pending("image manifest missing: reports/images/artifact_sha256.json")
        complete = False
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            fail(f"reports/images/artifact_sha256.json is not valid JSON ({exc})")
            complete = False
        else:
            if manifest == IMAGE_MODEL_HASHES:
                ok("reports/images/artifact_sha256.json matches the three pinned model digests")
            else:
                fail("reports/images/artifact_sha256.json disagrees with the pinned model digests")
                complete = False
    return complete


def _check_image_notebook(handoff) -> bool:
    path = ROOT / IMAGE_NOTEBOOK
    if not path.is_file():
        pending(f"image notebook missing: {IMAGE_NOTEBOOK.as_posix()}")
        return False
    try:
        notebook = handoff.load_notebook(path)
    except handoff.InstallError as exc:
        fail(str(exc))
        return False
    code_cells = handoff.notebook_code_cells(notebook)
    if len(code_cells) != handoff.ACCEPTED_NOTEBOOK_CODE_CELLS:
        pending(
            f"{IMAGE_NOTEBOOK.as_posix()} has {len(code_cells)} code cells; the executed "
            f"handoff notebook has {handoff.ACCEPTED_NOTEBOOK_CODE_CELLS}"
        )
        return False
    if handoff.notebook_signature(notebook) != handoff.ACCEPTED_SOURCE_NOTEBOOK_SIGNATURE:
        fail(f"{IMAGE_NOTEBOOK.as_posix()} code differs from the accepted source notebook")
        return False
    try:
        details = handoff.validate_executed_notebook(notebook, handoff.EXPECTED.notebook)
    except handoff.InstallError as exc:
        pending(f"executed image notebook not verified: {exc}")
        return False
    ok(
        "executed image notebook verified: "
        f"{details['code_cells']} code cells executed, source cells unchanged"
    )
    return True


def check_image_track(strict: bool = False) -> bool:
    """Verify the owner-local image handoff; returns True when it is fully ready."""
    models_dir = ROOT / "models" / "images"
    reports_dir = ROOT / "reports" / "images"
    if not any(models_dir.glob("*.joblib")) and not any(models_dir.glob("*.keras")):
        if strict:
            fail(
                "STRICT MODE: the owner-local A3 image artifacts are not installed. "
                "Run: python scripts\\install_image_artifacts.py <A3-Verified-Handoff.zip>"
            )
        else:
            pending(
                "A3 image artifacts are not installed yet; run "
                "python scripts\\install_image_artifacts.py <A3-Verified-Handoff.zip>"
            )
        pending("image reports and the executed notebook arrive with the same handoff ZIP")
        return False

    handoff = _load_handoff_module()
    models_ok = _check_image_models(handoff)
    checkpoints_ok = _check_image_checkpoints(handoff)
    reports_ok = _check_image_reports(handoff)
    notebook_ok = _check_image_notebook(handoff)
    ready = models_ok and checkpoints_ok and reports_ok and notebook_ok
    if ready:
        ok("image track ready: three verified models, reports and the executed notebook")
    elif strict:
        fail("STRICT MODE: the image handoff is installed but incomplete or invalid (see above)")
    else:
        pending("image handoff installed but not fully verified yet (see above)")
    return ready


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Verify an installed ML Studio checkout. Use --strict for the owner-local "
            "acceptance run, which requires all fifteen models and the executed notebook."
        )
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail unless the verified A3 image handoff is installed and fully valid.",
    )
    args = parser.parse_args(argv)

    print("ML Studio — installation verification")
    print(f"Repository: {ROOT}")
    print(f"Mode      : {'STRICT owner-local acceptance' if args.strict else 'preparation (image track optional)'}")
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
    image_ready = check_image_track(args.strict)
    print("-" * 70)
    models_ready = 12 + (3 if image_ready else 0)
    print(f"Models ready      : {models_ready}/15")
    if PENDING:
        print("Pending (not counted as failures in preparation mode):")
        for item in PENDING:
            print(f"  - {item}")
    if FAILURES:
        print(f"VERIFICATION FAILED: {len(FAILURES)} problem(s)")
        return 1
    if args.strict and models_ready != 15:
        print("STRICT MODE: not all fifteen models are installed and verified.")
        return 1
    print("VERIFICATION PASSED: the application is ready to run.")
    print("Start it with:  python app.py   ->  http://127.0.0.1:5000")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

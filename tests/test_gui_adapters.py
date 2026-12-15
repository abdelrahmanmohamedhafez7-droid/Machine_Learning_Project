"""GUI adapter tests for the A5-R3 corrections.

Two independent states are covered:

* **Clean checkout (STATE_A)** - no ``reports/images`` artifacts: the Oxford explorer must
  report an honest pending state and must not invent counts.
* **Installed artifacts (STATE_B-shaped)** - a source-faithful A3 fixture in a temporary
  repository whose JSON schemas are copied from ``src/image_classification.py``
  (``dataset.json`` / ``charts.json`` / ``metrics.json``). Nothing here is an owner
  artifact, and no real model, image dataset or training run is used.

The JavaScript adapter checks execute the real ``static/js`` modules in Node.js against the
committed A1/A2 reports and the same A3-shaped fixture, so a regression in the tuning or
explorer adapters fails the suite instead of only showing up in a browser.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from app import create_app

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Source-faithful A3 fixtures (schema copied from src/image_classification.py)
# ---------------------------------------------------------------------------

RETAINED = {"train": 2941, "validation": 736, "test": 3668}
OFFICIAL = {"trainval": 3680, "test": 3669}
EXCLUSIONS = [
    {"name": "Abyssinian_9", "partition": "trainval", "reason": "duplicate pixels", "detail": "same pixels"},
    {"name": "Bengal_12", "partition": "trainval", "reason": "duplicate pixels", "detail": "same pixels"},
    {"name": "beagle_777", "partition": "trainval", "reason": "invalid image", "detail": "bad header"},
    {"name": "chihuahua_999", "partition": "test", "reason": "duplicate pixels", "detail": "same pixels"},
]
BREEDS = {"train": {"1": 60, "2": 61}, "validation": {"1": 15, "2": 15}, "test": {"1": 75, "2": 75}}
CLASSES = {
    "train": {"Cat": 1470, "Dog": 1471},
    "validation": {"Cat": 368, "Dog": 368},
    "test": {"Cat": 1834, "Dog": 1834},
}
DIMENSIONS = {
    "train": {"width_min": 128, "width_median": 448.0, "width_max": 1024,
              "height_min": 120, "height_median": 400.0, "height_max": 900},
    "validation": {"width_min": 130, "width_median": 450.0, "width_max": 1000,
                   "height_min": 122, "height_median": 402.0, "height_max": 880},
    "test": {"width_min": 129, "width_median": 449.0, "width_max": 1010,
             "height_min": 121, "height_median": 401.0, "height_max": 890},
}

DEMO_IMAGE_NAMES = (
    "Abyssinian_1",
    "beagle_2",
    "Abyssinian_3",
    "beagle_9",
    "beagle_10",
    "Abyssinian_11",
    "beagle_12",
)


def _jpeg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), (120, 40, 200)).save(buffer, format="JPEG")
    path.write_bytes(buffer.getvalue())


def a3_dataset() -> dict:
    return {
        "official_annotation_counts": dict(OFFICIAL),
        "retained_counts": dict(RETAINED),
        "class_distribution": {k: dict(v) for k, v in CLASSES.items()},
        "breed_distribution": {k: dict(v) for k, v in BREEDS.items()},
        "dimensions": {k: dict(v) for k, v in DIMENSIONS.items()},
        "exclusions": [dict(item) for item in EXCLUSIONS],
        "splits": [],
        "run_fingerprint": "fixture",
    }


def a3_charts() -> dict:
    return {
        "confusion_matrices": {
            "hog_knn": {"labels": ["Cat", "Dog"], "matrix": [[1780, 54], [60, 1774]]},
            "hog_svm": {"labels": ["Cat", "Dog"], "matrix": [[1800, 34], [40, 1794]]},
            "mobilenetv2": {"labels": ["Cat", "Dog"], "matrix": [[1820, 14], [18, 1816]]},
        },
        "class_distribution": dict(CLASSES["train"]),
        "breed_distribution": {k: dict(v) for k, v in BREEDS.items()},
        "image_dimension_statistics": {k: dict(v) for k, v in DIMENSIONS.items()},
        "learning_curves": {
            "mobilenetv2": [
                {"epoch": i + 1, "train_accuracy": 0.86 + 0.01 * i, "val_accuracy": 0.85 + 0.011 * i,
                 "train_loss": 0.32 - 0.01 * i, "val_loss": 0.35 - 0.012 * i}
                for i in range(11)
            ]
        },
        "tuning_comparison": {
            "hog_knn": [
                {"parameters": {"kneighborsclassifier__n_neighbors": 3}, "mean_cv_f1_macro": 0.9176, "std_cv_f1_macro": 0.0121},
                {"parameters": {"kneighborsclassifier__n_neighbors": 5}, "mean_cv_f1_macro": 0.9345, "std_cv_f1_macro": 0.0098},
            ],
            "hog_svm": [
                {"parameters": {"svc__C": 1.0, "svc__kernel": "rbf"}, "mean_cv_f1_macro": 0.9501, "std_cv_f1_macro": 0.0071},
            ],
        },
        # Windows-produced reports contain backslashes; the API must normalise them.
        "gallery": [
            {"name": "Abyssinian_1.jpg", "image_path": "data\\images\\extracted\\images\\Abyssinian_1.jpg",
             "label": "Cat", "breed_id": 1, "partition": "train"},
            {"name": "beagle_2.jpg", "image_path": "data/images/extracted/images/beagle_2.jpg",
             "label": "Dog", "breed_id": 2, "partition": "train"},
        ],
        "prediction_examples": {
            "hog_knn": {
                "correct": [{"name": "Abyssinian_3.jpg", "image_path": "data/images/extracted/images/Abyssinian_3.jpg",
                             "truth": "Cat", "prediction": "Cat", "correct": True}],
                "incorrect": [{"name": "beagle_9.jpg", "image_path": "data/images/extracted/images/beagle_9.jpg",
                               "truth": "Cat", "prediction": "Dog", "correct": False}],
            },
            "hog_svm": {
                "correct": [{"name": "beagle_10.jpg", "image_path": "data/images/extracted/images/beagle_10.jpg",
                             "truth": "Dog", "prediction": "Dog", "correct": True}],
                "incorrect": [{"name": "Abyssinian_11.jpg", "image_path": "data/images/extracted/images/Abyssinian_11.jpg",
                               "truth": "Dog", "prediction": "Cat", "correct": False}],
            },
            "mobilenetv2": {
                "correct": [{"name": "beagle_12.jpg", "image_path": "data/images/extracted/images/beagle_12.jpg",
                             "truth": "Dog", "prediction": "Dog", "correct": True}],
                "incorrect": [],
            },
        },
    }


def a3_metrics() -> dict:
    return {
        "task": "images",
        "test_count": 3668,
        "best_model_id": "mobilenetv2",
        "selection_basis": "maximum validation macro F1; ties follow model order",
        "models": [
            {"id": "hog_knn", "name": "HOG + KNN", "metrics": {"accuracy": 0.9689, "f1_macro": 0.9689}},
            {"id": "hog_svm", "name": "HOG + SVM", "metrics": {"accuracy": 0.9798, "f1_macro": 0.9798}},
            {"id": "mobilenetv2", "name": "MobileNetV2", "metrics": {"accuracy": 0.9913, "f1_macro": 0.9913}},
        ],
    }


@pytest.fixture()
def installed_root(tmp_path: Path) -> Path:
    """Temporary repository holding source-faithful A3 reports and gallery images."""
    reports = tmp_path / "reports" / "images"
    reports.mkdir(parents=True)
    (reports / "dataset.json").write_text(json.dumps(a3_dataset()), encoding="utf-8")
    (reports / "charts.json").write_text(json.dumps(a3_charts()), encoding="utf-8")
    (reports / "metrics.json").write_text(json.dumps(a3_metrics()), encoding="utf-8")
    for name in DEMO_IMAGE_NAMES:
        _jpeg(tmp_path / "data" / "images" / "extracted" / "images" / f"{name}.jpg")
    return tmp_path


@pytest.fixture()
def installed_client(installed_root: Path):
    app = create_app({"TESTING": True, "ML_STUDIO_ROOT": installed_root})
    with app.test_client() as client:
        yield client


def _payload(client) -> dict:
    response = client.get("/api/dataset/images")
    assert response.status_code == 200
    return response.get_json()


# ---------------------------------------------------------------------------
# STATE_B-shaped: the explorer consumes the real A3 report schema
# ---------------------------------------------------------------------------


def test_dataset_explorer_reports_real_split_totals_and_exclusions(installed_client):
    data = _payload(installed_client)
    summary = data["dataset_summary"]

    assert data["ready"] is True
    assert summary["ready"] is True
    assert [split["label"] for split in summary["splits"]] == ["Training", "Validation", "Testing"]
    assert [split["retained"] for split in summary["splits"]] == [2941, 736, 3668]
    assert summary["total_retained"] == 7345
    assert summary["exclusion_count"] == 4
    assert summary["exclusions_by_reason"] == {"duplicate pixels": 3, "invalid image": 1}
    # Official annotation counts keep their own partition names (trainval/test).
    assert summary["official_annotation_counts"] == OFFICIAL
    assert data["total_images"] == 7345
    assert data["split_counts"] == {"Training": 2941, "Validation": 736, "Testing": 3668}


def test_dataset_explorer_exposes_per_split_class_and_breed_counts(installed_client):
    data = _payload(installed_client)

    assert data["class_distribution_by_split"] == CLASSES
    assert data["breed_distribution_by_split"] == BREEDS
    # The Cat/Dog chart in charts.json is the training split; the API says so explicitly.
    assert data["class_counts"] == CLASSES["train"]
    assert data["breed_counts"] == BREEDS["train"]
    assert data["image_dimensions"] == DIMENSIONS


def test_dataset_explorer_serves_windows_and_posix_gallery_paths(installed_client):
    data = _payload(installed_client)
    urls = [item["url"] for item in data["items"]]

    assert urls[0] == "/api/image-asset/data/images/extracted/images/Abyssinian_1.jpg"
    assert urls[1] == "/api/image-asset/data/images/extracted/images/beagle_2.jpg"
    assert {item["split"] for item in data["items"]} == {"train"}
    for url in urls:
        response = installed_client.get(url)
        assert response.status_code == 200
        assert response.mimetype == "image/jpeg"


def test_dataset_explorer_exposes_prediction_examples_per_model(installed_client):
    data = _payload(installed_client)

    assert [model["id"] for model in data["example_models"]] == ["hog_knn", "hog_svm", "mobilenetv2"]
    # metrics.json best_model_id wins as the default example model.
    assert data["example_default_model"] == "mobilenetv2"
    assert data["correct_examples"][0]["label"] == "Dog"
    assert data["correct_examples"][0]["predicted_label"] == "Dog"
    hog_knn = next(model for model in data["example_models"] if model["id"] == "hog_knn")
    assert hog_knn["incorrect"][0]["label"] == "Cat"
    assert hog_knn["incorrect"][0]["predicted_label"] == "Dog"
    assert installed_client.get(hog_knn["incorrect"][0]["url"]).status_code == 200


def test_image_asset_route_rejects_paths_outside_dataset_directories(installed_client):
    assert installed_client.get("/api/image-asset/data/images/../../app.py").status_code in {403, 404}
    assert installed_client.get("/api/image-asset/reports/regression/metrics.json").status_code in {403, 404}
    assert installed_client.get("/api/image-asset/data/images/extracted/images/missing.jpg").status_code == 404


def test_image_charts_payload_keeps_confusion_matrices_curves_and_candidates(installed_client):
    charts = installed_client.get("/api/charts/images").get_json()

    assert charts["ready"] is True
    assert set(charts["charts"]["confusion_matrices"]) == {"hog_knn", "hog_svm", "mobilenetv2"}
    curves = charts["charts"]["learning_curves"]["mobilenetv2"]
    assert [record["epoch"] for record in curves] == list(range(1, 12))
    candidates = charts["charts"]["tuning_comparison"]
    assert set(candidates) == {"hog_knn", "hog_svm"}
    assert {"parameters", "mean_cv_f1_macro", "std_cv_f1_macro"} <= set(candidates["hog_svm"][0])


# ---------------------------------------------------------------------------
# STATE_A: clean checkout stays honest about the missing artifacts
# ---------------------------------------------------------------------------


def test_dataset_explorer_pending_state_has_no_fabricated_statistics(tmp_path: Path):
    app = create_app({"TESTING": True, "ML_STUDIO_ROOT": tmp_path})
    with app.test_client() as client:
        data = _payload(client)

    assert data["ready"] is False
    assert data["total_images"] is None
    assert data["items"] == []
    assert data["split_counts"] is None
    assert data["class_distribution_by_split"] == {}
    assert data["breed_distribution_by_split"] == {}
    assert data["example_models"] == []
    summary = data["dataset_summary"]
    assert summary["ready"] is False
    assert summary["splits"] == []
    assert summary["total_retained"] is None
    assert summary["exclusion_count"] is None
    assert "dataset.json" in summary["message"]


def test_real_checkout_explorer_matches_its_artifact_state():
    """The live repository is never in a half-claimed state: either data or an honest pending."""
    app = create_app({"TESTING": True, "ML_STUDIO_ROOT": ROOT})
    with app.test_client() as client:
        data = _payload(client)

    has_reports = (ROOT / "reports" / "images" / "dataset.json").is_file()
    assert data["ready"] is has_reports
    if not has_reports:
        assert data["total_images"] is None
        assert data["dataset_summary"]["retained_counts"] == {}


# ---------------------------------------------------------------------------
# CP06 usability: grouping defaults and readable histogram labels
# ---------------------------------------------------------------------------


def test_dataset_grouping_defaults_avoid_high_cardinality_columns():
    app = create_app({"TESTING": True, "ML_STUDIO_ROOT": ROOT})
    with app.test_client() as client:
        regression = client.get("/api/dataset/regression").get_json()
        classification = client.get("/api/dataset/classification").get_json()

    assert regression["distribution_columns"][0] == "origin"
    assert "car_name" not in regression["distribution_columns"]
    assert {"origin", "cylinders"} <= set(regression["distribution_columns"])
    assert classification["distribution_columns"][0] == "species"
    assert {"species", "island"} <= set(classification["distribution_columns"])


def test_histogram_bin_labels_use_readable_decimals():
    app = create_app({"TESTING": True, "ML_STUDIO_ROOT": ROOT})
    with app.test_client() as client:
        payload = client.get("/api/dataset/regression?feature=acceleration&bins=8").get_json()

    labels = payload["histogram"]["labels"]
    assert labels
    for label in labels:
        low, high = label.split("\u2013")
        for edge in (low, high):
            decimals = len(edge.partition(".")[2])
            assert decimals <= 2, f"unreadable bin edge: {label}"
            assert len(edge.replace("-", "").replace(".", "")) <= 7, f"authoritative bin edge: {label}"


# ---------------------------------------------------------------------------
# JavaScript adapter checks (Node.js) against the real A1/A2 reports
# ---------------------------------------------------------------------------


def _node() -> str:
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node is not installed in this environment")
    return node_bin


def _run_node(script: str) -> str:
    result = subprocess.run([_node(), "-e", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"Node adapter check failed:\n{result.stdout}\n{result.stderr}"
    return result.stdout


def test_js_tuning_adapters_consume_the_real_a1_and_a2_schemas(tmp_path: Path):
    """A1 (flat training-CV records) and A2 (per-model record map) must both render."""
    script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const ctx = { window: {}, console };
vm.createContext(ctx);
vm.runInContext(fs.readFileSync("static/js/pages/comparison.js", "utf8"), ctx);
const A = ctx.window.MLStudioAdapters;

// ---- A1: charts.json tuning_comparison is a list of flat before_/after_ records
const rm = JSON.parse(fs.readFileSync("reports/regression/metrics.json", "utf8"));
const rc = JSON.parse(fs.readFileSync("reports/regression/charts.json", "utf8"));
const enabledReg = new Set(rm.models.map((m) => m.id));

const ram = rm.models.map((m) => ({ ...m })); // plain objects from this realm
const a1 = A.extractComparableTuning(rc, ram, "rmse", rm, enabledReg);
assert.strictEqual(a1.status, "comparable");
assert.strictEqual(a1.partitionKey, "cv");
assert.strictEqual(a1.rows.length, 6);
assert.ok(a1.partitionLabel.toLowerCase().includes("training"));
assert.ok(a1.protocolLabel.includes("5-fold cross-validation"));
assert.ok(a1.protocolLabel.includes("42"));

// Genuine values: exactly the training-CV scores, never the held-out test scores.
const svr = rm.models.find((m) => m.id === "svr");
const svrRow = a1.rows.find((r) => r.id === "svr");
assert.strictEqual(svrRow.before, svr.baseline_cv_metrics.rmse);
assert.strictEqual(svrRow.after, svr.cv_metrics.rmse);
assert.notStrictEqual(svrRow.after, svr.metrics.rmse);

// Every declared metric resolves for A1.
for (const metric of ["mae", "mse", "rmse", "r2"]) {
  const res = A.extractComparableTuning(rc, rm.models, metric, rm, enabledReg);
  assert.strictEqual(res.status, "comparable", `A1 ${metric}`);
  assert.strictEqual(res.rows.length, 6, `A1 ${metric} rows`);
}

// A chart value that disagrees with metrics.json CV scores is not relabelled as training CV.
const tampered = JSON.parse(JSON.stringify(rc));
tampered.tuning_comparison[0].after_rmse = svr.metrics.rmse; // a test score in a CV slot
const rejected = A.extractComparableTuning(tampered, rm.models, "rmse", rm, enabledReg);
assert.ok(rejected.status === "incompatible" || rejected.rows.length < 6);

// ---- A2: charts.json tuning_comparison is an object keyed by model id
const cm = JSON.parse(fs.readFileSync("reports/classification/metrics.json", "utf8"));
const cc = JSON.parse(fs.readFileSync("reports/classification/charts.json", "utf8"));
const enabledCls = new Set(cm.models.map((m) => m.id));

for (const metric of ["accuracy", "precision_macro", "recall_macro", "f1_macro"]) {
  const res = A.extractComparableTuning(cc, cm.models, metric, cm, enabledCls);
  assert.strictEqual(res.status, "comparable", `A2 ${metric}`);
  assert.strictEqual(res.partitionKey, "train", `A2 ${metric} partition`);
  assert.strictEqual(res.rows.length, 6, `A2 ${metric} rows`);
  const logistic = res.rows.find((r) => r.id === "logistic");
  assert.strictEqual(logistic.before, cc.tuning_comparison.logistic.before[metric]);
  assert.strictEqual(logistic.after, cc.tuning_comparison.logistic.after[metric]);
  assert.strictEqual(res.protocolLabel, "stratified 5-fold cross-validation");
}

// Model names (not raw ids) label the A2 bars.
const named = A.extractComparableTuning(cc, cm.models, "f1_macro", cm, enabledCls);
assert.strictEqual(
  JSON.stringify(named.rows.map((r) => r.label).slice(0, 2)),
  JSON.stringify(["Logistic Regression", "K-Nearest Neighbors"])
);

// The CV-vs-test guard still suppresses a chart that mixes partitions.
const mixed = A.extractComparableTuning(
  { tuning_comparison: [{ id: "svr", before: { rmse: 2.7 }, after: { rmse: 1.9 }, before_partition: "training CV", after_partition: "test" }] },
  [], "rmse", { partition: "test" }, new Set(["svr"])
);
assert.strictEqual(mixed.status, "incompatible");

// ---- A3: tuning_comparison maps model ids to candidate records (no baseline)
const a3 = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
const a3Adapter = A.extractComparableTuning(
  a3, [], "f1_macro", {}, new Set(["hog_knn", "hog_svm", "mobilenetv2"])
);
assert.strictEqual(a3Adapter.status, "candidates");
assert.strictEqual(a3Adapter.rows.length, 3);
assert.strictEqual(a3Adapter.rows[0].score, 0.9501); // sorted, highest first
assert.strictEqual(a3Adapter.rows[0].modelLabel, "hog_svm");
assert.ok(a3Adapter.protocolLabel.toLowerCase().includes("cv"));
assert.strictEqual(a3Adapter.partitionLabel, "Training CV");
assert.ok(!("before" in a3Adapter.rows[0]), "candidate rows must not invent a baseline");

const wrongMetric = A.extractComparableTuning(a3, [], "accuracy", {}, new Set(["hog_knn"]));
assert.strictEqual(wrongMetric.status, "candidates_unavailable");

console.log("JS_TUNING_ADAPTERS_OK");
"""
    charts_path = tmp_path / "a3_charts.json"
    charts_path.write_text(json.dumps({"tuning_comparison": a3_charts()["tuning_comparison"]}), encoding="utf-8")
    script = script.replace('process.argv[1]', json.dumps(str(charts_path)))
    output = _run_node(script)
    assert "JS_TUNING_ADAPTERS_OK" in output


def test_js_explorer_adapters_scope_owner_dataset_counts():
    script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const ctx = {
  window: {
    MLStudio: { toFiniteNumber: (v) => (v === null || v === undefined || v === "" ? null : Number(v)) },
    MLCharts: {},
  },
  console,
};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync("static/js/pages/explorer.js", "utf8"), ctx);
const E = ctx.window.MLExplorerAdapters;

const data = {
  class_distribution_by_split: {
    train: { Cat: 1470, Dog: 1471 },
    validation: { Cat: 368, Dog: 368 },
    test: { Cat: 1834, Dog: 1834 },
  },
  breed_distribution_by_split: { train: { 1: 60 }, validation: { 1: 15 }, test: { 1: 75 } },
};

const splits = E.imageSplitsAvailable(data);
assert.strictEqual(JSON.stringify(splits.map((s) => s.label)), JSON.stringify(["Training", "Validation", "Testing"]));
assert.strictEqual(
  JSON.stringify(E.countsForScope(data.class_distribution_by_split, "all")),
  JSON.stringify({ Cat: 3672, Dog: 3673 })
);
assert.strictEqual(
  JSON.stringify(E.countsForScope(data.class_distribution_by_split, "train")),
  JSON.stringify({ Cat: 1470, Dog: 1471 })
);
assert.strictEqual(E.countsForScope(data.class_distribution_by_split, "missing"), null);
assert.strictEqual(E.scopeLabelFor(splits, "all"), "All retained splits");
assert.strictEqual(E.scopeLabelFor(splits, "test"), "Testing");
assert.strictEqual(E.sumCounts({ Cat: 1470, Dog: 1471 }), 2941);
assert.strictEqual(E.countsForScope({}, "all"), null);

console.log("JS_EXPLORER_ADAPTERS_OK");
"""
    output = _run_node(script)
    assert "JS_EXPLORER_ADAPTERS_OK" in output


def test_explorer_dom_ids_referenced_by_the_script_exist_in_the_page(installed_client):
    """Guards against typos between the explorer markup and its image adapter."""
    html = installed_client.get("/explorer?task=images").get_data(as_text=True)
    script = (ROOT / "static" / "js" / "pages" / "explorer.js").read_text(encoding="utf-8")
    referenced = set(__import__("re").findall(r'getElementById\("(dsImg[A-Za-z0-9_]+)"\)', script))

    assert referenced, "explorer image adapter should reference image section elements"
    missing = sorted(element for element in referenced if f'id="{element}"' not in html)
    assert not missing, f"explorer.js references ids missing from the page: {missing}"

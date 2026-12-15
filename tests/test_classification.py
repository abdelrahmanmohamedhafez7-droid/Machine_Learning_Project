"""A2 tests: official data, no leakage, all six models, reports and inference."""

import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import nbformat
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

# Also support invoking the pytest executable directly, not only `python -m pytest`.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src import classification as c


EXAMPLE = {
    "bill_length_mm": 39.1,
    "bill_depth_mm": 18.7,
    "flipper_length_mm": 181,
    "body_mass_g": 3750,
}
FIGURES = (
    "class_distribution.png",
    "feature_histograms.png",
    "feature_boxplots.png",
    "scatter_plots.png",
    "correlation_heatmap.png",
    "confusion_matrices.png",
    "tuning_comparison.png",
)


@pytest.fixture(scope="session")
def frame():
    return c.load_dataset()


@pytest.fixture(scope="session")
def partitions(frame):
    return c.split_dataset(frame)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("classification-training")
    model_dir = root / "models"
    report_dir = root / "reports"
    result = c.train_and_evaluate(model_dir=model_dir, report_dir=report_dir)
    return result, model_dir, report_dir


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_official_data_and_license_are_verified(frame):
    assert c.sha256(c.RAW_PATH) == c.SOURCE["sha256"]
    assert c.sha256(c.LICENSE_PATH) == c.SOURCE["license_sha256"]
    assert c.sha256(c.DATA_PATH) == "7d8686e372cbc0f53a0147c22d164befdef85b41596c71a5cf64aa916518b3d0"
    assert frame.shape == (344, 8)
    assert tuple(frame.columns) == c.COLUMNS
    assert c.class_counts(frame["species"]) == {"Adelie": 152, "Chinstrap": 68, "Gentoo": 124}
    assert c.verify_dataset(frame)["matches_official"] is True
    pd.testing.assert_frame_equal(frame, c.normalize_data(c.RAW_PATH))


def test_missingness_duplicates_and_modeling_policy(frame, partitions):
    train, test, excluded = partitions
    assert frame.isna().sum().to_dict() == {
        "species": 0,
        "island": 0,
        "bill_length_mm": 2,
        "bill_depth_mm": 2,
        "flipper_length_mm": 2,
        "body_mass_g": 2,
        "sex": 11,
        "year": 0,
    }
    assert frame.duplicated().sum() == 0
    assert (
        frame.loc[frame[list(c.FEATURES)].notna().any(axis=1)].duplicated(subset=list(c.FEATURES)).sum() == 0
    )
    assert list(excluded.index) == [3, 271]
    assert set(excluded["species"]) == {"Adelie", "Gentoo"}
    assert len(train) + len(test) == 342
    assert pd.concat([train, test])["sex"].isna().sum() == 9
    assert c.class_counts(pd.concat([train, test])["species"]) == {
        "Adelie": 151,
        "Chinstrap": 68,
        "Gentoo": 123,
    }


def test_split_is_stratified_disjoint_and_reproducible(frame, partitions):
    train, test, excluded = partitions
    other_train, other_test, _ = c.split_dataset(frame)
    assert list(train.index) == list(other_train.index)
    assert list(test.index) == list(other_test.index)
    assert len(train) == 273 and len(test) == 69
    assert not set(train.index) & set(test.index)
    assert set(train.index) | set(test.index) | set(excluded.index) == set(range(len(frame)))
    assert c.class_counts(train["species"]) == {"Adelie": 121, "Chinstrap": 54, "Gentoo": 98}
    assert c.class_counts(test["species"]) == {"Adelie": 30, "Chinstrap": 14, "Gentoo": 25}
    assert c.SEED == 42 and c.TEST_SIZE == 0.2
    index_hashes = {
        name: hashlib.sha256(json.dumps([int(i) for i in data.index], separators=(",", ":")).encode()).hexdigest()
        for name, data in (("train", train), ("test", test), ("excluded", excluded))
    }
    assert index_hashes == {
        "train": "bbe5e970867056f5fea20f80f9c6581aaf1e3fc591aa6d2f89f9d40ad26f13c3",
        "test": "fc8c508d15dda5c5f0b589465ccb74fa29bceade27c9db314ba1f23fc205fda5",
        "excluded": "9081fb38775ea556741f83b11873e137f1ea9fa40f1a715e59e030369d22b959",
    }


def test_cv_folds_cover_training_only_and_are_stratified(partitions):
    train, test, _ = partitions
    folds = list(c.cv_splitter().split(train[list(c.FEATURES)], train["species"]))
    assert len(folds) == 5
    seen = []
    for train_indices, validation_indices in folds:
        assert not set(train_indices) & set(validation_indices)
        assert len(train_indices) + len(validation_indices) == 273
        assert set(train.iloc[validation_indices]["species"]) == set(c.LABELS)
        assert not set(train.iloc[validation_indices].index) & set(test.index)
        seen.extend(validation_indices)
    assert sorted(seen) == list(range(273))
    assert [tuple(map(list, fold)) for fold in folds] == [
        tuple(map(list, fold)) for fold in c.cv_splitter().split(train[list(c.FEATURES)], train["species"])
    ]


def test_offline_download_reuses_verified_files(tmp_path, monkeypatch):
    raw = tmp_path / "raw.csv"
    license_path = tmp_path / "license.md"
    normalized = tmp_path / "normalized.csv"
    shutil.copyfile(c.RAW_PATH, raw)
    shutil.copyfile(c.LICENSE_PATH, license_path)
    monkeypatch.setattr(
        c, "_download", lambda url: pytest.fail("network accessed despite verified local copies")
    )
    frame = c.download_dataset(raw_path=raw, data_path=normalized, license_path=license_path)
    assert frame.shape == (344, 8)
    assert c.sha256(normalized) == c.sha256(c.DATA_PATH)


def test_corrupt_official_copy_is_rejected(tmp_path):
    raw = tmp_path / "raw.csv"
    raw.write_text("wrong data", encoding="utf-8")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        c.download_dataset(
            raw_path=raw, data_path=tmp_path / "normalized.csv", license_path=tmp_path / "license.md"
        )


@pytest.mark.parametrize("model_id", c.MODEL_IDS)
def test_saved_models_reload_and_match_recomputed_test_metrics(model_id, trained, partitions):
    result, model_dir, _ = trained
    _, test, _ = partitions
    model = c.load_model(model_id, model_dir)
    published = c.load_model(model_id)
    assert isinstance(model, Pipeline) and isinstance(published, Pipeline)
    assert list(model.feature_names_in_) == list(c.FEATURES)
    assert list(model.classes_) == list(c.LABELS)
    assert model.named_steps["imputer"].strategy == "median"
    assert list(model.named_steps) == ["imputer", "scaler", "classifier"]
    assert (model.named_steps["scaler"] != "passthrough") == (model_id in ("logistic", "knn", "svm"))
    np.testing.assert_allclose(
        model.named_steps["imputer"].statistics_, partitions[0][list(c.FEATURES)].median().to_numpy()
    )
    if model_id in ("logistic", "knn", "svm"):
        assert model.named_steps["scaler"].n_samples_seen_ == 273
    if model_id == "svm":
        assert model.named_steps["classifier"].probability is True
    prediction = model.predict(test[list(c.FEATURES)])
    assert list(prediction) == list(published.predict(test[list(c.FEATURES)]))
    expected = next(item["metrics"] for item in result["metrics"]["models"] if item["id"] == model_id)
    assert c.test_metrics(test["species"], prediction) == expected
    probabilities = model.predict_proba(test[list(c.FEATURES)])
    assert probabilities.shape == (69, 3)
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    np.testing.assert_allclose(probabilities, published.predict_proba(test[list(c.FEATURES)]))


@pytest.mark.parametrize("model_id", c.MODEL_IDS)
@pytest.mark.parametrize("row_index", [0, 152, 276])
def test_inference_uses_real_predictions_and_probabilities(model_id, row_index, frame):
    row = frame.loc[row_index, list(c.FEATURES)].to_dict()
    model = c.load_model(model_id)
    result = c.predict(row, model_id)
    assert set(result) == {"model_id", "prediction", "probabilities"}
    assert result["model_id"] == model_id
    assert result["prediction"] == str(model.predict(c.validate_features(row))[0])
    assert result["prediction"] == str(frame.loc[row_index, "species"])
    assert list(result["probabilities"]) == list(c.LABELS)
    expected = model.predict_proba(c.validate_features(row))[0]
    assert list(result["probabilities"].values()) == pytest.approx(expected)
    assert sum(result["probabilities"].values()) == pytest.approx(1)
    assert all(isinstance(value, float) and 0 <= value <= 1 for value in result["probabilities"].values())


def test_inference_is_offline_and_handles_partial_measurements(monkeypatch):
    monkeypatch.setattr(
        c.urllib.request, "urlopen", lambda *args, **kwargs: pytest.fail("inference accessed the network")
    )
    partial = {**EXAMPLE, "bill_depth_mm": None}
    result = c.predict(partial, "logistic")
    assert result["prediction"] in c.LABELS
    assert sum(result["probabilities"].values()) == pytest.approx(1)


def test_inference_returns_null_when_estimator_has_no_probability(monkeypatch):
    class NoProbability:
        def predict(self, frame):
            return ["Adelie"]

    monkeypatch.setattr(c, "load_model", lambda model_id: NoProbability())
    assert c.predict(EXAMPLE, "logistic") == {
        "model_id": "logistic",
        "prediction": "Adelie",
        "probabilities": None,
    }


def test_missing_model_and_unknown_id_have_clear_errors(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "MODEL_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="Run 'python -m src.classification train'"):
        c.predict(EXAMPLE, "logistic")
    with pytest.raises(ValueError, match="Unknown model_id"):
        c.predict(EXAMPLE, "not_a_model")


@pytest.mark.parametrize(
    "features,match",
    [
        ([], "dictionary"),
        ({"bill_length_mm": 39.1}, "Missing feature"),
        ({**EXAMPLE, "island": "Biscoe"}, "Unexpected feature"),
        ({**EXAMPLE, "sex": "male"}, "Unexpected feature"),
        ({**EXAMPLE, "year": 2007}, "Unexpected feature"),
        ({**EXAMPLE, "bill_length_mm": True}, "positive finite"),
        ({**EXAMPLE, "bill_length_mm": "bad"}, "positive finite"),
        ({**EXAMPLE, "bill_length_mm": float("nan")}, "positive finite"),
        ({**EXAMPLE, "bill_length_mm": float("inf")}, "positive finite"),
        ({**EXAMPLE, "bill_length_mm": 0}, "positive finite"),
        ({**EXAMPLE, "bill_length_mm": -1}, "positive finite"),
        ({feature: None for feature in c.FEATURES}, "At least one"),
    ],
)
def test_invalid_features_are_rejected(features, match):
    with pytest.raises(ValueError, match=match):
        c.validate_features(features)


def test_feature_order_and_numeric_strings():
    frame = c.validate_features({feature: str(EXAMPLE[feature]) for feature in reversed(c.FEATURES)})
    assert list(frame.columns) == list(c.FEATURES)
    assert frame.iloc[0].tolist() == list(EXAMPLE.values())
    partial = c.validate_features({**EXAMPLE, "bill_depth_mm": None})
    assert math.isnan(partial.loc[0, "bill_depth_mm"])


def test_metrics_schema_and_selection_use_training_cv_only(trained):
    result, _, report_dir = trained
    metrics = result["metrics"]
    assert set(metrics) == {"task", "test_count", "best_model_id", "selection_basis", "models"}
    assert metrics["task"] == "classification" and metrics["test_count"] == 69
    assert [item["id"] for item in metrics["models"]] == list(c.MODEL_IDS)
    for item in metrics["models"]:
        assert set(item) == {"id", "name", "metrics"}
        assert set(item["metrics"]) == set(c.METRICS)
        assert all(isinstance(value, float) and 0 <= value <= 1 for value in item["metrics"].values())
    tuning = result["charts"]["tuning_comparison"]
    assert metrics["best_model_id"] == max(
        c.MODEL_IDS, key=lambda model_id: tuning[model_id]["after"]["f1_macro"]
    )
    assert "training CV" in metrics["selection_basis"] and "never used" in metrics["selection_basis"]
    assert result["training_details"]["versions"] == c.dependency_versions()
    assert read_json(report_dir / "dependency_versions.json")["versions"] == c.dependency_versions()
    assert read_json(report_dir / "metrics.json") == metrics == read_json(c.REPORT_DIR / "metrics.json")


def test_tuning_is_real_and_each_grid_candidate_is_recorded(trained):
    result, _, _ = trained
    assert result["charts"]["tuning_comparison_metadata"] == c.TUNING_PROTOCOL
    assert result["training_details"]["tuning_protocol"] == c.TUNING_PROTOCOL
    for model_id in c.MODEL_IDS:
        tuning = result["charts"]["tuning_comparison"][model_id]
        assert {key: tuning[key] for key in c.TUNING_PROTOCOL} == c.TUNING_PROTOCOL
        assert tuning["baseline_cv_score"] == tuning["before"]["f1_macro"]
        assert tuning["tuned_cv_score"] == tuning["after"]["f1_macro"]
        details = result["training_details"]["models"][model_id]
        expected_count = math.prod(len(values) for values in c.PARAM_GRIDS[model_id].values())
        assert details["candidate_count"] == len(details["cv_candidates"]) == expected_count
        assert tuning["before"] == pytest.approx(
            {metric: np.mean(details["baseline_fold_scores"][metric]) for metric in c.METRICS}
        )
        assert tuning["before_std"] == pytest.approx(
            {metric: np.std(details["baseline_fold_scores"][metric]) for metric in c.METRICS}
        )
        assert all(len(values) == 5 for values in details["baseline_fold_scores"].values())
        best = max(details["cv_candidates"], key=lambda candidate: candidate["mean"]["f1_macro"])
        assert tuning["after"] == best["mean"]
        assert tuning["after_std"] == best["std"]
        assert tuning["best_params"] == best["params"]
        assert tuning["delta"] == pytest.approx(
            {metric: tuning["after"][metric] - tuning["before"][metric] for metric in c.METRICS}
        )
    assert result["training_details"]["models"]["naive_bayes"]["baseline_parameters"]["var_smoothing"] == 1e-9
    assert result["training_details"]["models"]["svm"]["baseline_parameters"]["probability"] is True


def test_charts_reports_and_figures_are_consistent(trained, partitions):
    result, _, report_dir = trained
    train, test, _ = partitions
    charts = result["charts"]
    assert charts["class_distribution"] == {"Adelie": 152, "Chinstrap": 68, "Gentoo": 124}
    assert charts["class_distribution_by_split"] == {
        "train": c.class_counts(train["species"]),
        "test": c.class_counts(test["species"]),
    }
    assert charts["feature_eda_count"] == 273
    assert len(charts["scatter_plots"]) == 6
    assert all(len(plot["points"]) == 273 for plot in charts["scatter_plots"].values())
    for feature in c.FEATURES:
        assert {
            label: sum(counts) for label, counts in charts["histograms"][feature]["counts"].items()
        } == c.class_counts(train["species"])
        assert {
            label: stats["count"] for label, stats in charts["box_plots"][feature]["species"].items()
        } == c.class_counts(train["species"])
    corr = np.array(charts["correlation"]["matrix"])
    np.testing.assert_allclose(corr, corr.T)
    np.testing.assert_allclose(np.diag(corr), 1)
    assert charts["correlation"]["sample_count"] == 273
    reports = read_json(report_dir / "classification_reports.json")
    for model_id in c.MODEL_IDS:
        matrix = charts["confusion_matrices"][model_id]
        assert matrix["labels"] == list(c.LABELS)
        assert np.array(matrix["matrix"]).sum() == 69
        assert np.array(matrix["matrix"]).sum(axis=1).tolist() == [30, 14, 25]
        assert reports[model_id]["Adelie"]["support"] == 30
        assert reports[model_id]["Chinstrap"]["support"] == 14
        assert reports[model_id]["Gentoo"]["support"] == 25
    assert read_json(report_dir / "charts.json") == charts == read_json(c.REPORT_DIR / "charts.json")
    assert read_json(report_dir / "dataset.json") == read_json(c.REPORT_DIR / "dataset.json")
    assert read_json(report_dir / "split.json") == read_json(c.REPORT_DIR / "split.json")
    assert (report_dir / "classification_reports.txt").read_text(encoding="utf-8") == (
        c.REPORT_DIR / "classification_reports.txt"
    ).read_text(encoding="utf-8")
    for name in FIGURES:
        assert (report_dir / name).stat().st_size > 1000
        assert (c.REPORT_DIR / name).stat().st_size > 1000


def test_cli_predict_returns_json():
    command = [
        sys.executable,
        "-m",
        "src.classification",
        "predict",
        "--model",
        "knn",
        "--features",
        json.dumps(EXAMPLE),
    ]
    process = subprocess.run(command, cwd=c.ROOT, capture_output=True, text=True, check=True)
    assert json.loads(process.stdout) == c.predict(EXAMPLE, "knn")


def test_notebook_is_executed_and_has_no_errors():
    notebook = nbformat.read(c.ROOT / "notebooks" / "02_Classification.ipynb", as_version=4)
    nbformat.validate(notebook)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert len(code) >= 8
    assert all(cell.execution_count is not None for cell in code)
    assert not any(output.output_type == "error" for cell in code for output in cell.outputs)
    assert notebook.metadata.kernelspec.name == "python3"
    assert any("## CP01" in cell.source for cell in notebook.cells if cell.cell_type == "markdown")
    assert any("## CP05" in cell.source for cell in notebook.cells if cell.cell_type == "markdown")

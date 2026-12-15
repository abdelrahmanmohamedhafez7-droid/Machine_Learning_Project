"""Compare A2-R2 results with the accepted A2 commit, without retraining it.

Run from the repository root: python docs/A2/compare_environments.py
"""

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import classification as c


PREVIOUS = "bf00063d3e055cccc64c31535aa26b09d6cb8c76"
REPORTS = "reports/classification"


def previous_bytes(path):
    return subprocess.check_output(["git", "show", f"{PREVIOUS}:{path}"], cwd=ROOT)


def previous(path):
    return json.loads(previous_bytes(path))


def current(name):
    return json.loads((ROOT / REPORTS / name).read_text(encoding="utf-8"))


def old_demo_probabilities():
    notebook = previous("notebooks/02_Classification.ipynb")
    cell = next(cell for cell in notebook["cells"] if cell.get("id") == "inference")
    text = "".join(
        "".join(output.get("text", [])) for output in cell["outputs"] if output["output_type"] == "stream"
    )
    result = {}
    for model_id in c.MODEL_IDS:
        prefix = f"{model_id} "
        line = next(line for line in text.splitlines() if line.startswith(prefix))
        _, prediction, probabilities = line.split(" ", 2)
        result[model_id] = {"prediction": prediction, "probabilities": ast.literal_eval(probabilities)}
    return result


def main():
    c.dependency_versions()
    old_metrics = previous(f"{REPORTS}/metrics.json")
    old_charts = previous(f"{REPORTS}/charts.json")
    old_split = previous(f"{REPORTS}/split.json")
    old_dataset = previous(f"{REPORTS}/dataset.json")
    old_training = previous(f"{REPORTS}/training_details.json")
    old_demo = old_demo_probabilities()
    metrics = current("metrics.json")
    charts = current("charts.json")
    split = current("split.json")
    dataset = current("dataset.json")
    training = current("training_details.json")
    frame = c.load_dataset()
    demo = {
        feature: (
            int(frame.loc[0, feature])
            if feature in ("flipper_length_mm", "body_mass_g")
            else float(frame.loc[0, feature])
        )
        for feature in c.FEATURES
    }
    old_scores = {item["id"]: item["metrics"] for item in old_metrics["models"]}
    scores = {item["id"]: item["metrics"] for item in metrics["models"]}
    models = {}
    for model_id in c.MODEL_IDS:
        old_tuning = old_charts["tuning_comparison"][model_id]
        tuning = charts["tuning_comparison"][model_id]
        new_demo = c.predict(demo, model_id)
        models[model_id] = {
            "old_test_metrics": old_scores[model_id],
            "new_test_metrics": scores[model_id],
            "test_metric_delta": {key: scores[model_id][key] - old_scores[model_id][key] for key in c.METRICS},
            "old_baseline_cv_f1_macro": old_tuning["before"]["f1_macro"],
            "new_baseline_cv_f1_macro": tuning["before"]["f1_macro"],
            "baseline_cv_f1_macro_delta": tuning["before"]["f1_macro"] - old_tuning["before"]["f1_macro"],
            "old_tuned_cv_f1_macro": old_tuning["after"]["f1_macro"],
            "new_tuned_cv_f1_macro": tuning["after"]["f1_macro"],
            "tuned_cv_f1_macro_delta": tuning["after"]["f1_macro"] - old_tuning["after"]["f1_macro"],
            "old_best_params": old_tuning["best_params"],
            "new_best_params": tuning["best_params"],
            "best_params_unchanged": old_tuning["best_params"] == tuning["best_params"],
            "demo_prediction": {"old": old_demo[model_id]["prediction"], "new": new_demo["prediction"]},
            "demo_probabilities": {
                "old": old_demo[model_id]["probabilities"],
                "new": new_demo["probabilities"],
                "delta": {
                    label: new_demo["probabilities"][label] - old_demo[model_id]["probabilities"][label]
                    for label in c.LABELS
                },
            },
        }
    result = {
        "previous_commit": PREVIOUS,
        "previous_versions": old_training["versions"],
        "current_versions": training["versions"],
        "dataset_hashes": {
            "raw": {
                "old": old_dataset["verification"]["raw_sha256"],
                "new": dataset["verification"]["raw_sha256"],
            },
            "normalized": {
                "old": old_dataset["verification"]["normalized_sha256"],
                "new": dataset["verification"]["normalized_sha256"],
            },
        },
        "split_unchanged": old_split == split,
        "class_distribution_unchanged": old_charts["class_distribution"] == charts["class_distribution"],
        "confusion_matrices_unchanged": old_charts["confusion_matrices"] == charts["confusion_matrices"],
        "best_model_id": {"old": old_metrics["best_model_id"], "new": metrics["best_model_id"]},
        "test_metrics_unchanged": old_scores == scores,
        "artifact_hashes": {
            **{
                f"models/classification/{model_id}.joblib": {
                    "old": hashlib.sha256(previous_bytes(f"models/classification/{model_id}.joblib")).hexdigest(),
                    "new": c.sha256(ROOT / "models" / "classification" / f"{model_id}.joblib"),
                }
                for model_id in c.MODEL_IDS
            },
            **{
                f"{REPORTS}/{name}": {
                    "old": hashlib.sha256(previous_bytes(f"{REPORTS}/{name}")).hexdigest(),
                    "new": c.sha256(ROOT / REPORTS / name),
                }
                for name in ("metrics.json", "charts.json", "classification_reports.json", "classification_reports.txt")
            },
        },
        "demo_input": demo,
        "demo_scope": "official Adelie training row, zero-based index 0; illustrative inference, not test performance",
        "models": models,
    }
    c.write_json(ROOT / REPORTS / "environment_comparison.json", result)
    print(f"Wrote {REPORTS}/environment_comparison.json against {PREVIOUS}")


if __name__ == "__main__":
    main()

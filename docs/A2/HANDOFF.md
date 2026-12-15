# A2 — Structured classification handoff (A2-R2)

## Scope, Git and publication

- Scope: Palmer Penguins classification only. No A1, A3, A4, shared-root, or integration files were changed; no merge was performed.
- Assigned branch: `parallel/classification`. Arena execution branch: `arena/ac5b33a2-machine-learning-project`. Both started from `deefee66731b6261150770f6f8c74a421268a250`; only the Arena branch is pushed.
- A2-R2 expected starting HEAD: `bf00063d3e055cccc64c31535aa26b09d6cb8c76`; expected tree: `3f16892a33374780e938d36e7d1ce20e274158b8`. The final correction commit/tree are reported in the delivery message.
- [Draft PR #4 → `central/integration`](https://github.com/abdelrahmanmohamedhafez7-droid/Machine_Learning_Project/pull/4) is preserved as open, draft and unmerged.

## Shared dependency alignment

A fresh Python **3.11.2** virtual environment installed the 13 shared direct pins exactly; no incompatible substitutions were made. `docs/A2/requirements.txt` is a concise, portable direct dependency list, not a Linux-specific freeze. Transitive packages are resolved by pip; the aligned direct pins are:

| Dependency | Exact installed version |
|---|---|
| numpy | 1.26.4 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| scipy | 1.15.3 |
| joblib | 1.4.2 |
| matplotlib | 3.9.4 |
| seaborn | 0.13.2 |
| Pillow | 11.3.0 |
| pytest | 8.4.2 |
| nbformat | 5.11.1 |
| ipykernel | 6.31.0 |
| nbclient | 0.10.2 |
| nbconvert | 7.18.0 |

`pip` was **23.0.1**. All 13 direct dependencies imported successfully; `python -m pip check` reported **No broken requirements found**. Training verifies the exact pins from `docs/A2/requirements.txt` and fails clearly on a mismatch. The dependency log and exact versions are published in `reports/classification/dependency_check.txt` and `dependency_versions.json`.

Previous environment: scikit-learn `1.5.2`, SciPy `1.13.1`, Matplotlib `3.9.2`, Pillow `13.0.0`, pytest `8.3.4`, nbformat `5.10.4`, ipykernel `6.29.5`, nbclient `0.10.0`; seaborn and nbconvert were not installed. NumPy `1.26.4`, pandas `2.2.3` and joblib `1.4.2` were unchanged.

## CP01 — Official dataset and verification

- Official project: <https://allisonhorst.github.io/palmerpenguins/>; [pinned CSV](https://github.com/allisonhorst/palmerpenguins/blob/8957207b78d6ccd1b4654a9dd9c9041b657478ab/inst/extdata/penguins.csv) and [CC0 1.0 Universal license](https://github.com/allisonhorst/palmerpenguins/blob/8957207b78d6ccd1b4654a9dd9c9041b657478ab/LICENSE.md).
- Upstream commit: `8957207b78d6ccd1b4654a9dd9c9041b657478ab`; package version `0.1.1`. Data collectors: Dr. Kristen Gorman and the Palmer Station LTER Program; package authors: Allison Horst, Alison Hill and Kristen Gorman. Original paper: [doi:10.1371/journal.pone.0090081](https://doi.org/10.1371/journal.pone.0090081).
- Raw SHA-256: `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93` (15,241 bytes).
- Normalized SHA-256: `7d8686e372cbc0f53a0147c22d164befdef85b41596c71a5cf64aa916518b3d0`.
- License SHA-256: `8e2c443dd9aea6fcd6c293dbf66935bd5ef502fc0ca9b466c773cf9316d5e04c`.
- Verified dimensions: **344 rows × 8 columns**. Normalization preserves all rows/columns/order and official `Adelie` spelling; `NA` becomes empty CSV fields, bill columns are float64, and flipper/body mass/year are nullable integers. No imputation is written into the CSV.

| Column | Meaning / unit | Role |
|---|---|---|
| `species` | Adelie (*Pygoscelis adeliae*), Chinstrap (*Pygoscelis antarcticus*), Gentoo (*Pygoscelis papua*) | target |
| `island` | Biscoe, Dream or Torgersen | excluded metadata |
| `bill_length_mm` | Culmen (bill) length, mm | feature |
| `bill_depth_mm` | Culmen (bill) depth, mm | feature |
| `flipper_length_mm` | Flipper length, mm | feature |
| `body_mass_g` | Body mass, g | feature |
| `sex` | female or male; missing retained | excluded metadata |
| `year` | Study year: 2007, 2008 or 2009 | excluded metadata |

- Full class counts: Adelie **152** (44.1860%), Chinstrap **68** (19.7674%), Gentoo **124** (36.0465%).
- Missing: two values in each of the four features; `sex` has 11 missing; `species`, `island`, and `year` have none. No-feature rows are zero-based indices **3 (Adelie)** and **271 (Gentoo)**; both also lack sex. The other nine sex-only missing rows remain usable.
- Duplicate complete rows: **0**. Duplicate usable four-feature rows: **0**; conflicting feature/species duplicate groups: **0**.
- Usable: **342** — Adelie **151**, Chinstrap **68**, Gentoo **123**. The normalized CSV retains all 344 records.

## CP02 — Preprocessing and split

- Exact feature order: `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`. Island, sex and year are never accepted as prediction features.
- Stratified `train_test_split(test_size=0.20, random_state=42)`: **273 train / 69 test**. Train: Adelie **121**, Chinstrap **54**, Gentoo **98**. Test: Adelie **30**, Chinstrap **14**, Gentoo **25**. Exact indices are in `reports/classification/split.json` and are unchanged from the previous commit.
- Rows with no measurements are excluded; partial rows would remain and be median-imputed. The official data has no partial feature rows. Inference requires all four keys; a value may be `null`, but all-null input is rejected.
- Every pipeline includes `SimpleImputer(strategy="median")`. Logistic, KNN and SVM additionally use `StandardScaler`; tree, forest and Gaussian NB use `passthrough`. Preprocessing is fitted in each training fold and refitted on the full training partition, never on the held-out set.

## CP03 — Tuning and model selection

- Baseline: estimator defaults plus fixed reproducibility/probability options. The same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` folds are used for baseline and grid search. `GridSearchCV(refit="f1_macro", n_jobs=1)` refits each winner on all 273 training rows.
- Selection is highest mean **training-CV macro F1**; exact ties follow model order `logistic`, `knn`, `tree`, `forest`, `naive_bayes`, `svm`. Test scores are never consulted for selection.
- Grid sizes: logistic 6, KNN 8, tree 12, forest 12, Gaussian NB 4, SVM 18. Every candidate and baseline fold score is published in `training_details.json`.
- GUI-compatible chart metadata explicitly identifies `metric: f1_macro`, `partition: training`, `protocol: stratified 5-fold cross-validation`, `seed: 42`, plus scalar `baseline_cv_score` and `tuned_cv_score`. The existing model-ID mapping and `before`/`after` metric dictionaries are preserved.

| Model ID | Baseline CV F1 | Tuned CV F1 | Delta | Tuned CV F1 std | Best parameters |
|---|---:|---:|---:|---:|---|
| `logistic` | 0.976945 | 0.982476 | +0.005530 | 0.015998 | `C=1.0`, `class_weight="balanced"` |
| `knn` | 0.977262 | **0.982529** | +0.005267 | 0.015981 | `n_neighbors=3`, `weights="uniform"` |
| `tree` | 0.915491 | 0.921263 | +0.005772 | 0.015128 | `max_depth=5`, `min_samples_leaf=2` |
| `forest` | 0.955787 | 0.960249 | +0.004462 | 0.015517 | `n_estimators=200`, `max_depth=None`, `min_samples_leaf=1` |
| `naive_bayes` | 0.956123 | 0.956123 | 0.000000 | 0.029239 | `var_smoothing=1e-9` (baseline) |
| `svm` | 0.972402 | 0.978172 | +0.005771 | 0.019348 | `C=10.0`, `gamma=0.1`, `kernel="rbf"` |

**Best: `knn`**, solely by training CV: `0.9825289536104297` versus logistic `0.9824755989352262`. The margin is only `0.0000533546752035`, smaller than the fold standard deviation; this is not demonstrated superiority.

## CP04 — Held-out evaluation and old-versus-new comparison

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Change vs `bf00063` |
|---|---:|---:|---:|---:|---|
| `logistic` | 1.000000 | 1.000000 | 1.000000 | 1.000000 | none |
| `knn` | 1.000000 | 1.000000 | 1.000000 | 1.000000 | none |
| `tree` | 1.000000 | 1.000000 | 1.000000 | 1.000000 | none |
| `forest` | 1.000000 | 1.000000 | 1.000000 | 1.000000 | none |
| `naive_bayes` | 0.985507 | 0.989247 | 0.976190 | 0.982190 | none |
| `svm` | 1.000000 | 1.000000 | 1.000000 | 1.000000 | none |

- All six held-out metrics, baseline/tuned CV F1 scores, selected parameters, confusion matrices, class distributions and exact split indices are unchanged from the previous environment. The `metrics.json` and classification reports are byte-identical; this is an observed result of retraining, not an attempt to preserve scores.
- All six Joblib files were regenerated and their bytes changed under scikit-learn 1.6.1. Figures were regenerated under Matplotlib 3.9.4. `charts.json` adds explicit tuning metadata; `training_details.json` now records all aligned direct versions.
- Gaussian NB correctly classified 68/69; its sole error was a true **Chinstrap** predicted as **Adelie**. Its confusion matrix, with labels `Adelie, Chinstrap, Gentoo`, is `[[30,0,0],[1,13,0],[0,0,25]]`. The other matrices are `[[30,0,0],[0,14,0],[0,0,25]]`.
- The machine-readable comparison is `reports/classification/environment_comparison.json`. For the official Adelie demo row, probabilities were identical except logistic's Chinstrap/Gentoo values changed by approximately `-9.37e-17` and `+3.58e-18`; this is numerical noise, not a metric or prediction change.
- EDA is global for data-quality checks and training-only for feature plots/statistics. Gentoo generally have larger flippers/body mass; training Pearson correlation between flipper length and body mass is `0.866949`. Correlation is descriptive, not causal.

## CP05 — Artifacts, verification and reproduction

- `src/classification.py`: verification, EDA, unchanged six pipelines/grids, tuning, evaluation, reports, inference and hash manifest CLI.
- `notebooks/02_Classification.ipynb`: **11 executed code cells, no errors**; embedded tables and figures, including exact dependency versions.
- `data/classification/penguins.csv`: normalized CSV; `penguins_raw.csv`: exact official bytes; `LICENSE.md`: official CC0 text.
- `models/classification/{logistic,knn,tree,forest,naive_bayes,svm}.joblib`: six refitted pipelines including preprocessing. All six reloads and actual probabilities are tested.
- `reports/classification/metrics.json`: exact shared schema (`task`, `test_count`, `best_model_id`, `selection_basis`, `models`). `charts.json`: preserved `confusion_matrices`, `class_distribution`, `tuning_comparison` and EDA keys; explicit tuning metadata is additive.
- `classification_reports.json` and `.txt`: per-class reports. `dataset.json`: provenance, checksums, columns, missingness and EDA. `split.json`: exact row indices. `training_details.json`: grids, baseline folds, every candidate, selected parameters and dependency versions.
- Figures: `class_distribution.png`, `feature_histograms.png`, `feature_boxplots.png`, `scatter_plots.png`, `correlation_heatmap.png`, `confusion_matrices.png`, `tuning_comparison.png`.
- `tests/test_classification.py`: **51 passed**; 14 non-failing Matplotlib 3.9.4 / pyparsing 3.3.3 deprecation warnings were recorded. The warnings are from a transitive package and do not alter metrics or tests; `pip check` is clean.
- `reports/classification/test_results.txt`, `notebook_execution.txt`, `dependency_check.txt`: actual command logs. `dependency_versions.json`: exact installed direct versions. `environment_comparison.json`: old/new evidence. `artifact_hashes.json`: SHA-256 manifest for primary files; it excludes itself to avoid a circular hash.

Python 3.11 commands from the repository root (Windows: `py -3.11` and `.venv\Scripts\activate`):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r docs/A2/requirements.txt
python -m src.classification verify-dependencies
python -m pip check
python -m src.classification download  # optional; verifies committed copies, --force explicitly redownloads
python -m src.classification train     # offline; regenerates all six models and reports
python docs/A2/execute_notebook.py    # executes all cells and saves outputs in place
python -m pytest -q tests/test_classification.py
python docs/A2/compare_environments.py
python -m src.classification hashes
```

Inference interface remains `from src.classification import predict`; `predict(features: dict, model_id: str) -> dict`. It returns `model_id`, `prediction`, and `probabilities` from the estimator, or `None` only when unavailable. All six published models support probabilities. SVC uses scikit-learn's internal 5-fold probability calibration; KNN/tree/forest probabilities are neighbor/leaf/tree estimates. The prediction comes from `predict`, not a fabricated rule. Inference never downloads or trains; missing artifacts raise a clear `FileNotFoundError`.

### Key SHA-256 hashes

| Artifact | SHA-256 |
|---|---|
| `models/classification/logistic.joblib` | `322dd082a38dbcd32158fefea2b05d22a752ef9a8a580a0bbb3dc8e59ae58a49` |
| `models/classification/knn.joblib` | `5f86c00ca393b03967b379c0c2db0ae07b91b2d45c03155befd94825bcf42ec2` |
| `models/classification/tree.joblib` | `ec064dd826db1a404a7c851755ee61fdd1e3114966bf65855e30bda110ce131b` |
| `models/classification/forest.joblib` | `89580830621f8b19d653695e061185964690f3ff42df817abb08859497580a29` |
| `models/classification/naive_bayes.joblib` | `2c0801ad6a6175a6a185ab974f3c4884c521a2a9ad5e5e327d58cf0147d898ce` |
| `models/classification/svm.joblib` | `d5edd08e85d14daa47cda1e366bc1c5eade77e4eb4bdd4d9e516d516b07d281e` |
| `reports/classification/metrics.json` | `20538d793d3e6aad6873733b9e403b99a16124d17323ba39b747978044b89b11` |
| `reports/classification/charts.json` | `437cd46187d9d40f889fb1dabe372b726e51650c8ff1b1ca5910a88a4d4bd926` |
| `reports/classification/classification_reports.json` | `a6677494c8afce23dff16aac6bd875aef9ac9f2d9e71d98202092c99676c733f` |
| `reports/classification/classification_reports.txt` | `b51423bc690d58fbfed580f273dd6f5b0ace781b0e0666b6606c2fe28c7b1047` |
| `notebooks/02_Classification.ipynb` | `347dae93f2f98a76a853827702a2a498ab0769c81345a453ee865797e69589da` |

The manifest includes these plus raw/normalized data, license, dataset/split/training reports, dependency evidence, comparison, figures, logs, source, tests and documentation. Run `python -m src.classification hashes` after verification to regenerate it.

## Scientific limitations and remaining blockers

- The 69-row held-out set is small. Perfect scores for five models are not universal-accuracy claims; no confidence intervals or external validation are claimed. The KNN/logistic CV margin is tiny.
- Class imbalance exists; macro metrics weight species equally. The data describe adult foraging penguins at Palmer Station (2007–2009); generalization to other populations is unverified.
- The subset has no individual identifier; repeated penguins across years cannot be ruled out. The split is by row, not individual or site. Island, sex and year are intentionally excluded.
- Probabilities are genuine model outputs, not externally calibrated or validated. SVC internal calibration is not a guarantee. No causal claims are made.
- No A2 implementation blocker remains. The 14 third-party deprecation warnings are non-failing. Other tracks and central integration are outside A2; PR #4 remains draft and unmerged.

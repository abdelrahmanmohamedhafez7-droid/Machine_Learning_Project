# A2 — Structured classification handoff

## Scope and Git mapping

- Scope: Palmer Penguins species classification only. No A1, A3, A4, shared-root, or integration files were changed; no merge was performed.
- Assigned branch in the brief: `parallel/classification`. Arena's fixed execution branch: `arena/ac5b33a2-machine-learning-project`. Both were at expected base `deefee66731b6261150770f6f8c74a421268a250` when inspected. The assigned remote branch was not switched to or pushed; publication uses the Arena branch, as required by Arena.
- Integration target: `central/integration` (also at the expected base when inspected). Draft PR head: `arena/ac5b33a2-machine-learning-project`.
- Published checkpoint 1: `762e1088689104c472533a2dc545b1c0d51a83b5` — official data, normalization and classification implementation. The final commit and tree SHA are reported in the delivery message; the PR updates automatically when the execution branch is pushed.

## CP01 — Official dataset and verification

- Official project: <https://allisonhorst.github.io/palmerpenguins/>; repository: <https://github.com/allisonhorst/palmerpenguins>.
- Pinned upstream commit: `8957207b78d6ccd1b4654a9dd9c9041b657478ab`; package version `0.1.1`.
- [Pinned official CSV](https://github.com/allisonhorst/palmerpenguins/blob/8957207b78d6ccd1b4654a9dd9c9041b657478ab/inst/extdata/penguins.csv) and [official CC0 license](https://github.com/allisonhorst/palmerpenguins/blob/8957207b78d6ccd1b4654a9dd9c9041b657478ab/LICENSE.md).
- Raw CSV SHA-256: `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93` (15,241 bytes).
- Normalized CSV SHA-256: `7d8686e372cbc0f53a0147c22d164befdef85b41596c71a5cf64aa916518b3d0`.
- License file SHA-256: `8e2c443dd9aea6fcd6c293dbf66935bd5ef502fc0ca9b466c773cf9316d5e04c`.
- Data collected and made available by Dr. Kristen Gorman and the Palmer Station Long Term Ecological Research (LTER) Program; package authors: Allison Horst, Alison Hill and Kristen Gorman. Original paper: Gorman et al. (2014), [doi:10.1371/journal.pone.0090081](https://doi.org/10.1371/journal.pone.0090081). License: **CC0 1.0 Universal**; the official text is included locally.
- Verified dimensions: **344 rows × 8 columns**. The normalized CSV preserves all rows/columns/order, official target spelling `Adelie`, and missing values. `NA` becomes empty CSV fields; bill columns are float64, flipper/body mass/year are nullable integers. No imputation is written into the CSV.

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

- All-row class counts: Adelie **152** (44.1860%), Chinstrap **68** (19.7674%), Gentoo **124** (36.0465%).
- Missing: two values in **each** of the four features; `sex` has 11 missing; `species`, `island`, and `year` have none. The two no-feature rows are zero-based indices **3 (Adelie)** and **271 (Gentoo)**; both also lack sex. The other nine sex-only missing rows are retained for modeling.
- Duplicate complete rows: **0**. Duplicate four-feature rows after excluding the two all-missing rows: **0**; conflicting feature/species duplicate groups: **0**.
- Usable for modeling: **342**: Adelie **151**, Chinstrap **68**, Gentoo **123**. The normalized CSV retains all 344 records.

## CP02 — Preprocessing and split

- Four features, in exact order: `bill_length_mm`, `bill_depth_mm`, `flipper_length_mm`, `body_mass_g`. No island, sex or year is accepted by inference.
- Stratified `train_test_split(test_size=0.20, random_state=42)`: **273 train / 69 test**. Train: Adelie **121**, Chinstrap **54**, Gentoo **98**. Test: Adelie **30**, Chinstrap **14**, Gentoo **25**. Indices are published in `reports/classification/split.json` (zero-based positions in the normalized CSV).
- Rows with no measurements are excluded; partial rows would remain and be median-imputed. The official data has no partial feature rows. At inference, all four keys are required; explicitly setting a value to `null` permits imputation, but all-null inputs are rejected.
- Each pipeline includes `SimpleImputer(strategy="median")`. Logistic regression, KNN and SVM additionally use `StandardScaler`; tree, forest and Gaussian NB use `passthrough`. Imputation/scaling are fitted inside each CV fold and refitted on the full training partition; test data are never used to fit them.

## CP03 — Tuning and model selection

- Baseline: estimator defaults plus fixed reproducibility/probability options. The same `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` folds are used for baseline and grid search. `GridSearchCV(refit="f1_macro", n_jobs=1)` refits each winning configuration on all 273 training rows.
- Scoring: accuracy, macro precision, macro recall and macro F1. Undefined precision/recall/F1 are set to zero. Selection: highest **mean training-CV macro F1**; exact ties use model order `logistic`, `knn`, `tree`, `forest`, `naive_bayes`, `svm`. The test set is not consulted for selection.
- Grid sizes: logistic 6, KNN 8, tree 12, forest 12, Gaussian NB 4, SVM 18. Full candidate scores and all baseline fold scores are in `reports/classification/training_details.json`.

| Model ID / name | Baseline CV macro F1 | Tuned CV macro F1 | Delta | Tuned CV F1 std | Best parameters |
|---|---:|---:|---:|---:|---|
| `logistic` — Logistic Regression | 0.976945 | 0.982476 | +0.005530 | 0.015998 | `C=1.0`, `class_weight="balanced"` |
| `knn` — K-Nearest Neighbors | 0.977262 | **0.982529** | +0.005267 | 0.015981 | `n_neighbors=3`, `weights="uniform"` |
| `tree` — Decision Tree | 0.915491 | 0.921263 | +0.005772 | 0.015128 | `max_depth=5`, `min_samples_leaf=2` |
| `forest` — Random Forest | 0.955787 | 0.960249 | +0.004462 | 0.015517 | `n_estimators=200`, `max_depth=None`, `min_samples_leaf=1` |
| `naive_bayes` — Gaussian Naive Bayes | 0.956123 | 0.956123 | 0.000000 | 0.029239 | `var_smoothing=1e-9` (baseline) |
| `svm` — Support Vector Machine | 0.972402 | 0.978172 | +0.005771 | 0.019348 | `C=10.0`, `gamma=0.1`, `kernel="rbf"` |

**Best: `knn`**, solely because its mean training-CV macro F1 was highest: `0.9825289536104297` versus logistic `0.9824755989352262`. The margin is only `0.0000533546752035`; this is not a statistically demonstrated superiority. Gaussian NB's grid found no improvement. The JSON contains unrounded values and all four before/after CV metrics.

## CP04 — Held-out evaluation and EDA

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| `logistic` | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `knn` | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `tree` | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `forest` | 1.000000 | 1.000000 | 1.000000 | 1.000000 |
| `naive_bayes` | 0.985507 | 0.989247 | 0.976190 | 0.982190 |
| `svm` | 1.000000 | 1.000000 | 1.000000 | 1.000000 |

- Five models correctly classified all 69 held-out rows. Gaussian NB correctly classified 68/69; its sole error was a true **Chinstrap** predicted as **Adelie**. Confusion matrix for Gaussian NB (labels `Adelie, Chinstrap, Gentoo`): `[[30,0,0],[1,13,0],[0,0,25]]` (rows true, columns predicted).
- Global EDA checks include all 344 rows. Feature visualizations/descriptive statistics use the 273 training rows only. The class-count figure includes all normalized rows plus train/test partitions. The Pearson heatmap, six feature-pair scatter plots, histograms and box plots are saved as PNGs and as real chart data in `charts.json`.
- EDA observation: Gentoo generally have larger flippers/body mass; Adelie and Chinstrap overlap more in bill/flipper measurements. Training Pearson correlation between flipper length and body mass is `0.866949`; correlation is descriptive, not causal.

## CP05 — Artifacts, inference and reproduction

- `notebooks/02_Classification.ipynb`: 11 executed code cells, no errors, with embedded tables and figures.
- `src/classification.py`: data verification, EDA, pipelines, CV tuning, evaluation, artifact export and inference.
- `data/classification/penguins.csv`: normalized CSV; `penguins_raw.csv`: exact official bytes; `LICENSE.md`: official CC0 text.
- `models/classification/{logistic,knn,tree,forest,naive_bayes,svm}.joblib`: six fitted scikit-learn pipelines, including preprocessing and classifier. Load with `joblib.load` or `src.classification.load_model`.
- `reports/classification/metrics.json`: exact shared schema (`task`, `test_count`, `best_model_id`, `selection_basis`, `models`).
- `reports/classification/charts.json`: `confusion_matrices`, `class_distribution`, `tuning_comparison`, plus split counts, scatter points, histograms, box statistics and correlation with explicit units/scopes. Top-level `class_distribution` is for all 344 normalized rows; train/test counts are separate.
- `reports/classification/classification_reports.json` and `.txt`: per-class reports. `dataset.json`: provenance, checksums, columns, missingness, duplicates and feature summaries. `split.json`: exact row indices. `training_details.json`: grids, baseline folds, every candidate, selected parameters and dependency versions.
- Figures: `class_distribution.png`, `feature_histograms.png`, `feature_boxplots.png`, `scatter_plots.png`, `correlation_heatmap.png`, `confusion_matrices.png`, `tuning_comparison.png`.
- `tests/test_classification.py`: 51 tests, including each model and saved reload, real probabilities, CV selection, report integrity, notebook execution and offline behavior. `reports/classification/test_results.txt` is the captured test log; `reports/classification/notebook_execution.txt` is the notebook execution log.
- `docs/A2/requirements.txt`: frozen dependency versions; `docs/A2/execute_notebook.py`: reproducible notebook execution.

Python 3.11 commands from the repository root (Windows: use `py -3.11` and `.venv\Scripts\activate`):

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r docs/A2/requirements.txt
python -m src.classification download  # optional: verifies committed copies; --force explicitly redownloads
python -m src.classification train     # offline; regenerates all six models and reports
python docs/A2/execute_notebook.py    # executes all cells and saves outputs in place
python -m pytest -q tests/test_classification.py
python -m src.classification predict --model knn --features '{"bill_length_mm":39.1,"bill_depth_mm":18.7,"flipper_length_mm":181,"body_mass_g":3750}'
```

Inference interface: `from src.classification import predict`; `predict(features: dict, model_id: str) -> dict`. It returns `model_id`, `prediction` (species string), and `probabilities` (label → float; `None` only if an estimator has no probability method). All six published models have real probabilities. SVC uses scikit-learn's internal 5-fold probability calibration; KNN/trees/forest probabilities are neighbor/leaf/tree estimates. The prediction comes from `predict`, not from manually choosing a probability. `predict` never downloads or trains; a missing model raises a clear `FileNotFoundError` with the training command. Invalid inputs raise `ValueError`.

Environment used: Python **3.11.2**, scikit-learn **1.5.2**, NumPy **1.26.4**, pandas **2.2.3**, SciPy **1.13.1**, joblib **1.4.2**, Matplotlib **3.9.2**, nbformat **5.10.4**, nbclient **0.10.0**, ipykernel **6.29.5**, pytest **8.3.4**. The requirements file pins transitive versions too.

## Scientific limitations and remaining blockers

- The 69-row held-out set is small. Perfect scores for five models are not evidence of universal accuracy; no confidence intervals or external validation are claimed. The KNN/logistic CV difference is tiny and the fold standard deviation is much larger.
- Class imbalance exists (Chinstrap is the minority); macro metrics give each class equal weight. The data describe adult foraging penguins at Palmer Station, 2007–2009; generalization to other regions/populations is unverified.
- The eight-column subset has no individual identifier; repeated penguins across years cannot be ruled out. The split is by row, not individual or site. Island, sex and year are intentionally excluded from prediction.
- Probabilities are genuine model outputs but not externally calibrated or validated. SVC's internal calibration is not a guarantee; do not interpret scores as certainty. No causal claims are made.
- No A2 implementation blocker remains. Central integration, other tracks and any GUI/hosting validation are outside A2; no merge is performed.

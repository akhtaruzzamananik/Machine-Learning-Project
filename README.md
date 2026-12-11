# BreastWise AI

BreastWise: An Explainable Machine Learning-Based Breast Cancer Classification and Decision Support System  
CSE431 Machine Learning, Fall 2026, Section 65_G, Group 05

[![Live Prototype](https://img.shields.io/badge/Live_Demo-breastwise--ai.streamlit.app-4F46E5?style=for-the-badge&logo=streamlit&logoColor=white)](https://breastwise-ai.streamlit.app/)

Live application: https://breastwise-ai.streamlit.app/

## Project overview

BreastWise is a course project for CSE431 Machine Learning at Daffodil International University. We compare eight tabular classifiers on the Wisconsin Diagnostic Breast Cancer (WDBC) dataset, check how the selected model responds to its 30 nuclear features through SHAP and permutation importance, and wrap the fitted pipeline inside a Streamlit educational web app.

Each prediction applies to a tabular benchmark record labeled benign (`B`) or malignant (`M`). This project is not a medical device. Nothing in the code, report, or web app is validated to diagnose, screen, guide treatment, or support patient care. The model outputs uncalibrated SVM margins, not clinical risk probabilities.

> BreastWise AI is an educational machine-learning prototype built using a public research dataset. It is not a medical device and must not be used to diagnose, screen, or guide treatment. Any health concern should be discussed with a qualified healthcare professional.

## Current status

All technical stages from data intake through the single held-out test run are complete and verified by automated tests. Formal teammate sign-offs on gates `G01` through `G08`, instructor clarifications in `docs/course_requirements.md`, and final presentation slides remain open.

| Stage | Target Date | Status and Verified Evidence |
|---|---|---|
| S01 | 17 Nov 2026 | Canonical scope brief lives in `docs/scope.md` and was marked Done in the 18 Nov tracker screenshot (instructor scope approval is user-reported). Role ownership (`docs/responsibility_matrix.csv`, `D02`) and open course-rule questions (`docs/course_requirements.md`, `D03`) keep Gate `G01` open. |
| S02 | 21 Nov 2026 | Official UCI WDBC archive (`DS001`, DOI `10.24432/C5DW2B`, `CC BY 4.0`) downloaded, SHA-256 verified, audited via `src/data/load_wdbc.py`, documented in `docs/dataset_card.md`, `docs/data_quality_audit.md`, and `docs/eda_observations.md`, and published as `notebooks/01_eda.ipynb` on Kaggle. Gate `G02` waits on M1 and M4 review sign-off. |
| S03 | 25 Nov 2026 | Locked 30-feature contract (`docs/feature_contract.md`), fixed 80/20 stratified holdout (`455` train / `114` test, `random_state = 42`, `SPLIT001`), training-only 5-fold stratified CV (`docs/evaluation_protocol_v1.md`), scaled and unscaled Scikit-learn pipelines (`src/preprocessing/pipelines.py`), and Kaggle notebook `notebooks/02_preprocessing.ipynb`. Gate `G03` waits on M4 sign-off. |
| S04 | 30 Nov 2026 | Hand-checked metric module (`src/evaluation/metrics.py`) and all eight required classifiers across six families (Logistic Regression, KNN, SVM, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, MLP Classifier) evaluated on identical training-only 5-fold CV with zero warnings and held-out test unopened (`reports/experiments/s04_baseline_runs.json`, `docs/baseline_comparison_s04.md`, `FIG07` to `FIG09`, `notebooks/03_baselines.ipynb`). Gate `G04` waits on peer review. |
| S05 | 04 Dec 2026 | Training-only 5-fold `GridSearchCV` across three families (`SVM` 50 trials, `Random Forest` 72 trials, `MLP Classifier` 48 trials; 170 trials, 850 fits, zero warnings). Global and local XAI on training data only (`SHAP 0.54.1` `PermutationExplainer` plus `permutation_importance`, `reports/explainability/XAI001_report.json`). Selected and froze `MOD-SVM-TUNE-01` (`StandardScaler + RBF-SVC`, `C = 5.0`, `gamma = 0.01`, `class_weight = 'balanced'`, CV ROC-AUC `0.9963`, Recall `0.9647`, Specificity `0.9895`) to `models/frozen/breastwise_selected_pipeline.joblib` (`0.0` reload parity) with executed `notebooks/04_tuning_and_explainability.ipynb`. Gates `G05` and `G06` wait on team review. |
| S06 | 08 Dec 2026 | Five-view Streamlit app (`app/app.py`: Overview, Predict, Result and XAI, Benchmarks, Dataset and Team) deployed live at https://breastwise-ai.streamlit.app/. Startup SHA-256 verification in `src/inference/predictor.py` fails closed on missing or altered files without training on startup. Enforces the 30-feature schema, processes CSVs in memory, includes synthetic `TAB03` median presets, supports Light and Dark modes, and passes `14/14` cases in `reports/app_tests/app_test_matrix.csv` (`0.0` UI-to-direct parity). Gate `G07` waits on an incognito live-URL check and peer review. |
| S07 | 10 Dec 2026 | Reconfirmed all four cryptographic hashes (`docs/final_test_authorization_s07.md`) and scored the locked held-out test set (`n_test = 114`: `72` Benign, `42` Malignant) once with `MOD-SVM-TUNE-01` at threshold `0.0` (`src/evaluation/run_s07_final_test.py`, `notebooks/05_final_heldout_evaluation.ipynb`), with zero post-test model or threshold changes. Held-out results (`EVAL_FINAL_TEST_S07.json`, `TAB12`, `TAB13`, `FIG13`, `FIG14`, `docs/final_test_evaluation_s07.md`): `TP = 41`, `FN = 1`, `TN = 72`, `FP = 0`; Accuracy `99.12%` (`113/114`, Wilson 95% CI `[0.9520, 0.9984]`); Malignant Precision `100.00%` (`41/41`, Wilson CI `[0.9143, 1.0000]`); Malignant Recall `97.62%` (`41/42`, Wilson CI `[0.8768, 0.9958]`); Specificity `100.00%` (`72/72`, Wilson CI `[0.9493, 1.0000]`); Malignant F1 `0.9880` (Bootstrap CI `[0.9630, 1.0000]`); ROC-AUC `0.9967` (Bootstrap CI `[0.9881, 1.0000]`). App Benchmarks view synced separately from CV; `35/35` repo unit tests pass. Gate `G08` waits on peer review, final report sign-off, presentation slides, and submission receipt. |

## Scope and deliverables

The project covers data verification and descriptive EDA on UCI WDBC, a fixed 80/20 stratified split with fold-local preprocessing pipelines, baseline comparisons across eight named classifiers, training-only hyperparameter tuning across three families, global and local explainability, a single held-out test run, and an educational Streamlit application backed by the frozen pipeline. The canonical scope sits in [docs/scope.md](./docs/scope.md), and the operating rules and dated steps are recorded in [BREASTWISE_RESEARCH_OPERATING_SYSTEM.md](./BREASTWISE_RESEARCH_OPERATING_SYSTEM.md) and [BREASTWISE_PROJECT_EXECUTION_BLUEPRINT.md](./BREASTWISE_PROJECT_EXECUTION_BLUEPRINT.md).

## Dataset policy

We use the official [UCI Wisconsin Diagnostic Breast Cancer dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) (DOI `10.24432/C5DW2B`, `CC BY 4.0`). Raw dataset files, derived row-level tables, and private prediction logs stay strictly inside the Git-ignored `data/` folder and are never committed or pushed. Source URLs, versions, and SHA-256 digests are recorded in `docs/dataset_card.md`.

No real patient records or personal identifiers are permitted in the app or demo. Interactive presets use synthetic aggregate class medians from `TAB03`, and uploaded CSVs stay in memory only.

## Paper and repository policy

Research manuscripts and report PDFs are excluded from Git commits and pushes until course sharing rules are confirmed. Project source code, notebooks, documentation, tests, aggregate tables, figures, and the verified frozen pipeline may be committed after checking data terms, privacy rules, and the staged-file list.

## Repository layout

```text
data/                 # local dataset files and private split/test logs (ignored by Git)
notebooks/            # five executed Kaggle-ready notebooks (01_eda through 05_final_heldout_evaluation)
src/                  # data loading, preprocessing, modeling, evaluation, XAI, and inference modules
models/               # frozen fitted pipeline artifact, manifest, and model registry
app/                  # Streamlit educational web application and readiness test matrix
reports/              # aggregate tables (TAB01-TAB13), figures (FIG01-FIG14), experiment & eval logs
docs/                 # scope, decisions, dataset card, protocols, audits, contributions, AI-use log
tests/                # automated unit, leakage, freeze, app, and final-evaluation tests (35 tests)
```

## Local run and test commands

Run these commands from the repository root using the project virtual environment (`.venv`):

```powershell
# Launch the five-view Streamlit educational prototype locally
.\.venv\Scripts\streamlit.exe run app\app.py

# Run the app parity, validation, fail-closed, and UI readiness matrix (14 cases)
.\.venv\Scripts\python.exe app\tests\run_app_test_matrix.py

# Run the full automated repository test suite (S02-S07: 35 tests)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

See [docs/app_spec.md](./docs/app_spec.md) for the application contract, input validation checks, synthetic demo presets, and runtime dependency files (`app/requirements.txt`, `app/requirements_streamlit.txt`).

## Team and responsible use

Group 05 has five members: Al-Javin Nishu (`232-15-226`), Akhtaruzzaman Anik (`232-15-252`), Alzubair Ahmed (`232-15-591`), Rayan Ahmed (`232-15-847`), and Nafis Sadiq (`232-15-895`). Member contributions are tracked in `docs/contributions.csv`, and all AI assistance is logged honestly by task and artifact in `docs/ai_use.md`.

## Publication note

A single-dataset course benchmark on 569 historical FNA records does not establish clinical validity or a standalone journal contribution. Any separate research paper would require an independent literature gap, external multi-site validation, supervisor approval, and formal review.

# BreastWise AI

**BreastWise: An Explainable Machine Learning-Based Breast Cancer Classification and Decision Support System**\
CSE431 Machine Learning · Fall 2026 · Group 05

[![Live Prototype](https://img.shields.io/badge/Live_Demo-breastwise--ai.streamlit.app-4F46E5?style=for-the-badge&logo=streamlit&logoColor=white)](https://breastwise-ai.streamlit.app/)

**Live Web Application:** https://breastwise-ai.streamlit.app/

## Project overview

BreastWise is a course project to compare machine-learning classifiers on the Wisconsin Diagnostic Breast Cancer (WDBC) tabular dataset, examine model behavior with explainability methods, and build an educational application around a saved fitted pipeline.

The prediction target is the benign/malignant label for a dataset record. This project is **not a medical device** and is not validated to diagnose, screen, guide treatment, or support patient-care decisions. Model scores are not clinical risk estimates.

> BreastWise AI is an educational machine-learning prototype built using a public research dataset. It is not a medical device and must not be used to diagnose, screen, or guide treatment. Any health concern should be discussed with a qualified healthcare professional.

## Current status

- **S01 (17 Nov — Scope & governance):** The single canonical scope document is `docs/scope.md` (marked Done in the team tracker screenshot received 2026-11-18; instructor scope approval is user-reported). Role ownership (`docs/responsibility_matrix.csv`, `D02`) and instructor rubric/AI-rule clarifications (`docs/course_requirements.md`, `D03`) remain `OPEN`, so Gate `G01` is `OPEN`.
- **S02 (21 Nov — Dataset & initial EDA):** Official UCI WDBC (`DS001`, DOI `10.24432/C5DW2B`, `CC BY 4.0`) verified by SHA-256 checksums, audited via `src/data/load_wdbc.py`, documented in `docs/dataset_card.md`, `docs/data_quality_audit.md`, and `docs/eda_observations.md`, and published as a Kaggle EDA notebook (`notebooks/01_eda.ipynb`, marked `Done` and `LINKED` in the team tracker). Gate `G02` awaits formal M1/M4 review sign-off.
- **S03 (25 Nov — Target contract, split & leakage-safe preprocessing):** Canonical 30-feature contract (`docs/feature_contract.md`), locked 80/20 stratified holdout (`455` train / `114` held-out test, seed `42`) + training-only 5-fold Stratified CV (`docs/evaluation_protocol_v1.md`, `SPLIT001`), model-specific leakage-safe Scikit-learn `Pipeline` factory (`src/preprocessing/pipelines.py`), and published Kaggle preprocessing notebook (`notebooks/02_preprocessing.ipynb`, marked `Done` and `LINKED` in the team tracker). Gate `G03` awaits formal M4 audit sign-off.
- **S04 (30 Nov — Eight baseline models across 6 families):** Hand-verified metric contract (`src/evaluation/metrics.py`), explicit baseline configurations for all 8 required classifiers evaluated under identical training-only 5-fold CV (`reports/experiments/s04_baseline_runs.json`, `docs/baseline_comparison_s04.md`, `reports/figures/FIG07`–`FIG09`, `0` warnings, held-out test unopened), and Kaggle baseline notebook (`notebooks/03_baselines.ipynb`, executed on Kaggle). Gate `G04` awaits public tracker link record and team review.
- **S05 (04 Dec — Hyperparameter tuning, explainability & pre-test freeze):** Preregistered 5-fold CV tuning across 3 distinct families (`SVM` 50 trials, `Random Forest` 72 trials, `MLP Classifier` 48 trials = 170 trials, `0` warnings), global + local XAI (`SHAP 0.54.1` PermutationExplainer + Permutation Importance on training reference only, `reports/explainability/XAI001_report.json`), deterministic pre-test selection & serialization of `MOD-SVM-TUNE-01` (`models/frozen/breastwise_selected_pipeline.joblib`, CV ROC-AUC `0.9963`, Recall `0.9647`, Specificity `0.9895`, `0.0` reload parity), `17/17` passing unit tests, and Kaggle-ready notebook (`notebooks/04_tuning_and_explainability.ipynb`). Gates `G05`/`G06` await Kaggle public URL upload and team review before opening held-out test (`STEP-042`).
- **S06 (08 Dec — Working educational application):** Five-view Streamlit prototype (`app/app.py`: **Home**, **Predict**, **Result**, **Performance**, **Dataset / About**) deployed live at https://breastwise-ai.streamlit.app/ and backed by the hash-verified frozen pipeline wrapper (`src/inference/predictor.py`, fail-closed on missing or SHA-256-mismatched artifacts, never training on startup), strict 30-feature & in-memory CSV validation, synthetic `TAB03` aggregate-median demo presets, prominent approved non-clinical disclaimer, `14/14` passing app readiness matrix cases (`reports/app_tests/app_test_matrix.csv`, `0.0` direct-vs-UI parity), and full Light/Dark theme support. Gate `G07` awaits incognito live-URL check and peer review.
- **S07 (10 Dec — Final confirmatory held-out test):** After cryptographic reconfirmation of all four pre-test freeze hashes (`docs/final_test_authorization_s07.md`), frozen `MOD-SVM-TUNE-01` (SHA-256 `230A42D47A0F…`, threshold `0.0`) was evaluated **once** on the locked held-out test set (`n_test = 114`: `72 B`, `42 M`) via `src/evaluation/run_s07_final_test.py` and executed end-to-end in Kaggle-ready `notebooks/05_final_heldout_evaluation.ipynb` (`0` errors, `0.0` direct-vs-wrapper parity, zero post-test model or threshold changes). Results (`reports/evaluation/EVAL_FINAL_TEST_S07.json`, `TAB12`–`TAB13`, `FIG13`–`FIG14`, `docs/final_test_evaluation_s07.md`): **`TP=41, FN=1, TN=72, FP=0`**, **Accuracy `99.12%`** (`113/114`, Wilson 95% CI `[0.9520, 0.9984]`), **Malignant Precision `100.00%`** (`41/41`, Wilson CI `[0.9143, 1.0000]`), **Malignant Recall `97.62%`** (`41/42`, Wilson CI `[0.8768, 0.9958]`), **Specificity `100.00%`** (`72/72`, Wilson CI `[0.9493, 1.0000]`), **Malignant F1 `0.9880`** (Bootstrap CI `[0.9630, 1.0000]`), **ROC-AUC `0.9967`** (Bootstrap CI `[0.9881, 1.0000]`). Registered final test results are synced cleanly into `app/app.py` strictly separated from Training-Only 5-Fold CV, and **`35/35`** repo unit tests pass (`tests/test_final_evaluation_s07.py`). Gate `G08` remains `OPEN` pending team review, Final Course Report (`STEP-045`), Presentation Slides (`STEP-046`), and final submission receipt.

## Planned course work

- Verify the official WDBC source, file schema, label mapping, terms, and data quality.
- Perform descriptive EDA and document the observations without clinical or causal overclaims.
- Create a stratified, leakage-controlled split and preprocessing pipelines.
- Compare the eight required estimators: Logistic Regression, K-Nearest Neighbours, Support Vector Machine, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, and MLP Classifier.
- Tune at least three models using cross-validation on training data only.
- Report accuracy, malignant precision and recall/sensitivity, specificity, F1-score, and ROC-AUC with clear class/threshold definitions.
- Provide global and local explainability evidence where feasible.
- Build and test an educational app that loads the complete fitted preprocessing-plus-model pipeline.
- Prepare the course report, presentation, contribution record, AI-use declaration, and reproducible evidence.

These are planned deliverables, not completed results. The single [topic and problem scope document](./docs/scope.md) is in this repository. The [Research Operating System](./BREASTWISE_RESEARCH_OPERATING_SYSTEM.md) and [Project Execution Blueprint](./BREASTWISE_PROJECT_EXECUTION_BLUEPRINT.md) define the governance rules and dated execution steps.

## Dataset policy

The planned dataset is the [UCI Wisconsin Diagnostic Breast Cancer dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic). Verify the actual download and its terms before analysis. Dataset files, derived tables, and row-level records are not committed or pushed. Keep permitted local copies under the ignored `data/` directory and record source/version/hash in the dataset card.

Do not add real patient records or identifiers to the classroom demo. Use only permitted public benchmark records or synthetic/demo inputs. Do not redistribute dataset files unless their terms explicitly permit it.

## Paper and repository policy

Research-paper/manuscript files are excluded from commits and pushes. Project code, plans, documentation, app source, notebooks, and other permitted artifacts may be committed and pushed after checking data terms, privacy, and the staged-file list. Whether the CSE431 course report PDF is included under the “paper” exclusion is still an open decision; do not stage report PDFs until that is resolved.

## Planned repository layout

```text
data/                 # local dataset files; ignored by Git
notebooks/            # EDA and experiment notebooks
src/                  # ingestion, preprocessing, models, evaluation, XAI, inference
models/               # approved fitted-pipeline artifacts and metadata
app/                  # educational application and app checks
reports/              # permitted figures, tables, experiments, and evaluation evidence
docs/                 # decisions, dataset card, protocols, contributions, AI-use log
```

The project structure and environment may change after the team confirms the setup in STEP-004. Do not assume a training command or app command exists until it is documented here and verified from a clean environment.

## Verified local run & test commands

Run from the repository root using the project virtual environment (`.venv`):

```powershell
# Launch the five-view Streamlit educational prototype locally
.\.venv\Scripts\streamlit.exe run app\app.py

# Run the S06 app parity, validation, fail-closed, and UI readiness matrix
.\.venv\Scripts\python.exe app\tests\run_app_test_matrix.py

# Run the full automated repository test suite (S02-S07: 35 tests)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

See [docs/app_spec.md](./docs/app_spec.md) for the application contract, input validation policy, synthetic demo presets, and runtime dependency alignment (`app/requirements_streamlit.txt`).

## Team and responsible use

The team has five members. Confirm model-level ownership as a team before implementation; the original role proposals assigned some models differently. Log actual contributions with evidence. Confirm the instructor's current AI-use rule and declare any AI assistance accurately.

## Publication note

The course comparison does not by itself establish a novel Q1-journal contribution or clinical validity. Any separate paper requires a literature-supported research gap, an appropriate data/validation design, supervisor and author approval, and a separate go/no-go review. Journal acceptance cannot be guaranteed.

# Project Decision Log

Record actual evidence and approvals. An open row is not a decision and does not authorize dependent work.

## D01 — Topic/scope submission status and deadline route

- **Question:** What are the exact submission time, course-channel route, evidence link, and instructor acceptance status for the 17 November 2026 topic/scope milestone?
- **Status:** SCOPE SUBMISSION EVIDENCED; instructor approval reported by user on 18 Nov 2026. Exact submission time, link destinations, and direct approval evidence are not recorded.
- **Owner:** M1 (Al-Javin Nishu), with all members confirming their records.
- **Evidence checked:** User-provided tracker screenshot received in chat on 18 Nov 2026 shows the 17 Nov “Problem statement / scope Doc” milestone marked “Done” with “Problem Statement Link” and “Github Link” labels. The user also reports that the instructor approved the scope. The actual link destinations, submission date/time, and direct approval record are not attached or independently checked.
- **Current artifact:** `docs/scope.md` is the canonical merged scope document. It is not proof of submission or approval.
- **Next action:** M1 preserves the actual evidence URLs, submission time, and approval record in the shared tracker if required. Keep the approval identified as user-reported until a direct record is linked.
- **Due:** Immediately (the official milestone date is 17 Nov 2026; exact time is not stated in the planning documents).
- **Blocks:** Marking G01 PASS until its remaining role, course-rule/deadline, and repository criteria are verified. STEP-001 is recorded complete from the tracker screenshot; instructor approval is user-reported, not independently verified.

## D02 — Model ownership and task distribution
- **Question:** How will the five members resolve the conflicting source proposals for LR/KNN/SVM and MLP, and who owns implementation, tuning, review, reporting, backups, and presentation sections?
- **Status:** OPEN — a workload-balanced proposal is drafted; explicit agreement from all five members has not been recorded.
- **Owner:** All five members; M1 (Al-Javin Nishu) records the decision.
- **Evidence checked:** OS RF15/RF16 and Sections 11.1–11.3; the execution blueprint STEP-002. The course guide assigns LR/KNN/SVM to M2 and MLP/tuning/evaluation to M4; the team plan assigns LR/KNN/SVM to M4 and MLP to M5. The OS recommendation separates model implementation from cross-model tuning/evaluation.
- **Proposed artifact:** `docs/responsibility_matrix.csv`; see `docs/STEP-002_role_reconciliation.md`. Every row is explicitly provisional until team agreement.
- **Proposal:** M2 implements LR/KNN/SVM and the shared preprocessing contract; M3 implements the four tree/ensemble models; M5 implements MLP, XAI, and application integration; M4 coordinates tuning and owns common metrics/evaluation; M1 coordinates source/scope/EDA and report integration. Independent reviewers and backups are assigned in the matrix.
- **Next action:** Obtain an explicit approve/change response from each of M1–M5. Record the date, each response, any reassignment and rationale; then publish the agreed matrix. Do not infer consent from silence or from the instructor's scope approval.
- **Due:** Official target 17 Nov 2026 has passed. Recovery target: 18 Nov 2026, not a replacement official deadline.
- **Blocks:** STEP-002 completion and model-implementation ownership. Reassess G01 only after D02 is resolved and the other gate criteria are evidenced.

## D03 — Current rubric, AI policy, and submission instructions
- **Question:** Do the latest instructor rubric and course announcements change the historical guide requirements, and what exact report, presentation, AI-use, app-demo, and submission rules apply?
- **Status:** OPEN — historical requirements are captured; the current authoritative rubric and instructor answers have not been provided or independently checked.
- **Owner:** M1 (Al-Javin Nishu) with all five members reviewing; instructor is the authority for course interpretation.
- **Evidence checked:** OS RF11–RF13 and D03/D10/D12/D13 summarize the course guide and team schedule read during planning. The original PDFs were removed at the user's request. No current rubric/announcement or instructor reply is linked in this workspace.
- **Current artifact:** `docs/course_requirements.md` separates historical source-backed requirements from unanswered current questions.
- **Next action:** M1 checks the current course channel or asks the instructor the listed questions; records the exact answer/source/date and has all five members confirm their understanding. Keep unanswered items OPEN.
- **Due:** Official STEP-003 target 17 Nov 2026 has passed. Recovery target: 18 Nov 2026, not a replacement official deadline.
- **Blocks:** STEP-003 completion; G01 course-rule confirmation; decisions about report format, AI declaration/threshold, app deployment, and final upload route/time.

## D04 — Dataset retrieval, provenance, license, and storage boundary
- **Question:** What is the exact official WDBC source, file identity/hash, license/redistribution status, representation contract, and local vs public storage rule?
- **Status:** VERIFIED LOCALLY — awaiting M1/M4 peer sign-off and Kaggle public EDA URL attachment.
- **Owner:** M1 (Al-Javin Nishu) coordination / M2 (Akhtaruzzaman Anik) technical verification on 2026-11-21.
- **Evidence checked:** Official UCI dataset page (`https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic`), official archive (`breast+cancer+wisconsin+diagnostic.zip`, SHA-256 `BC154869EF13F753F9E2B5A17E248CFE1BA4B6721DB7C4DA9F4880E40B05D3AF`), extracted `wdbc.data` (SHA-256 `D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A`), `wdbc.names` (SHA-256 `840E04E3F20F8A5B326892F3B9CBC01C4CD6F7E6C597630B701EF6C0AC79F5EF`), UCI API metadata (`id=17`, DOI `10.24432/C5DW2B`), and cross-check copy `uci_data.csv` (SHA-256 `3487B754FF02C93CDC8A18AFAFE223961D9CFBFDB932E57483E52581042767D7`).
- **Decision:** Use official headerless `wdbc.data` (DS001) as the canonical immutable raw input stored locally in Git-ignored `data/raw/` (read-only). License verified from UCI page as Creative Commons Attribution 4.0 International (`CC BY 4.0`). Project repository policy remains stricter: raw dataset files and row-level records are excluded from GitHub commits/pushes. The Kaggle EDA notebook (`notebooks/01_eda.ipynb`) downloads the official UCI zip directly at runtime and verifies exact SHA-256 digests instead of using an unofficial Kaggle mirror CSV.
- **Current artifacts:** `docs/dataset_card.md`, `docs/data_quality_audit.md`, `docs/eda_observations.md`, `src/data/load_wdbc.py`, `src/data/run_s02_audit_and_eda.py`, `notebooks/01_eda.ipynb`.
- **Next action:** Verify public accessibility of `https://www.kaggle.com/code/akhtaruzzamananik/breastwise-ai-wdbc-initial-eda-cse431-group-05` in a signed-out/incognito browser session, confirm tracker submission, and complete M1/M4 review to close G02.
- **Due:** Official S02 milestone date 21 Nov 2026.
- **Blocks:** Marking G02 PASS until M1/M4 review and public evidence URL verification are recorded.

## D05 — Holdout split ratio, random seed, CV design, scoring objective, and threshold convention
- **Question:** What exact train/test proportion, random seed, training-only CV folds, primary selection score, and operating threshold apply across all eight models?
- **Status:** IMPLEMENTED & PREREGISTERED (`EVAL_PROTO_V1`) — awaiting M4 technical sign-off and team confirmation.
- **Owner:** M2 (Akhtaruzzaman Anik) implementation / M4 (Rayan Ahmed) review.
- **Evidence checked:** Verified `DS001` class counts (`357 B` [62.74%] / `212 M` [37.26%], `N = 569`); OS Sections 5.2, 7.1, 7.2, Appendix D.
- **Decision:** Lock **80/20 stratified holdout** (`455` train: `285 B`, `170 M`; `114` held-out test: `72 B`, `42 M`) with `random_state = 42` (`SPLIT001`, manifest SHA-256 `DEE752B21F22A83F1F4C175A84568C7AD87F8BFFE0419EFD2D247BC117A44706`); **5-fold `StratifiedKFold`** (`shuffle=True, random_state=42`) on training data only; Malignant (`M = 1`) as positive class; default operating threshold `0.50` (any threshold study strictly inside training CV); report all six required metrics (Accuracy, Malignant Precision, Malignant Recall/Sensitivity, Specificity, Malignant F1, ROC-AUC) with confusion counts and denominators.
- **Current artifacts:** `docs/feature_contract.md`, `docs/evaluation_protocol_v1.md`, `src/preprocessing/contract.py`, `src/preprocessing/split.py`, `reports/splits/SPLIT001_summary.json`, Kaggle notebook (`https://www.kaggle.com/code/akhtaruzzamananik/breastwise-ai-leakage-safe-preprocessing-split`).
- **Next action:** Verify public accessibility of the Kaggle notebook in an incognito session, paste into course tracker, and obtain M4 audit sign-off + five-member acknowledgment before locking G03 PASS.
- **Due:** Official S03 milestone date 25 Nov 2026.
- **Blocks:** Marking G03 PASS until M4 audit is recorded.

## D06 — Data cleaning, outlier retention, and class-imbalance handling
- **Question:** How will missing values, duplicates, zero-concavity rows, right-skewed outliers, and moderate class imbalance be handled in modeling pipelines?
- **Status:** IMPLEMENTED IN S03 PIPELINES — awaiting M1/M4 review sign-off.
- **Owner:** M2 (Akhtaruzzaman Anik) / M1 & M4 review.
- **Evidence checked:** `docs/data_quality_audit.md` (`0` missing/sentinel/non-finite/negative values; `0` duplicate IDs/rows/vectors; `13` valid zero-concavity Benign rows; right-skewed tails in `area_se`/`area_worst`; `1.68 : 1` B:M ratio).
- **Decision:** Retain all `569` verified rows unmodified (`569 -> 569`); do not delete or clip statistical outliers; do not apply global imputation (enforce strict non-finite rejection via `FeatureContractValidator`); never rebalance or resample held-out test records; apply `StandardScaler` strictly inside training-fold Scikit-learn `Pipeline` for scale-sensitive families (`LR`, `KNN`, `SVM`, `MLP`) and keep tree/ensemble branches (`Decision Tree`, `Random Forest`, `Extra Trees`, `Gradient Boosting`) unscaled. Any optional `class_weight="balanced"` comparison stays strictly within training-only CV.
- **Current artifacts:** `src/preprocessing/pipelines.py`, `docs/leakage_audit_s03.md`, `notebooks/02_preprocessing.ipynb`.
- **Next action:** M4 signs off during G03 audit.
- **Due:** Official S03 milestone date 25 Nov 2026.
- **Blocks:** Marking G03 PASS until review is recorded.

## D07 — Explicit baseline model settings and provisional tuning shortlist
- **Question:** What explicit baseline configurations cover all eight required classifiers across at least five families, and which models are recommended for training-only CV tuning in S05?
- **Status:** BASELINES EXECUTED (`RUN001`–`RUN008`, training-only 5-fold CV) — awaiting team/M4 approval of S05 tuning search spaces before STEP-027.
- **Owner:** Model owners & M4 (Rayan Ahmed); executed via unified protocol by M2 on 2026-11-30.
- **Evidence checked:** `reports/experiments/s04_baseline_runs.json`, `reports/tables/TAB07_baseline_cv_comparison.csv`, `tests/test_metrics_and_baselines.py` (`14/14` tests passed).
- **Decision:** Register explicit baseline configurations with `random_state = 42` for all 8 required models across 6 families (`LR`, `KNN`, `SVM` [raw `decision_function` margin, no silent Platt scaling], `Decision Tree`, `Random Forest`, `Extra Trees`, `Gradient Boosting`, `MLP (64, 32) max_iter=500`). Keep held-out test (`n = 114`) strictly unopened. Provisionally shortlist **SVM**, **Random Forest**, and **MLP Classifier** for Stage S05 training-only CV hyperparameter tuning (subject to team confirmation at STEP-027).
- **Current artifacts:** `src/evaluation/metrics.py`, `src/models/baselines.py`, `src/models/run_s04_baselines.py`, `models/registry/model_registry.csv`, `docs/baseline_comparison_s04.md`, `notebooks/03_baselines.ipynb`.
- **Next action:** Publish `notebooks/03_baselines.ipynb` publicly on Kaggle, update course tracker (`Mon, 30 Nov`), and confirm S05 tuning spaces with M4/team.
- **Due:** Official S04 milestone date 30 Nov 2026.
- **Blocks:** Marking G04 PASS until Kaggle evidence URL check and M3/M4/M5 peer review are recorded.

## D08 — Explainability method, training-only background, local case rule, and caveats
- **Question:** Which explainability methods, background partition, local case-selection policy, and interpretation caveats apply to the frozen pipeline?
- **Status:** IMPLEMENTED (`XAI001`) — awaiting M4/M5 peer review sign-off.
- **Owner:** M5 (Nafis Sadiq) / M2 & M4 review; executed 2026-12-04.
- **Evidence checked:** `reports/explainability/XAI001_report.json`, `reports/tables/TAB11_global_xai_importance.csv`, `reports/figures/FIG11_global_xai_importance.png`, `reports/figures/FIG12_local_shap_cases.png`.
- **Decision:** Compute global and local explanations strictly on training data (`X_train`, `n=455`) using `shap.PermutationExplainer` (`50` training background rows, `120` stratified training evaluation rows, `max_evals=500`, `seed=42`) paired with `sklearn.inspection.permutation_importance` (`20` repeats, `scoring='roc_auc'`). Select 3 local cases deterministically from training OOF predictions (canonical Benign median, canonical Malignant median, and threshold-nearest OOF error), omit raw WDBC IDs publicly, verify exact 30-feature contract alignment, and disclose multicollinearity sharing + non-causal caveats.
- **Current artifacts:** `src/explainability/xai.py`, `docs/tuning_and_xai_s05.md`, `reports/explainability/XAI001_report.json`.
- **Next action:** M4 and M5 verify mapping and caveats before closing G05 PASS.
- **Due:** Official S05 milestone date 04 Dec 2026.
- **Blocks:** Closing G05 PASS until peer review is recorded.

## D09 — Probability calibration, operating threshold, and pre-test candidate freeze
- **Question:** Which candidate model is frozen before final test access, what score interface and operating threshold apply, and is probability calibration claimed?
- **Status:** FROZEN (`FREEZE001`, `MOD-SVM-TUNE-01`) — awaiting five-member sign-off and M4 review before final held-out test (`STEP-042`).
- **Owner:** M4 (Rayan Ahmed) / all five members approve.
- **Evidence checked:** `reports/experiments/s05_tuning_ledger.json`, `reports/tables/TAB09_tuning_before_after_comparison.csv`, `reports/tables/TAB10_all_candidates_cv_ranking.csv`, `models/frozen/freeze_manifest.json`.
- **Decision:** Freeze **`MOD-SVM-TUNE-01`** (RBF SVM `C=5.0, gamma=0.01, class_weight='balanced'` inside `StandardScaler` Pipeline) on training-only CV evidence (`ROC-AUC = 0.9963`, `Recall = 0.9647`, `Specificity = 0.9895`, `F1 = 0.9732`, `6 FN / 3 FP`, `0` warnings). Use native `decision_function` margin at threshold `0.0` (avoiding deprecated silent `SVC(probability=True)` Platt scaling). Probability calibration was **not** performed; outputs are documented as uncalibrated decision margins (`not clinical risk probabilities`). Held-out `X_test` (`n=114`) remains unopened.
- **Current artifacts:** `models/frozen/breastwise_selected_pipeline.joblib` (SHA-256 `230A42D47A0F5BBAE0224B9A2B0E4251D3B2BF9A9C2FA490DC4344D2A4CFB4AC`), `models/frozen/freeze_manifest.json`, `src/models/freeze.py`.
- **Next action:** Complete Kaggle S05 publication, tracker submission (`Fri, 04 Dec`), and five-member G05/G06 sign-off before S06 app & S07 final test.
- **Due:** Official S05 milestone date 04 Dec 2026.
- **Blocks:** Opening held-out test (`STEP-042`) until team/M4 freeze sign-off is recorded.

## D13 — Application framework, deployment mode, and pre-test performance-view policy
- **Question:** Which application framework, inference/validation architecture, local vs hosted demo strategy, and pre-test metric display policy apply to the Stage S06 working application?
- **Status:** IMPLEMENTED & VERIFIED LOCALLY (`APP_READINESS_S06`) — awaiting M1/M4/M5 human review, clean second-environment launch check, and optional hosted URL verification.
- **Owner:** M5 (Nafis Sadiq) / M2 (Akhtaruzzaman Anik) implementation on 2026-12-08; M1 & M4 review.
- **Evidence checked:** `docs/app_spec.md`, `src/inference/predictor.py`, `app/app.py`, `tests/test_app_and_inference.py`, `reports/app_tests/app_test_matrix.csv` (`14/14` PASS), `reports/app_tests/s06_app_readiness_report.json`.
- **Decision:** Build the five-view educational prototype (`Home`, `Predict`, `Result`, `Performance`, `Dataset / About`) in **Streamlit (`1.68.0`)** loading the exact serialized frozen `MOD-SVM-TUNE-01` pipeline (`models/frozen/breastwise_selected_pipeline.joblib`) with startup SHA-256 verification and fail-closed error handling (never training on startup). Enforce strict 30-feature validation and in-memory CSV parsing without persistence or logging, provide synthetic educational presets strictly from aggregate class medians in `TAB03`, display the approved non-clinical disclaimer prominently on interactive views, and restrict **Performance** strictly to registered Training-Only 5-Fold CV metrics with an explicit *Held-Out Test Pending* notice until `STEP-042`/`STEP-043`. Use verified local execution (`streamlit run app/app.py`) as the primary reproducible demo route (with optional Streamlit Community Cloud hosting verified separately if used).
- **Current artifacts:** `src/inference/predictor.py`, `app/app.py`, `app/assets/disclaimer.txt`, `app/requirements.txt`, `app/requirements_streamlit.txt`, `.streamlit/config.toml`, `app/tests/run_app_test_matrix.py`, `tests/test_app_and_inference.py`, `reports/app_tests/app_test_matrix.csv`, `reports/app_tests/s06_app_readiness_report.json`, `docs/app_spec.md`, live deployment `https://breastwise-ai.streamlit.app/`.
- **Next action:** Verify public accessibility and live prediction parity on `https://breastwise-ai.streamlit.app/` in an incognito session, update course tracker (`Tue, 08 Dec | Working application`), and obtain teammate review to close G07 PASS.
- **Due:** Official S06 milestone date 08 Dec 2026.
- **Blocks:** Marking G07 PASS until peer review and clean second-environment/demo check are recorded.

## D14 — Final confirmatory held-out test outcome and no post-test modification confirmation
- **Question:** What were the results of the single confirmatory held-out test evaluation (`STEP-043`) on `SPLIT001` (`n_test = 114`), and were any model parameters, features, or thresholds modified afterward?
- **Status:** COMPLETED & VERIFIED (`EVAL_FINAL_TEST_S07`) — awaiting M1/M3/M4/M5 human review and final course report/presentation (`STEP-045`/`STEP-046`) to close G08.
- **Owner:** M4 (Rayan Ahmed) / M2 (Akhtaruzzaman Anik) execution on 2026-12-10; all five members review.
- **Evidence checked:** `docs/final_test_authorization_s07.md`, `reports/evaluation/EVAL_FINAL_TEST_S07.json`, `reports/tables/TAB12_final_heldout_test_metrics.csv`, `reports/tables/TAB13_final_test_error_summary.csv`, `reports/figures/FIG13_final_test_confusion_and_roc.png`, `reports/figures/FIG14_cv_vs_final_test_comparison.png`, `notebooks/05_final_heldout_evaluation.ipynb`, `tests/test_final_evaluation_s07.py`.
- **Decision:** After reconfirming all four cryptographic hashes (`STEP-042`), execute the single confirmatory held-out test run on `n_test = 114` (`72 B`, `42 M`) using frozen `MOD-SVM-TUNE-01` (SHA-256 `230A42D47A0F5BBAE0224B9A2B0E4251D3B2BF9A9C2FA490DC4344D2A4CFB4AC`) at threshold `0.0`. Recorded results: **`TP=41, FN=1, TN=72, FP=0`**, **Accuracy `0.9912`** (`113/114`, Wilson 95% CI `[0.9520, 0.9984]`), **Malignant Precision `1.0000`** (`41/41`, Wilson CI `[0.9143, 1.0000]`), **Malignant Recall `0.9762`** (`41/42`, Wilson CI `[0.8768, 0.9958]`), **Specificity `1.0000`** (`72/72`, Wilson CI `[0.9493, 1.0000]`), **Malignant F1 `0.9880`** (Bootstrap 95% CI `[0.9630, 1.0000]`), **ROC-AUC `0.9967`** (Bootstrap 95% CI `[0.9881, 1.0000]`), with `0.0` direct-vs-wrapper parity. Confirm **zero post-test model or threshold changes** (`model_modified_after_test = false`, `threshold_modified_after_test = false`), sync registered final test results cleanly into `app/app.py` strictly separated from Training-Only 5-Fold CV, and keep row-level predictions exclusively in Git-ignored `data/processed/`.
- **Current artifacts:** `docs/final_test_authorization_s07.md`, `docs/final_test_evaluation_s07.md`, `src/evaluation/run_s07_final_test.py`, `src/evaluation/build_s07_notebook.py`, `notebooks/05_final_heldout_evaluation.ipynb`, `reports/evaluation/EVAL_FINAL_TEST_S07.json`, `reports/tables/TAB12`–`TAB13`, `reports/figures/FIG13`–`FIG14`, `tests/test_final_evaluation_s07.py`.
- **Next action:** Push S07 artifacts to GitHub (auto-updating `https://breastwise-ai.streamlit.app/`), link evidence in Google Sheet Row 36 (`Final testing | Thu, 10 Dec`), and complete Final Course Report (`STEP-045`) and Presentation Slides (`STEP-046`).
- **Due:** Official S07 Final testing date 10 Dec 2026.
- **Blocks:** Closing G08 PASS until peer review, report PDF, presentation slides, and final submission receipt are completed.

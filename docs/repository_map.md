# Repository Map — BreastWise AI

**Last updated:** 2026-12-10 (Asia/Dhaka)  
**Policy reference:** `BREASTWISE_RESEARCH_OPERATING_SYSTEM.md` Section 2 & Appendix B

| Canonical OS Artifact | Actual Workspace Path | Git Tracking Status |
|---|---|---|
| Project scope brief (T01) | `docs/scope.md` | Tracked |
| Decision log (T02) | `docs/decisions.md` | Tracked |
| Responsibility matrix (STEP-002) | `docs/responsibility_matrix.csv` | Tracked (draft) |
| Course requirements register (STEP-003) | `docs/course_requirements.md` | Tracked (draft) |
| Milestone evidence tracker | `docs/milestone_evidence.csv` | Tracked |
| Gate register | `docs/gates.csv` | Tracked |
| Contribution register | `docs/contributions.csv` | Tracked |
| AI-use declaration log | `docs/ai_use.md` | Tracked |
| Dataset card (T03 / STEP-005) | `docs/dataset_card.md` | Tracked |
| Data-quality audit (T04 / STEP-007–008) | `docs/data_quality_audit.md` | Tracked |
| Bounded EDA observations (STEP-010) | `docs/eda_observations.md` | Tracked |
| Immutable raw UCI WDBC files | `data/raw/` (`wdbc.data`, `wdbc.names`, zip) | **Ignored by Git (`.gitignore`)** |
| Read-only dataset loader & validator | `src/data/load_wdbc.py` | Tracked |
| Reproducible S02 audit & figure script | `src/data/run_s02_audit_and_eda.py` | Tracked |
| Kaggle-compatible EDA notebook | `notebooks/01_eda.ipynb` | Tracked |
| Aggregate S02 tables (no row-level data/IDs) | `reports/tables/TAB01`–`TAB04`, `s02_audit_report.json` | Tracked |
| S02 EDA figures | `reports/figures/FIG01`–`FIG04` (+ `FIG03b`) | Tracked |
| Target & feature contract (STEP-012) | `docs/feature_contract.md` | Tracked |
| Preregistered evaluation protocol (T05 / STEP-013) | `docs/evaluation_protocol_v1.md` | Tracked |
| S03 leakage audit report (STEP-017) | `docs/leakage_audit_s03.md` | Tracked |
| Private row-level split manifest (`SPLIT001`) | `data/processed/split_SPLIT001_manifest.csv` | **Ignored by Git (`.gitignore`)** |
| Public aggregate split summary (`SPLIT001`) | `reports/splits/SPLIT001_summary.json` | Tracked |
| Preprocessing contract, split & pipeline factory | `src/preprocessing/` (`contract.py`, `split.py`, `pipelines.py`, `run_s03_preprocessing_audit.py`) | Tracked |
| Kaggle-ready preprocessing notebook | `notebooks/02_preprocessing.ipynb` | Tracked |
| S03 verification tables & figures | `reports/tables/TAB05`–`TAB06`, `s03_leakage_audit_report.json`; `reports/figures/FIG05`–`FIG06` | Tracked |
| Binary metric contract (STEP-024) | `src/evaluation/metrics.py` | Tracked |
| Eight baseline model registry & runner (STEP-018–026) | `src/models/` (`baselines.py`, `run_s04_baselines.py`, `build_baselines_notebook.py`); `models/registry/model_registry.csv` | Tracked |
| Baseline comparison record & Kaggle notebook | `docs/baseline_comparison_s04.md`; `notebooks/03_baselines.ipynb` | Tracked |
| S04 experiment logs, tables & figures | `reports/experiments/s04_baseline_runs.json`; `reports/tables/TAB07`–`TAB08`; `reports/figures/FIG07`–`FIG09` | Tracked |
| S05 tuning, XAI & pre-test freeze modules | `src/models/` (`tuning.py`, `freeze.py`, `run_s05_tuning_and_xai.py`, `build_s05_notebook.py`); `src/explainability/xai.py` | Tracked |
| Frozen selected pipeline & manifest (`G06`) | `models/frozen/breastwise_selected_pipeline.joblib`, `models/frozen/freeze_manifest.json` | Tracked |
| S05 report, trials, XAI JSON & Kaggle notebook | `docs/tuning_and_xai_s05.md`; `notebooks/04_tuning_and_explainability.ipynb`; `reports/experiments/s05_*`; `reports/explainability/XAI001_report.json` | Tracked |
| S05 tables & figures | `reports/tables/TAB09`–`TAB11`; `reports/figures/FIG10`–`FIG12` | Tracked |
| S06 app specification & readiness docs | `docs/app_spec.md` | Tracked |
| Hash-verified inference & validation wrapper | `src/inference/` (`__init__.py`, `predictor.py`) | Tracked |
| Five-view Streamlit educational prototype | `app/app.py`, `app/assets/disclaimer.txt`, `app/requirements.txt`, `app/requirements_streamlit.txt`, `.streamlit/config.toml` | Tracked |
| S06 app readiness matrix & JSON report | `app/tests/run_app_test_matrix.py`; `reports/app_tests/app_test_matrix.csv`, `reports/app_tests/s06_app_readiness_report.json` | Tracked |
| S07 pre-test authorization & final evaluation report (`STEP-042`–`044`) | `docs/final_test_authorization_s07.md`, `docs/final_test_evaluation_s07.md` | Tracked |
| S07 confirmatory evaluation runner & notebook builder | `src/evaluation/run_s07_final_test.py`, `src/evaluation/build_s07_notebook.py` | Tracked |
| Kaggle-ready final held-out evaluation notebook | `notebooks/05_final_heldout_evaluation.ipynb` | Tracked |
| S07 final test report, tables & publication figures | `reports/evaluation/EVAL_FINAL_TEST_S07.json`; `reports/tables/TAB12`–`TAB13`; `reports/figures/FIG13`–`FIG14` | Tracked |
| Private row-level S07 held-out test predictions | `data/processed/s07_final_test_predictions_private.csv` | **Ignored by Git (`.gitignore`)** |
| Live Streamlit app verification screenshots | `reports/app_screenshots/APP01`–`APP07` | Tracked |
| CSE431 Final Report PDF builder & local deliverable | `src/reporting/build_final_report_pdf.py`; `reports/final_report/BreastWise_CSE431_Final_Report_Group05.pdf` | Script tracked; **PDF kept local (excluded per PDF policy)** |
| Automated unit, leakage, app & final-eval tests | `tests/test_wdbc_intake.py`, `tests/test_preprocessing.py`, `tests/test_metrics_and_baselines.py`, `tests/test_s05_tuning_xai_freeze.py`, `tests/test_app_and_inference.py`, `tests/test_final_evaluation_s07.py` | Tracked |
| Environment lock / dependencies | `requirements.txt`, `app/requirements.txt`, `app/requirements_streamlit.txt` | Tracked |

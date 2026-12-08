# BreastWise AI — Educational Application Specification & Readiness Record (Stage S06)

**Project:** BreastWise: An Explainable Machine Learning-Based Breast Cancer Classification and Decision Support System  
**Course:** CSE431 Machine Learning · Fall 2026 · Group 05  
**Stage / Steps:** S06 (`STEP-036` to `STEP-041`, Gate `G07`)  
**Date:** 2026-12-08 (Asia/Dhaka)  
**Related Decisions:** `D08`, `D09`, `D13` (`docs/decisions.md`)

---

## 1. Educational Prototype Boundary & Mandatory Disclaimer

BreastWise AI is strictly an **educational classroom presentation layer** over the frozen `MOD-SVM-TUNE-01` Scikit-learn `Pipeline`. It is **not** a medical device and must not be used for clinical diagnosis, screening, triage, or treatment decisions.

Exact non-clinical notice stored in `app/assets/disclaimer.txt` and rendered prominently on **Home**, **Predict**, **Result**, and **Dataset / About** before any output is interpreted:

> BreastWise AI is an educational machine-learning prototype built using a public research dataset. It is not a medical device and must not be used to diagnose, screen, or guide treatment. Any health concern should be discussed with a qualified healthcare professional.

---

## 2. Architecture & Artifact Integrity Contract (`STEP-036` / `STEP-037`)

| Layer | Module / File | Responsibility |
|---|---|---|
| Frozen model artifact | `models/frozen/breastwise_selected_pipeline.joblib` | Complete serialized `FeatureContractValidator -> StandardScaler -> SVC(rbf, C=5.0, gamma=0.01, class_weight='balanced')` pipeline (`18,127` bytes) |
| Integrity manifest | `models/frozen/freeze_manifest.json` | Registers `MOD-SVM-TUNE-01`, SHA-256 `230A42D47A0F5BBAE0224B9A2B0E4251D3B2BF9A9C2FA490DC4344D2A4CFB4AC`, 30-feature contract hash, `classes_order: [0, 1]`, `score_type`, `operating_threshold: 0.0`, and `held_out_test_opened: false` |
| Inference & validation wrapper | `src/inference/predictor.py` | Verifies manifest schema, contract SHA-256, file existence, artifact SHA-256, `classes_`, and `contract.get_feature_names_out()`; enforces strict 30-feature input & in-memory CSV validation; computes local single-feature perturbation sensitivity from the frozen `StandardScaler` training means |
| Streamlit presentation UI | `app/app.py` | Loads `BreastWisePredictor` once via `@st.cache_resource`; fails closed cleanly (`st.error` + `st.stop`) on missing or corrupted artifacts without ever training on startup |
| Automated verification | `tests/test_app_and_inference.py`, `app/tests/run_app_test_matrix.py` | Verifies direct-pipeline parity (`0.0` tolerance), all negative validation cases, fail-closed artifact handling, and headless Streamlit `AppTest` across all 5 views |

---

## 3. Five Required Application Views (`STEP-038` / `STEP-040`)

1. **Home:** Project overview, mandatory non-clinical disclaimer, dynamic KPI cards read from `freeze_manifest.json` and `SPLIT001_summary.json` (explicitly labeled Training-Only 5-Fold CV; Held-Out Test locked), and safety scope boundaries.
2. **Predict:** Mandatory disclaimer above inputs; two input modes:
   - **Manual 30-Feature Form** organized into *Mean (10)*, *Standard Error (10)*, and *Worst (10)* tabs with three synthetic educational demo presets constructed strictly from aggregate class medians in `reports/tables/TAB03_feature_summary_by_class.csv` (zero raw WDBC rows or sample IDs).
   - **In-Memory CSV Upload** with downloadable 3-row synthetic sample CSV template, strict default canonical column-order enforcement (with optional explicit opt-in named alignment), and zero disk persistence or input logging.
3. **Result:** Mandatory disclaimer, predicted class (`Benign (B)` / `Malignant (M)`), uncalibrated SVM `decision_function` margin vs `0.0` operating threshold (explicitly noted as *not* a calibrated clinical probability), verified model & SHA-256 metadata, input-range advisories, batch summary table (for CSV uploads), and a top-10 **Local Single-Feature Perturbation** sensitivity chart relative to the frozen `StandardScaler` training mean with explicit non-causal and collinearity caveats.
4. **Performance:** Dynamically checks `held_out_test_opened`. Prior to `STEP-042`/`STEP-043`, renders a prominent **Held-Out Test Pending** banner and displays strictly registered **Training-Only 5-Fold CV** artifacts (`TAB07`, `TAB09`, `TAB10`, `TAB11`, `XAI001_report.json`, and `FIG07`–`FIG12`).
5. **Dataset / About:** Official UCI WDBC provenance (`DOI: 10.24432/C5DW2B`, `CC BY 4.0`, `TAB01`), locked `SPLIT001` partition counts (`455` train / `114` locked test), methodological limitations, all five Group 05 team members with student IDs, frozen artifact metadata, and full disclaimer.

---

## 4. Input Validation, Error Handling & Privacy Policy (`STEP-039`)

- **Checked before inference:** non-empty DataFrame (`1`–`500` rows), no duplicate column names, `id` and `diagnosis` columns strictly rejected, exact 30 WDBC feature names, canonical column order (strict by default), strict numeric non-boolean dtype, zero `NaN` values, zero `±Inf` values, UTF-8 CSV decoding (`<= 2 MiB`), and valid CSV syntax.
- **No silent repair:** inputs are never silently imputed, dropped, reordered, or coerced from strings.
- **Privacy & memory:** uploaded CSV bytes are parsed via `io.StringIO` in memory and discarded after scoring; no user inputs or feature values are logged or written to disk; real patient records are explicitly prohibited.

---

## 5. Automated Parity & Readiness Verification (`STEP-041`)

- **Test matrix evidence:** `reports/app_tests/app_test_matrix.csv` (`14/14` cases `PASS`)
- **Readiness JSON report:** `reports/app_tests/s06_app_readiness_report.json`
- **Unit test suite:** `tests/test_app_and_inference.py` (included in full `python -m unittest discover -s tests -v`: `30/30` tests `PASS`, including both Light and Dark themes)
- **Direct frozen-pipeline parity (`tolerance = 0.0`):**
  - `synthetic_benign_median` -> `Benign (B)`, margin `-2.487066` (`abs_diff = 0.0`)
  - `synthetic_malignant_median` -> `Malignant (M)`, margin `+3.029702` (`abs_diff = 0.0`)
  - `synthetic_intermediate_midpoint` -> `Malignant (M)`, margin `+0.237703` (`abs_diff = 0.0`)
  - `10` training-only WDBC probe rows (`X_train[:10]`, held-out test untouched) -> `max_abs_diff = 0.0`
  - End-to-end Streamlit `AppTest` UI prediction vs direct frozen pipeline -> `abs_diff = 0.0`
- **Fail-closed verification:** missing artifact file and corrupted-byte artifact (`SHA-256` mismatch) both raise `ArtifactIntegrityError` in code and render a clean `st.error` screen with `0` uncaught exceptions in `AppTest`.

---

## 6. Verified Local Launch & Testing Commands

Run from the repository root (`d:\Machine Learning Project`):

```powershell
# 1. Launch the Streamlit educational app locally
.\.venv\Scripts\streamlit.exe run app\app.py

# 2. Run the full S06 app test matrix and regenerate reports/app_tests/*
.\.venv\Scripts\python.exe app\tests\run_app_test_matrix.py

# 3. Run the complete repository unit test suite (S02-S06)
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

### Hosting / Demo Fallback Note

- **Primary verified runtime (D13):** Local deterministic Streamlit launch (`streamlit run app/app.py`) using the locked Python/scikit-learn environment so `joblib` deserialization of `models/frozen/breastwise_selected_pipeline.joblib` matches the exact serialization versions (`scikit-learn==1.9.1`, `numpy==2.5.5`, `pandas==3.1.1`).
- **Optional public Streamlit Community Cloud hosting:** Deploy directly from GitHub (`akhtaruzzamananik/Machine-Learning-Project`, branch `main`, entrypoint `app/app.py`). Streamlit Community Cloud automatically prioritizes `app/requirements.txt` (6 verified Linux-wheel packages matching `scikit-learn==1.9.1`, `numpy==2.5.5`, `pandas==3.1.1`, `joblib==1.6.0`) over the root development `requirements.txt`. Select Python `3.12`, `3.13`, or `3.14` in Advanced Settings. Always keep local offline launch and tested screenshots ready as classroom demo fallback.

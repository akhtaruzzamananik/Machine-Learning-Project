# Leakage Audit & Gate G03 Verification Report (STEP-017)

**Project:** BreastWise AI · CSE431 Machine Learning · Fall 2026 · Group 05  
**Audit date:** 2026-11-25 (Asia/Dhaka)  
**Producer:** M2 (Akhtaruzzaman Anik) · **Independent Technical Auditor (pending sign-off):** M4 (Rayan Ahmed)  
**Verified artifacts:**
- Raw dataset (`DS001`): `wdbc.data` SHA-256 `D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A`
- Feature contract (`v1.0.0`): SHA-256 `4948443F4B407B38D05111BD7C475FFDB29D651B0E67CC1AA3852C98865F8A09`
- Split (`SPLIT001`): private manifest `data/processed/split_SPLIT001_manifest.csv` (Git-ignored), SHA-256 `DEE752B21F22A83F1F4C175A84568C7AD87F8BFFE0419EFD2D247BC117A44706`; public aggregate summary `reports/splits/SPLIT001_summary.json`
- Verification suite: `src/preprocessing/run_s03_preprocessing_audit.py`, `tests/test_preprocessing.py`, `reports/tables/s03_leakage_audit_report.json`

---

## OS Section 5.4 — Eight Mandatory Leakage Audit Questions

| # | Leakage Audit Question | Answer | Verified Evidence |
|---|---|---|---|
| 1 | Was the test partition created before transformations were fit? | **YES** | `create_locked_split()` in `src/preprocessing/split.py` partitions indices (`455` train / `114` test, seed `42`) before any `Pipeline` or `StandardScaler` is instantiated or fitted. |
| 2 | Does any scaler/imputer/selector learn from the full table before CV? | **NO** | Proof 2 confirms `StandardScaler.mean_` and `scale_` match `X_train` to `< 1e-12` and differ from full-dataset statistics; Proof 4 confirms each of the 5 `StratifiedKFold` folds fits its own scaler strictly on its inner training slice (~`364` rows). |
| 3 | Does any target-informed feature selection or threshold tuning inspect the test labels? | **NO** | No feature selection or threshold tuning is performed in S03; all 30 verified predictors are retained and default threshold `0.50` is preregistered in `docs/evaluation_protocol_v1.md`. |
| 4 | Does resampling occur only inside each training fold? | **NOT APPLICABLE (No resampling applied)** | Per `D06`, no oversampling/SMOTE is applied; held-out test class prevalence (`36.84% M`) is preserved untouched. Any future `class_weight` comparison stays inside training-only CV. |
| 5 | Are repeated records/IDs present on both sides? What is known from source documentation? | **NO duplicate IDs/rows/vectors; patient-level linkage UNKNOWN** | `0` duplicate IDs, `0` exact duplicate rows, and `0` duplicate predictor vectors verified across all `569` rows (`train_ids ∩ test_ids = ∅`). Official UCI `wdbc.names` does not report whether any patient ever had multiple FNA biopsies; recorded as an explicit dataset provenance limit in `docs/dataset_card.md`. |
| 6 | Do all models use identical split rows, class mapping and metric implementation? | **YES** | `SPLIT001`, `encode_target()` (`B -> 0`, `M -> 1`), and `build_preprocessing_pipeline()` enforce one shared contract across all 8 required estimators (6 families). |
| 7 | Is the evaluation command given test data only for frozen inference/evaluation? | **YES (enforced by protocol; held-out test not opened yet)** | Zero models have been trained or evaluated on `X_test`/`y_test`. Proof 3 confirms extreme synthetic perturbation of `X_test` (`1e9`) causes `0.0` change in any fitted pipeline parameter. |
| 8 | Can the reported result be regenerated from source/config/code hashes? | **YES** | `tests/test_preprocessing.py` verifies exact byte-for-byte determinism of `SPLIT001` (`manifest_sha256` identical across runs) and exact raw `wdbc.data` SHA-256 immutability before and after execution. |

---

## Gate G03 Status

- **Technical verification (`2026-11-25`):** `10/10` unit tests (`tests/test_wdbc_intake.py` + `tests/test_preprocessing.py`) PASSED; all 7 leakage invariants PASSED; clean-kernel execution of `notebooks/02_preprocessing.ipynb` verified.
- **Gate outcome:** **`OPEN`** — awaiting independent peer audit sign-off from M4 (Rayan Ahmed), team confirmation of `D05`/`D06`, and public Kaggle preprocessing notebook URL verification.

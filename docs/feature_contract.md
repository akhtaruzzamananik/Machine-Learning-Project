# Target & Feature Contract (v1.0.0 — STEP-012)

**Project:** BreastWise AI · CSE431 Machine Learning · Fall 2026 · Group 05  
**Record date:** 2026-11-25 (Asia/Dhaka)  
**Owner:** M2 (Akhtaruzzaman Anik) · **Reviewers:** M1 (Al-Javin Nishu) & M4 (Rayan Ahmed)  
**Implementation:** [src/preprocessing/contract.py](../src/preprocessing/contract.py)  
**Contract SHA-256:** `4948443F4B407B38D05111BD7C475FFDB29D651B0E67CC1AA3852C98865F8A09`  
**Upstream dataset:** `DS001` (`wdbc.data`, SHA-256 `D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A`)

---

## 1. Prediction Unit & Clinical Boundary

- **Prediction unit:** One tabular record from the UCI Wisconsin Diagnostic Breast Cancer (WDBC) dataset representing nuclear measurements from a digitized fine needle aspirate (FNA) image of a breast mass.
- **Boundary:** Model scores and predicted probabilities are mathematical benchmark outputs on WDBC records only; they are **not** clinical risk estimates, diagnoses, or patient-care recommendations.

## 2. Target Encoding & Positive Class

| Raw Label (`diagnosis`) | Encoded Integer (`y`) | Meaning | Evaluation Role |
|---|---:|---|---|
| `B` | `0` | Benign | Negative class (`TN` / `FP`) |
| `M` | `1` | Malignant | **Positive class** (`TP` / `FN`) for Precision, Recall/Sensitivity, F1, and ROC-AUC |

Any target label outside `{"B", "M"}` or any missing target value raises `ValueError` loudly in `encode_target()`.

## 3. Excluded Identifier

- Column `id` (`int64`, 569 unique values) is **strictly excluded** from all candidate predictors.
- Passing `id` or `diagnosis` inside a predictor DataFrame raises `ValueError` in `FeatureContractValidator`.

## 4. Exact Ordered 30-Predictor Input Schema (`float64`)

All scripts, cross-validation runners, evaluation wrappers, explainability modules, and the educational application must use this exact 30-column order (matching `wdbc.data` columns 3–32 and `wdbc.names` Section 7):

| Index | Mean Features (1–10) | Standard Error Features (11–20) | Worst / Largest Features (21–30) |
|---:|---|---|---|
| 1 | `radius_mean` | `radius_se` | `radius_worst` |
| 2 | `texture_mean` | `texture_se` | `texture_worst` |
| 3 | `perimeter_mean` | `perimeter_se` | `perimeter_worst` |
| 4 | `area_mean` | `area_se` | `area_worst` |
| 5 | `smoothness_mean` | `smoothness_se` | `smoothness_worst` |
| 6 | `compactness_mean` | `compactness_se` | `compactness_worst` |
| 7 | `concavity_mean` | `concavity_se` | `concavity_worst` |
| 8 | `concave_points_mean` | `concave_points_se` | `concave_points_worst` |
| 9 | `symmetry_mean` | `symmetry_se` | `symmetry_worst` |
| 10 | `fractal_dimension_mean` | `fractal_dimension_se` | `fractal_dimension_worst` |

## 5. Runtime Validation Rules

Implemented identically in `FeatureContractValidator`:
- Rejects non-DataFrame inputs unless converted cleanly with explicit named columns.
- Rejects missing columns, extra columns, `id`/`diagnosis` leakage, and silent column reordering (`strict_order=True`).
- Rejects non-numeric dtypes, `NaN`, `+Inf`, and `-Inf` without silent imputation or row deletion.
- Exposes `get_feature_names_out()` returning the exact 30 feature names for downstream XAI alignment.

# Data-Quality Audit Report (T04 — STEP-007 & STEP-008)

**Dataset ID:** `DS001` (`wdbc.data`)  
**Record date:** 2026-11-21 (Asia/Dhaka)  
**Audit script:** [src/data/load_wdbc.py](../src/data/load_wdbc.py) and [src/data/run_s02_audit_and_eda.py](../src/data/run_s02_audit_and_eda.py)  
**Machine-readable outputs:** `reports/tables/TAB01_schema_and_class_summary.csv`, `reports/tables/TAB02_quality_and_outlier_summary.csv`, `reports/tables/s02_audit_report.json`  
**Reviewer / status:** Automated verification complete; awaiting human review by M1 (Al-Javin Nishu) and M4 (Rayan Ahmed).

---

## T04 Canonical Audit Summary

| Audit Field | Verified Evidence |
|---|---|
| Dataset / source hash | `wdbc.data` SHA-256: `D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A` (verified unchanged before and after audit) |
| Archive hash | `breast+cancer+wisconsin+diagnostic.zip` SHA-256: `BC154869EF13F753F9E2B5A17E248CFE1BA4B6721DB7C4DA9F4880E40B05D3AF` |
| Rows / columns before analysis | `569` rows × `32` columns (`1` ID + `1` target + `30` `float64` numeric predictors) |
| Target values and counts | `B` (Benign) = `357` (`62.74%`); `M` (Malignant, planned positive class) = `212` (`37.26%`); unexpected labels = `0` |
| ID uniqueness & predictor exclusion | `569` unique integer IDs (`0` duplicate IDs); `id` explicitly excluded from all 30 candidate predictors |
| Missing / sentinel / non-finite audit | `0` nulls; `0` sentinel strings (`""`, `"?"`, `"NA"`, `"N/A"`, `"NaN"`, `"NULL"`, `"None"`, `"-"`); `0` NaN/Inf; `0` negative predictor values |
| Duplicate-row / duplicate-ID / duplicate-vector audit | `0` duplicate IDs; `0` exact duplicate rows; `0` duplicate 30-feature predictor vectors |
| Zero-value findings | Exactly `13` records (identical subset, all `13` labeled `B`) have `0.0` in all six concavity/concave-points columns (`concavity_mean`, `concave_points_mean`, `concavity_se`, `concave_points_se`, `concavity_worst`, `concave_points_worst`). Classified as **benign property** (zero measured contour concavity), not missing values. |
| Outlier summary (descriptive, no automatic exclusion) | Using `1.5 × IQR` rule across 30 predictors, highest flagged counts are in right-skewed SE and area predictors: `area_se` (`65`, `11.42%`, sample skew `5.45`), `perimeter_se` (`38`, `6.68%`, skew `3.44`), `radius_se` (`38`, `6.68%`, skew `3.09`), `area_worst` (`35`, `6.15%`, skew `1.86`), `smoothness_se` (`30`, `5.27%`, skew `2.31`), `fractal_dimension_se` (`28`, `4.92%`, skew `3.92`), `compactness_se` (`28`, `4.92%`, skew `1.90`), `symmetry_se` (`27`, `4.75%`, skew `2.20`), `area_mean` (`25`, `4.39%`, skew `1.65`). `concave_points_worst` has `0` IQR-flagged points. |
| Discrepancies vs source documentation | Row count (`569`), column count (`32`), predictor count (`30`), missing count (`0`), and class counts (`B=357`, `M=212`) match `wdbc.names` exactly. Structural note: UCI's separate `data.csv` endpoint uses headers `radius1..fractal_dimension3` and places `Diagnosis` as column 32 instead of column 2; after column alignment, all 569 rows and values match `wdbc.data` identically. |
| Cleaning decisions & before/after counts | **Retain all 569 rows unmodified (`569` before → `569` after).** No row exclusions, no outlier clipping, no imputation needed on `DS001`. Formal modeling cleaning/imbalance/scaling decisions remain assigned to Stage S03 (`STEP-015` / `D06`). |
| Reviewer / date / evidence | Automated checks verified `2026-11-21`; human peer review by M1 and M4 `OPEN` (pending). |

---

## Classification of Audit Findings (`STEP-008`)

| Finding | Classification | Rationale & Action |
|---|---|---|
| Zero missing/sentinel/non-finite cells | Verified clean property | No imputation required for verified `DS001` rows; downstream app/inference still enforces strict missing/NaN rejection (`STEP-012`, `STEP-038`). |
| Zero duplicate IDs, exact rows, or predictor vectors | Verified clean property | No deduplication required; note that whether multiple distinct FNA records ever originated from the same patient is **not reported** in `wdbc.names` (recorded as unresolved provenance limit). |
| 13 Benign records with `0.0` in all 6 concavity/concave-points columns | Benign property | Geometrically plausible for convex cell contours with zero concave segments; retain as `0.0`. |
| High right-skew and `1.5 × IQR` extreme values (e.g., `area_se`, `area_worst`) | Benign property / modeling consideration | Statistical extremeness does not indicate measurement error; **do not delete or clip rows**. Evaluate robust/scaled preprocessing inside training folds during S03 (`STEP-015`–`STEP-016`). |
| Wide scale differences (`fractal_dimension_se` min `0.000895` vs `area_worst` max `4254.0`) | Verified property | Supports mandatory train-fold standardization for distance/linear/kernel/neural estimators (`LR`, `KNN`, `SVM`, `MLP`) in S03/S04. |
| High multicollinearity (`21` pairs with Pearson `|r| >= 0.90`) | Verified property | Documented in `TAB04_high_correlation_pairs.csv` and `FIG03`; retain all 30 predictors for baseline contract unless a fold-local selection experiment is preregistered, and disclose correlated-feature caveats in XAI (`STEP-032`). |

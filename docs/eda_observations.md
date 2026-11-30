# Bounded EDA Observations and Dataset Limitations (STEP-010)

**Dataset:** `DS001` — Official UCI WDBC (`wdbc.data`, SHA-256 `D606AF411F3E...`, accessed `2026-11-21`)  
**Notebook:** [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb)  
**Supporting Figures & Tables:** `reports/figures/FIG01`–`FIG04`, `reports/tables/TAB01`–`TAB04`  
**Status:** Drafted from verified outputs (`2026-11-21`); awaiting M1 & M4 fact-check review.

> **Educational use notice:** BreastWise AI is an educational machine-learning prototype built using a public research dataset. It is not a medical device and must not be used to diagnose, screen, or guide treatment. Any health concern should be discussed with a qualified healthcare professional.

---

## Five Bounded EDA Observations

1. **Moderate class imbalance favors Benign records (`FIG01`, `TAB01`).**  
   Across the verified `N = 569` WDBC records, `357` (`62.74%`) are labeled Benign (`B`) and `212` (`37.26%`) are labeled Malignant (`M`), a `1.68 : 1` class ratio. Because the target is moderately imbalanced, downstream train/test splitting and cross-validation must be stratified, and model comparison must report malignant precision, malignant recall/sensitivity, specificity, malignant F1, and ROC-AUC rather than accuracy alone.

2. **Tabular completeness is high, while several predictors exhibit pronounced right skewness and upper-tail extremes (`TAB01`, `TAB02`, `FIG02`, `FIG04`).**  
   The verified `wdbc.data` table contains `0` missing/sentinel values, `0` non-finite entries, `0` negative values, `0` duplicate IDs, `0` exact duplicate rows, and `0` duplicate predictor vectors. Exactly `13` records (all labeled `B`) record `0.0` across all six concavity and concave-points columns, consistent with contours without measured concave segments. By the descriptive `1.5 × IQR` criterion, upper-tail points are most frequent in right-skewed standard-error and area predictors—led by `area_se` (`65` records, `11.42%`, sample skewness `5.45`), `perimeter_se` (`38`, `6.68%`), `radius_se` (`38`, `6.68%`), and `area_worst` (`35`, `6.15%`). These records are retained unmodified because statistical extremeness is not evidence of data corruption.

3. **Predictor scales span more than six orders of magnitude (`TAB02`, `FIG02`).**  
   Measured values range from `0.0008948` (`fractal_dimension_se` minimum) and `0.001713` (`smoothness_se` minimum) up to `2,501.0` (`area_mean` maximum) and `4,254.0` (`area_worst` maximum) on the digitized-image source scale. This large scale disparity motivates applying standardization strictly inside training folds (via Scikit-learn `Pipeline`) for scale-sensitive classifiers (`LR`, `KNN`, `SVM`, `MLP`) in Stage S03/S04, while avoiding any full-dataset scaling prior to splitting.

4. **Strong linear multicollinearity exists among geometrically linked nuclear predictors (`FIG03`, `FIG03b`, `TAB04`).**  
   Out of `435` unique predictor pairs across the 30 numeric features, `21` pairs exhibit Pearson `|r| ≥ 0.90`. The highest linear correlations link geometric size descriptors—`radius_mean` with `perimeter_mean` (`r = 0.9979`), `radius_worst` with `perimeter_worst` (`r = 0.9937`), `radius_mean` with `area_mean` (`r = 0.9874`), and `perimeter_mean` with `area_mean` (`r = 0.9865`)—as well as contour descriptors (`concavity_mean` with `concave_points_mean`, `r = 0.9214`). These correlations reflect mathematical and geometric relationships in the extracted image features, **not biological causation**, and must be disclosed as a key caveat when interpreting linear coefficients and feature attributions (SHAP or permutation importance) later.

5. **Malignant-labeled records have higher medians on inspected size and contour-concavity predictors, but class overlap persists (`FIG02`, `FIG04`, `TAB03`).**  
   In descriptive class-split summaries of the full benchmark table, records labeled `M` show higher medians than `B` across inspected size and contour predictors: `concavity_mean` (`0.1513` vs `0.0371`, `4.08×`), `concave_points_worst` (`0.1820` vs `0.0743`, `2.45×`), `area_mean` (`932.0` vs `458.4`, `2.03×`), `radius_worst` (`20.59` vs `13.35`, `1.54×`), and `radius_mean` (`17.325` vs `12.20`, `1.42×`). By contrast, `texture_mean` shows greater distributional overlap (`21.46` vs `17.39`, `1.23×`). Overlap between `B` and `M` distributions remains visible on every inspected predictor; these observations describe historical WDBC records only and do not establish diagnostic cutoffs or patient-level clinical performance.

---

## Dataset Limitations & Claim Boundaries

- **Historical single-center origin:** Derived from digitized FNA images at the University of Wisconsin–Madison in the early 1990s (`1993`/`1995`). Findings cannot be assumed to generalize to contemporary clinical populations, modern digital pathology hardware, or other hospitals.
- **Unreported demographics and patient linkage:** Patient age, sex, ethnicity, clinical presentation, enrollment criteria, and whether any patient contributed multiple rows are **not reported** in official UCI documentation.
- **Small sample size (`N = 569`):** Downstream holdout partitions will have limited malignant and benign denominators, leading to finite-sample uncertainty.
- **No physical/clinical units reported:** UCI metadata reports `units: null`; feature values are digitized-image measurements only.
- **Descriptive EDA boundary:** All summaries above are full-table descriptive EDA on `DS001`; no train/test split has been opened, and no feature selection or model decision is made from held-out test records.

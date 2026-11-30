# Preregistered Evaluation & Split Protocol — v1.0 (`EVAL_PROTO_V1` — STEP-013)

**Project:** BreastWise AI · CSE431 Machine Learning · Fall 2026 · Group 05  
**Record date:** 2026-11-25 (Asia/Dhaka)  
**Owner:** M2 (Akhtaruzzaman Anik) · **Reviewer:** M4 (Rayan Ahmed) · **Approvers:** Team Group 05 (pending M1/M3/M4/M5 sign-off)  
**Decision IDs:** `D05`, `D06`, `D09`  
**Code reference:** [src/preprocessing/split.py](../src/preprocessing/split.py) & [src/preprocessing/pipelines.py](../src/preprocessing/pipelines.py)

---

## T05 Canonical Evaluation Protocol Specification

| Protocol Field | Locked Specification |
|---|---|
| Protocol ID / version | `EVAL_PROTO_V1` (`v1.0.0`, preregistered prior to any model training) |
| Dataset / source hash | `DS001` (`wdbc.data`, SHA-256 `D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A`) |
| Split ID | `SPLIT001` (private manifest in `data/processed/split_SPLIT001_manifest.csv`; public aggregate summary in `reports/splits/SPLIT001_summary.json`) |
| Prediction unit / target / positive class | One WDBC record; `B -> 0` (Benign), `M -> 1` (Malignant = **Positive class**) |
| Train / test design, stratification, seed & rationale | Single fixed **80% Train (`455`: `285 B`, `170 M`) / 20% Held-Out Test (`114`: `72 B`, `42 M`)** stratified holdout (`random_state = 42`). Rationale: balances sufficient training rows (`455`) for MLP/ensemble CV stability with adequate held-out malignant (`42`) and benign (`72`) denominators on `N = 569`. |
| CV splitter / folds / seed | Training-only **5-fold `StratifiedKFold`** (`n_splits=5`, `shuffle=True`, `random_state=42`) applied exclusively to `X_train` (`455` rows; ~`91` validation rows per fold: ~`57 B`, ~`34 M`). |
| Pipeline fit boundary | All learned transformations (`StandardScaler` for LR, KNN, SVM, MLP) reside inside Scikit-learn `Pipeline` and fit **exclusively inside each training fold**; tree/ensemble branches (`Decision Tree`, `Random Forest`, `Extra Trees`, `Gradient Boosting`) use stateless validation without scaling. |
| Primary tuning score & secondary measures | Primary CV selection score: **ROC-AUC** (threshold-free ranking across folds) alongside **Malignant Recall / Sensitivity** and **Malignant F1**; secondary reported metrics: Accuracy, Malignant Precision, Specificity, and confusion counts (`TP`, `FP`, `TN`, `FN`). |
| Threshold source / rule (never test-selected) | Default operating threshold **`0.50`** on malignant predicted probability (`predict_proba[:, 1] >= 0.50`, or `decision_function >= 0.0` if probabilities are unavailable). Any threshold optimization must use training-only out-of-fold CV predictions and be frozen at `G06` before opening held-out test results. |
| Metric formulas & averaging | Binary positive-class (`pos_label=1`, Malignant) metrics: `Accuracy = (TP+TN)/(TP+TN+FP+FN)`; `Malignant Precision = TP/(TP+FP)`; `Malignant Recall/Sensitivity = TP/(TP+FN)`; `Specificity = TN/(TN+FP)`; `Malignant F1 = 2*P*R/(P+R)`; `ROC-AUC` from continuous scores. Always report exact numerator/denominator counts. |
| Probability calibration plan | Calibration is **not assumed** from raw `predict_proba` outputs. If calibration is not explicitly evaluated in Stage S05, probabilities will be labeled uncalibrated model scores and listed as a limitation (`D09`). |
| Cleaning & class-imbalance policy (`D06`) | Retain all `569` verified rows (`0` missing, `0` duplicates, `0` outlier deletions). Held-out test prevalence (`36.84% M`) is **never** resampled or rebalanced. Optional `class_weight="balanced"` comparisons occur strictly inside training-only CV. |
| Test access rule & freeze authorization | `X_test` and `y_test` remain locked and unopened during Stage S04 baselines and Stage S05 tuning/XAI. Final held-out test evaluation runs once after `G06` candidate freeze (`STEP-042`). |
| Change / invalidation rule | Any change to split ratio, seed, feature contract, target mapping, CV design, or threshold policy requires issuing `EVAL_PROTO_V2`, re-assessing `G03`, and rerunning affected models. |

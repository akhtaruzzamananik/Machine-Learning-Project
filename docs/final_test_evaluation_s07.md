# Stage S07 — Final Confirmatory Held-Out Test Evaluation & Bounded Error Analysis (`STEP-043` / `STEP-044`)

**Project:** BreastWise: An Explainable Machine Learning-Based Breast Cancer Classification and Decision Support System  
**Course:** CSE431 Machine Learning · Fall 2026 · Group 05  
**Date:** 2026-12-10 (Asia/Dhaka)  
**Evaluation ID:** `EVAL_FINAL_TEST_S07`  
**Freeze ID:** `FREEZE001` (`MOD-SVM-TUNE-01`)  
**Split / Protocol:** `SPLIT001` / `EVAL_PROTO_V1` (`n_test = 114`: `72 Benign`, `42 Malignant`)  
**Pre-Test Authorization:** `docs/final_test_authorization_s07.md`

> **Educational Use Notice:** BreastWise AI is an educational machine-learning prototype built using a public research dataset. It is **not a medical device** and must **not** be used to diagnose, screen, or guide treatment. Any health concern should be discussed with a qualified healthcare professional.

---

## 1. Executive Summary & Single-Run Integrity Confirmation

Following cryptographic reconfirmation of all four pre-test hashes (`STEP-042`, `docs/final_test_authorization_s07.md`), the frozen **`MOD-SVM-TUNE-01`** pipeline (`FeatureContractValidator → StandardScaler → SVC(kernel='rbf', C=5.0, gamma=0.01, class_weight='balanced', random_state=42)`) was evaluated **once** on the locked held-out test partition (`n_test = 114`: `72 Benign [0]`, `42 Malignant [1]`) at its locked operating threshold of **`0.0`** (uncalibrated RBF-SVM `decision_function` margin).

- **Frozen artifact integrity:** `models/frozen/breastwise_selected_pipeline.joblib` remained byte-identical before and after evaluation (SHA-256 `230A42D47A0F5BBAE0224B9A2B0E4251D3B2BF9A9C2FA490DC4344D2A4CFB4AC`, `18,127` bytes).
- **Direct-vs-wrapper parity:** Scoring `X_test` directly via `joblib.load(...)` and via `BreastWisePredictor.predict_dataframe(...)` produced identical class predictions (`114/114`) with maximum absolute margin difference **`0.0`**.
- **Zero post-test retuning:** `model_modified_after_test = false` and `threshold_modified_after_test = false`. No hyperparameters, feature columns, preprocessing steps, or classification thresholds were modified after inspecting held-out results.

---

## 2. Final Held-Out Test Metrics & Generalization Comparison (`TAB12`)

Source: `reports/evaluation/EVAL_FINAL_TEST_S07.json` & `reports/tables/TAB12_final_heldout_test_metrics.csv`.  
Positive class: **Malignant (`M = 1`)**; Operating threshold: **`0.0`** (`decision_function` uncalibrated margin).

| Metric | Held-Out Denominator | Train 5-Fold CV (`n = 455`) | Final Held-Out Test (`n = 114`) | Wilson 95% CI | Stratified Bootstrap 95% CI (`B = 2000`) | Delta (`Test − CV`) |
|---|---|---|---|---|---|---|
| **Accuracy** | `113 / 114` | `0.9802 ± 0.0092` | **`0.9912`** (`99.12%`) | `[0.9520, 0.9984]` | `[0.9737, 1.0000]` | `+0.0110` |
| **Malignant Precision** | `41 / 41` | `0.9823 ± 0.0161` | **`1.0000`** (`100.00%`) | `[0.9143, 1.0000]` | `[1.0000, 1.0000]`* | `+0.0177` |
| **Malignant Recall / Sensitivity** | `41 / 42` | `0.9647 ± 0.0246` | **`0.9762`** (`97.62%`) | `[0.8768, 0.9958]` | `[0.9286, 1.0000]` | `+0.0115` |
| **Specificity (Benign Recall)** | `72 / 72` | `0.9895 ± 0.0096` | **`1.0000`** (`100.00%`) | `[0.9493, 1.0000]` | `[1.0000, 1.0000]`* | `+0.0105` |
| **Malignant F1-Score** | `TP=41, FP=0, FN=1` | `0.9732 ± 0.0126` | **`0.9880`** (`98.80%`) | N/A (harmonic ratio) | `[0.9630, 1.0000]` | `+0.0147` |
| **ROC-AUC (Continuous Margin)** | `n_M=42, n_B=72` | `0.9963 ± 0.0054` | **`0.9967`** (`99.67%`) | N/A (rank metric) | `[0.9881, 1.0000]` | `+0.0004` |

*\*Note on degenerate boundary bootstrap intervals:* Because zero False Positives (`FP = 0`) occurred in `n_test = 114`, every nonparametric bootstrap resample of `(TN=72, FP=0)` also yields `FP = 0`, collapsing percentile bootstrap CIs for Precision and Specificity to `[1.0000, 1.0000]`. The **Wilson 95% binomial intervals** (`[0.9143, 1.0000]` for Precision and `[0.9493, 1.0000]` for Specificity) provide the statistically honest finite-sample uncertainty bounds and are used in `FIG14`.

### Held-Out Confusion Matrix (`n_test = 114`)

| | Predicted Benign (`B = 0`, margin `< 0.0`) | Predicted Malignant (`M = 1`, margin `>= 0.0`) | Row Total |
|---|---|---|---|
| **Actual Benign (`B = 0`)** | **TN = 72** (`100.0%`) | **FP = 0** (`0.0%`) | `72` |
| **Actual Malignant (`M = 1`)** | **FN = 1** (`2.4%`) | **TP = 41** (`97.6%`) | `42` |
| **Column Total** | `73` | `41` | **`114`** |

### Decision Margin Separation & Generalization Consistency (`FIG13`, `FIG14`)

- **Benign margins (`n = 72`):** min `-4.0049`, median `-2.1501`, max `-0.1782` (all strictly below `0.0`).
- **Malignant margins (`n = 42`):** min `-1.0160`, median `+1.9100`, max `+5.0563` (`41/42` strictly above `0.0`).
- **CV-to-Test Alignment:** Continuous ranking performance tracked Training-Only 5-Fold CV almost identically (`ROC-AUC = 0.9967` vs. CV `0.9963 ± 0.0054`, delta `+0.0004`). Every thresholded held-out metric fell slightly above its 5-fold CV mean (`+0.0105` to `+0.0177`) while remaining well within expected finite-sample binomial variation (`n_test = 114`), showing no evidence of overfitting or leakage.

---

## 3. Bounded Non-Identifying Error Analysis (`TAB13`)

Out of `114` held-out test records, **1 record** was misclassified (**1 False Negative**, **0 False Positives**). No raw WDBC patient identifiers are printed or committed publicly; row-level test diagnostics remain strictly inside Git-ignored `data/processed/s07_final_test_predictions_private.csv`.

| Held-Out Position | Error Type | True Label | Predicted Label | Uncalibrated Margin | Distance From `0.0` | Top 3 Single-Feature Perturbation Drivers (vs. Training Mean) |
|---|---|---|---|---|---|---|
| `test_pos = 12` | False Negative (`M` predicted `B`) | `M` (`1`) | `B` (`0`) | `-1.015967` | `1.015967` | `texture_worst (-0.453)`; `texture_mean (-0.219)`; `symmetry_worst (-0.164)` |

### Bounded Model-Behavior Interpretation
- **Why the frozen RBF-SVM scored `test_pos = 12` as Benign:** Deterministic single-feature perturbation analysis (replacing each feature one at a time with its frozen `StandardScaler` training mean) shows that unusually benign-typical nuclear texture and symmetry measurements (`texture_worst`, `texture_mean`, `symmetry_worst`) pushed the RBF-SVM margin negatively by `-0.453`, `-0.219`, and `-0.164`, placing the overall margin at `-1.0160` (well inside the negative half-space, where `10` Benign test records have higher/closer-to-zero margins between `-1.016` and `-0.178`).
- **Strictly non-causal & non-clinical boundary:** Perturbation deltas describe only how the frozen RBF kernel geometry responds locally to correlated tabular features. They do **not** represent biological causation, histopathological pathology explanations, or clinical triage rules.
- **No post-hoc threshold lowering:** Although lowering the threshold below `-1.02` would eliminate this single False Negative on `X_test`, doing so after observing `X_test` would invalidate the held-out evaluation and introduce `10` False Positives (`FPR = 13.9%`). Per `EVAL_PROTO_V1`, the `0.0` threshold remains permanently unchanged.

---

## 4. Methodological Limitations & Responsible-Use Boundaries

1. **Small Held-Out Sample Size (`n_test = 114`, `n_M = 42`):** Each single malignant misclassification shifts Recall by `2.38` percentage points, and the Wilson 95% CI lower bound for Malignant Recall is `87.68%` (`[0.8768, 0.9958]`). Reporting `99.12%` accuracy or `100%` specificity without denominators and confidence intervals would overstate precision.
2. **Uncalibrated Margin Scores:** `SVC.decision_function` returns signed distances from the RBF separating hyperplane around `0.0`, **not** calibrated clinical probabilities.
3. **Single Historical Cohort (1990s FNA):** Official UCI WDBC (`N = 569`, DOI `10.24432/C5DW2B`) originates from one historical University of Wisconsin fine-needle aspirate cohort. High internal holdout performance does **not** imply external validity across modern hospitals, different biopsy/staining protocols, diverse patient populations, or mammography/ultrasound imaging.
4. **Non-Clinical Educational Prototype:** Neither the frozen model nor the Streamlit app (`https://breastwise-ai.streamlit.app/`) is cleared, validated, or safe for medical diagnosis, screening, or patient management.

---

## 5. Reproducibility & Verification Artifacts

- **Evaluation Runner:** `src/evaluation/run_s07_final_test.py`
- **Executed Kaggle-Ready Notebook:** `notebooks/05_final_heldout_evaluation.ipynb` (`0` errors, `0` stderr warnings, `0.00e+00` frozen-vs-clean-refit parity, `2` embedded figures)
- **Canonical Machine-Readable Report & Tables:** `reports/evaluation/EVAL_FINAL_TEST_S07.json`, `reports/tables/TAB12_final_heldout_test_metrics.csv`, `reports/tables/TAB13_final_test_error_summary.csv`
- **Publication Figures:** `reports/figures/FIG13_final_test_confusion_and_roc.png`, `reports/figures/FIG14_cv_vs_final_test_comparison.png`
- **Application Sync & Readiness:** `app/app.py` displays `EVAL_FINAL_TEST_S07` cleanly separated from Training-Only 5-Fold CV (`14/14` `reports/app_tests/app_test_matrix.csv` PASS)
- **Full Repository Unit Tests:** `35/35` PASS (`python -m unittest discover -s tests -v`, including `tests/test_final_evaluation_s07.py` privacy, mathematical reconciliation, and hash-immutability proofs)

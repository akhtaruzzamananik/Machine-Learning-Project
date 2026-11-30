# Eight-Model Baseline Comparison & Gate G04 Record (STEP-025 / STEP-026)

**Project:** BreastWise AI · CSE431 Machine Learning · Fall 2026 · Group 05  
**Record date:** 2026-11-30 (Asia/Dhaka)  
**Protocol / Split:** `EVAL_PROTO_V1` · `SPLIT001` (`n_train = 455`: `285 B`, `170 M`; **held-out `n_test = 114` strictly unopened**)  
**Experiment ledger:** `reports/experiments/s04_baseline_runs.json`  
**Tables & Figures:** `reports/tables/TAB07_baseline_cv_comparison.csv`, `reports/tables/TAB08_baseline_fold_metrics.csv`, `reports/figures/FIG07`–`FIG09`  
**Notebook:** [notebooks/03_baselines.ipynb](../notebooks/03_baselines.ipynb)

---

## Verified Training-Only 5-Fold CV Baseline Comparison (`n_train = 455`)

Positive class = Malignant (`M = 1`). All eight models ran on identical `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` training folds with fold-local scaling (`LR`, `KNN`, `SVM`, `MLP`) or unscaled tree inputs (`DT`, `RF`, `ET`, `GB`). Zero warnings and zero failures across all eight runs.

| Run ID | Model | Family | Prep | CV ROC-AUC (Mean ± SD) | CV Accuracy | CV Prec (M) | CV Recall (M) | CV Specificity | CV F1 (M) | OOF TP / FN / TN / FP | Warnings |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `RUN001` | Logistic Regression | Linear / statistical | Scaled | `0.9956 ± 0.0041` | `0.9736 ± 0.0060` | `0.9766 ± 0.0241` | `0.9529 ± 0.0161` | `0.9860 ± 0.0147` | `0.9643 ± 0.0078` | `162 / 8 / 281 / 4` | 0 |
| `RUN008` | MLP Classifier | Neural network | Scaled | `0.9956 ± 0.0053` | `0.9780 ± 0.0135` | `0.9761 ± 0.0134` | `0.9647 ± 0.0246` | `0.9860 ± 0.0078` | `0.9703 ± 0.0183` | `164 / 6 / 281 / 4` | 0 |
| `RUN003` | Support Vector Machine | Kernel-based | Scaled | `0.9944 ± 0.0086` | `0.9714 ± 0.0167` | `0.9708 ± 0.0294` | `0.9529 ± 0.0335` | `0.9825 ± 0.0175` | `0.9614 ± 0.0225` | `162 / 8 / 280 / 5` | 0 |
| `RUN007` | Gradient Boosting | Ensemble (boosting) | Unscaled | `0.9906 ± 0.0104` | `0.9429 ± 0.0143` | `0.9304 ± 0.0280` | `0.9176 ± 0.0603` | `0.9579 ± 0.0200` | `0.9224 ± 0.0223` | `156 / 14 / 273 / 12` | 0 |
| `RUN006` | Extra Trees | Ensemble (randomized trees) | Unscaled | `0.9896 ± 0.0141` | `0.9648 ± 0.0181` | `0.9820 ± 0.0270` | `0.9235 ± 0.0446` | `0.9895 ± 0.0157` | `0.9512 ± 0.0253` | `157 / 13 / 282 / 3` | 0 |
| `RUN005` | Random Forest | Ensemble (bagging) | Unscaled | `0.9892 ± 0.0151` | `0.9582 ± 0.0225` | `0.9576 ± 0.0161` | `0.9294 ± 0.0573` | `0.9754 ± 0.0096` | `0.9426 ± 0.0324` | `158 / 12 / 278 / 7` | 0 |
| `RUN002` | K-Nearest Neighbours | Distance-based | Scaled | `0.9774 ± 0.0200` | `0.9604 ± 0.0200` | `0.9871 ± 0.0177` | `0.9059 ± 0.0436` | `0.9930 ± 0.0096` | `0.9444 ± 0.0286` | `154 / 16 / 283 / 2` | 0 |
| `RUN004` | Decision Tree | Tree-based | Unscaled | `0.9031 ± 0.0424` | `0.9143 ± 0.0305` | `0.9094 ± 0.0394` | `0.8588 ± 0.0962` | `0.9474 ± 0.0277` | `0.8802 ± 0.0501` | `146 / 24 / 270 / 15` | 0 |

---

## Interpretive Notes & Provisional Tuning Recommendation (`D07`)

- **No premature winner:** Top three baseline models (MLP Classifier, Logistic Regression, RBF SVM) sit within `0.0012` on mean CV ROC-AUC with overlapping fold SDs. Final candidate selection waits for Stage S05 tuning and `G06` freeze.
- **Error-profile trade-offs:** KNN shows the fewest false alarms (`2 FP` / `285 B`, Specificity `0.9930`) but misses `16` malignant records (`Recall = 0.9059`). MLP achieved the fewest missed malignant records (`6 FN` / `170 M`, Recall `0.9647`) alongside `4 FP`.
- **Provisional S05 tuning candidates (≥3 distinct families):** **SVM**, **Random Forest**, and **MLP Classifier** (matching course guide suggestion; pending team/M4 approval at STEP-027 before running CV search).
- **Gate G04 status:** `OPEN` locally — technical verification (`14/14` unit tests, 8/8 runs across 6 families, `0` warnings, held-out test unopened) is complete; awaits Kaggle public link verification and M3/M4/M5 peer review sign-off.

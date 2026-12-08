# Hyperparameter Tuning, Explainability (XAI) & Pre-Test Freeze Report (STEP-027–035)

**Project:** BreastWise AI · CSE431 Machine Learning · Fall 2026 · Group 05  
**Record date:** 2026-12-04 (Asia/Dhaka)  
**Protocol / Split:** `EVAL_PROTO_V1` · `SPLIT001` (`n_train = 455`: `285 B`, `170 M`; **held-out `n_test = 114` strictly unopened**)  
**Experiment ledgers:** `reports/experiments/s05_tuning_ledger.json`, `s05_tuning_trials_svm.csv` (50 trials), `s05_tuning_trials_random_forest.csv` (72 trials), `s05_tuning_trials_mlp.csv` (48 trials)  
**XAI report:** `reports/explainability/XAI001_report.json`  
**Frozen pipeline & manifest:** `models/frozen/breastwise_selected_pipeline.joblib` (SHA-256 `230A42D47A0F5BBAE0224B9A2B0E4251D3B2BF9A9C2FA490DC4344D2A4CFB4AC`), `models/frozen/freeze_manifest.json`  
**Tables & Figures:** `reports/tables/TAB09`–`TAB11`, `reports/figures/FIG10`–`FIG12`  
**Notebook:** [notebooks/04_tuning_and_explainability.ipynb](../notebooks/04_tuning_and_explainability.ipynb)

---

## 1. Preregistered Three-Model Tuning Comparison (Training-Only 5-Fold CV)

Three distinct classifier families were searched via `GridSearchCV(scoring={"roc_auc", "recall_m", "f1_m", "accuracy"}, refit="roc_auc", cv=StratifiedKFold(5, shuffle=True, random_state=42))` exclusively inside complete leakage-safe `Pipeline` objects on `X_train` (`n = 455`). Total candidate configurations = `170` (`850` CV fits), `0` failed trials, and `0` warnings.

| Exp ID | Model (Family) | Trials | Baseline → Tuned CV ROC-AUC | Baseline → Tuned Recall (M) | Baseline → Tuned Specificity | Baseline → Tuned F1 (M) | OOF FN / FP (Base → Tuned) | Best Pipeline Params & Boundary Notes |
|---|---|---:|---:|---:|---:|---:|---|---|
| `EXP001` | **Support Vector Machine** (`Kernel-based`) | 50 | `0.9944` → **`0.9963`** (`+0.0019`) | `0.9529` → **`0.9647`** (`+0.0118`) | `0.9825` → **`0.9895`** | `0.9614` → **`0.9732`** | `8/5` → **`6/3`** | `kernel='rbf', C=5.0, gamma=0.01, class_weight='balanced'` (no boundary hits) |
| `EXP002` | **Random Forest** (`Ensemble, bagging`) | 72 | `0.9892` → **`0.9921`** (`+0.0029`) | `0.9294` → **`0.9471`** (`+0.0176`) | `0.9754` → `0.9684` | `0.9426` → **`0.9464`** | `12/7` → `9/9` | `n_estimators=100, max_depth=None, min_samples_leaf=1, max_features='sqrt', class_weight='balanced'` (bounds: `n_estimators=100`, `min_samples_leaf=1`) |
| `EXP003` | **MLP Classifier** (`Neural network`) | 48 | `0.9956` → **`0.9961`** (`+0.0005`) | `0.9647` → `0.9647` (`0.0000`) | `0.9860` → `0.9825` | `0.9703` → `0.9675` | `6/4` → `6/5` | `hidden_layer_sizes=(32,), activation='tanh', alpha=0.1, learning_rate_init=0.001` (bounds: `alpha=0.1`, `lr=0.001`; converged cleanly in `258–338` iters) |

---

## 2. Candidate Selection & G06 Pre-Test Freeze (`FREEZE001`)

Applying the preregistered selection criterion across all **11 candidates** (`8` S04 baselines + `3` S05 tuned models, `reports/tables/TAB10_all_candidates_cv_ranking.csv`):
- **Shortlist within `0.002` of peak CV ROC-AUC (`>= 0.9943`):** `MOD-SVM-TUNE-01` (`0.9963`), `MOD-MLP-TUNE-01` (`0.9961`), `MOD-MLP-BASE-01` (`0.9956`), `MOD-LR-BASE-01` (`0.9956`), and `MOD-SVM-BASE-01` (`0.9944`).
- **Selected Frozen Candidate:** **`MOD-SVM-TUNE-01` (Tuned Support Vector Machine — `StandardScaler` + `SVC(kernel='rbf', C=5.0, gamma=0.01, class_weight='balanced')`)**.
  - Achieved the highest 5-fold CV ROC-AUC (`0.9963 ± 0.0054`), highest Accuracy (`0.9802 ± 0.0092`), highest Malignant Precision (`0.9823`), highest Specificity (`0.9895`, only `3 FP`), highest Malignant F1 (`0.9732`), tied highest Malignant Recall (`0.9647`, `6 FN`), `0` warnings, and `0` search boundary hits.
  - Emits continuous `decision_function` margin scores (threshold `0.0`); calibration to clinical probabilities was **not** evaluated (`D09`), and outputs are labeled as uncalibrated model scores.
- **Artifact & Reload Parity (`STEP-035`):** Serialized complete fitted pipeline to `models/frozen/breastwise_selected_pipeline.joblib` (SHA-256 `230A42D47A0F5BBAE0224B9A2B0E4251D3B2BF9A9C2FA490DC4344D2A4CFB4AC`), reloaded cleanly with `0.0` maximum score discrepancy across 10 training probe rows. **Held-out test (`n = 114`) remains strictly unopened.**

---

## 3. Global & Local Explainability (`XAI001` — Training Reference Only)

- **Methods:** `shap.PermutationExplainer` (`shap 0.54.1`, `50` training background rows, `120` stratified training evaluation rows, `max_evals=500`, `seed=42`) alongside `sklearn.inspection.permutation_importance` (`455` training rows, `scoring='roc_auc'`, `20` repeats). Pipeline feature-name alignment (`30` canonical features) verified directly.
- **Top Global SHAP Drivers (`mean |SHAP|`):** `texture_worst` (`0.3138`), `concave_points_mean` (`0.1935`), `symmetry_worst` (`0.1922`), `radius_worst` (`0.1914`), `concavity_worst` (`0.1900`), `perimeter_worst` (`0.1752`), `concavity_mean` (`0.1621`), `area_worst` (`0.1609`). Permutation importance also ranked `texture_worst` highest (`0.0049 ± 0.0015` ROC-AUC drop), followed by `radius_se` (`0.0021`) and `perimeter_se` (`0.0013`).
- **Pre-Registered Local Training OOF Cases (`additivity error <= 1.8e-15`):**
  1. **Canonical Benign (`B`, `train_pos=154`, OOF score `-2.0011`):** Driven negative toward Benign by `smoothness_worst` (`-0.290`), `symmetry_worst` (`-0.268`), `texture_worst` (`-0.214`), `radius_worst` (`-0.206`), and `concavity_worst=0.0` (`-0.185`).
  2. **Canonical Malignant (`M`, `train_pos=125`, OOF score `+2.3735`):** Driven positive toward Malignant by `concave_points_mean` (`+0.471`), `radius_se` (`+0.386`), `concavity_mean` (`+0.349`), `perimeter_se` (`+0.309`), and `radius_worst` (`+0.292`).
  3. **OOF False Positive (`train_pos=122`, True=`B`, OOF Pred=`M`, OOF score `+0.0291`):** Elevated concavity (`concavity_mean=0.4108`, `+0.257`; `concave_points_se=0.0528`, `+0.197`; `concavity_worst=0.8216`, `+0.163`) pushed the borderline OOF margin narrowly above `0.0`, partially offset by `compactness_se` (`-0.245`) and `fractal_dimension_se` (`-0.233`).
- **Bounded Caveats:** Attributions describe fitted SVM decision-margin behavior only, not biological causation. Strongly correlated nuclear geometry predictors (`radius`/`perimeter`/`area`) share attribution credit.

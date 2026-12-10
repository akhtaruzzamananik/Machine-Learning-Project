# Stage S07 — Pre-Test Freeze Reconfirmation & Held-Out Test Authorization (`STEP-042`)

**Project:** BreastWise: An Explainable Machine Learning-Based Breast Cancer Classification and Decision Support System  
**Course:** CSE431 Machine Learning · Fall 2026 · Group 05  
**Date:** 2026-12-10 (Asia/Dhaka)  
**Freeze ID:** `FREEZE001`  
**Protocol ID:** `EVAL_PROTO_V1`  
**Split ID:** `SPLIT001`

---

## 1. Pre-Evaluation Cryptographic Verification

Executed immediately prior to `STEP-043` (`2026-12-10`):

| Check | Registered Expected Value | Observed Pre-Test Result | Status |
|---|---|---|---|
| Held-out test status prior to run | `held_out_test_opened == false` | `False` | **PASS** |
| Selected candidate model ID | `MOD-SVM-TUNE-01` | `MOD-SVM-TUNE-01` | **PASS** |
| Operating threshold & score type | `0.0` (`decision_function (uncalibrated margin)`) | `0.0` | **PASS** |
| Raw UCI WDBC `wdbc.data` SHA-256 | `D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A` | Exact match | **PASS** |
| Locked split manifest `SPLIT001` SHA-256 | `DEE752B21F22A83F1F4C175A84568C7AD87F8BFFE0419EFD2D247BC117A44706` | Exact match | **PASS** |
| 30-Feature contract `v1.0.0` SHA-256 | `4948443F4B407B38D05111BD7C475FFDB29D651B0E67CC1AA3852C98865F8A09` | Exact match | **PASS** |
| Frozen pipeline `.joblib` SHA-256 | `230A42D47A0F5BBAE0224B9A2B0E4251D3B2BF9A9C2FA490DC4344D2A4CFB4AC` | Exact match (`18,127` bytes) | **PASS** |

---

## 2. Test-Set Exposure Audit & Confirmatory Scope

- **Exposure audit across S02–S06:** All exploratory data analysis (`S02`), preprocessing/scaling proofs (`S03`), eight baseline 5-fold CV evaluations (`S04`), 170-trial hyperparameter grid search & SHAP/Permutation XAI (`S05`), and Streamlit app parity tests (`S06`) were strictly restricted to `X_train` (`n_train = 455`) or synthetic aggregate-median profiles from `TAB03`. No held-out test row (`n_test = 114`: `72 B`, `42 M`) was scored, tuned on, or inspected prior to `STEP-043`.
- **No post-test modification rule:** `MOD-SVM-TUNE-01`, its `StandardScaler` preprocessing step, its `SVC(kernel='rbf', C=5.0, gamma=0.01, class_weight='balanced')` hyperparameters, and its `0.0` operating threshold are strictly locked. No model retraining, selection change, or threshold adjustment is permitted after viewing `STEP-043` test outputs.
- **Authorization:** Authorized by M2 (Akhtaruzzaman Anik) on `2026-12-10` for the single planned confirmatory final evaluation run (`EVAL_FINAL_TEST_S07`); peer review by M1/M3/M4/M5 to be recorded under Gate `G08`.

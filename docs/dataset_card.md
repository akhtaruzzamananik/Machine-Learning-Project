# Dataset Card — Wisconsin Diagnostic Breast Cancer (WDBC)

**Dataset ID:** `DS001`  
**Project:** BreastWise AI · CSE431 Machine Learning · Fall 2026 · Group 05  
**Record date:** 2026-11-21 (Asia/Dhaka)  
**Author / Recorded by:** M2 (Akhtaruzzaman Anik) executing S02 (`STEP-005`–`STEP-008`) — awaiting M1 (Al-Javin Nishu) & M4 (Rayan Ahmed) review  
**Related Decision:** `D04` (`docs/decisions.md`)

> **Educational use notice:** BreastWise AI is an educational machine-learning prototype built using a public research dataset. It is not a medical device and must not be used to diagnose, screen, or guide treatment. Any health concern should be discussed with a qualified healthcare professional.

---

## 1. Dataset Identity & Official Provenance

| Field | Verified Record (SOURCE FACT) |
|---|---|
| Official title | Breast Cancer Wisconsin (Diagnostic) — WDBC |
| Publisher / Repository | UC Irvine Machine Learning Repository (UCI ID: `17`) |
| Official repository URL | https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic |
| Official archive download URL | https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip |
| Official structured CSV URL | https://archive.ics.uci.edu/static/public/17/data.csv |
| Official DOI | `10.24432/C5DW2B` (https://doi.org/10.24432/C5DW2B) |
| Creators | Dr. William H. Wolberg, W. Nick Street, Olvi L. Mangasarian (University of Wisconsin–Madison; note: UCI API metadata duplicates Street as `"Nick Street"` and `"W. Street"`) |
| Donor | Nick Street |
| Year of dataset creation | `1993` (introductory paper: Street, Wolberg, & Mangasarian, IS&T/SPIE 1993, DOI: `10.1117/12.148698`) |
| Date donated to UCI | `1995-11-01` (`wdbc.names`: November 1995) |
| UCI last-updated metadata | `Fri Nov 03 2023` (from UCI API `GET /api/dataset?id=17`) |
| Project access / download date | `2026-11-21` (Asia/Dhaka) |

### Citation

- **Dataset citation (UCI):** Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993). *Breast Cancer Wisconsin (Diagnostic)* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5DW2B.
- **Introductory paper (`wdbc.names`):** Street, W. N., Wolberg, W. H., & Mangasarian, O. L. (1993). Nuclear feature extraction for breast tumor diagnosis. *IS&T/SPIE 1993 International Symposium on Electronic Imaging: Science and Technology*, Vol. 1905, pp. 861–870. https://doi.org/10.1117/12.148698.  
*(Confirm final report citation style under `D03` / `CR07` in `docs/course_requirements.md`.)*

---

## 2. File Provenance & Integrity Checksums (SHA-256)

All raw files are stored locally under the Git-ignored directory `data/raw/` and marked read-only (`attrib +R`). Raw bytes are never edited in place.

| Local Path (Ignored by Git) | Role | Size (bytes) | Verified SHA-256 |
|---|---|---:|---|
| `data/raw/breast+cancer+wisconsin+diagnostic.zip` | Official UCI archive | 51,284 | `BC154869EF13F753F9E2B5A17E248CFE1BA4B6721DB7C4DA9F4880E40B05D3AF` |
| `data/raw/extracted/wdbc.data` | **Canonical primary raw data file** (ASCII, comma-separated, no header) | 124,103 | `D606AF411F3E5BE8A317A5A8B652B425AAF0FF38CA683D5327FFFF94C3695F4A` |
| `data/raw/extracted/wdbc.names` | Official source documentation bundled in zip | 4,708 | `840E04E3F20F8A5B326892F3B9CBC01C4CD6F7E6C597630B701EF6C0AC79F5EF` |
| `data/raw/uci_dataset_17_metadata.json` | Snapshot of UCI API metadata (`id=17`) | 7,371 | `C129484733A4D262158C583E69AFBA393E0E5909B9E7DAD228C438A7B62830F9` |
| `data/raw/uci_data.csv` | Cross-check copy of UCI `data.csv` | 125,031 | `3487B754FF02C93CDC8A18AFAFE223961D9CFBFDB932E57483E52581042767D7` |

### Documented Representation Difference Between UCI Files

Inspecting both official UCI downloads revealed a structural representation difference that must be accounted for in reproducible loaders:
1. **`wdbc.data` (inside official zip — canonical project source):** Headerless ASCII CSV with 32 columns: Column 1 = `id`, **Column 2 = `diagnosis` (`M`/`B`)**, Columns 3–12 = `*_mean`, Columns 13–22 = `*_se`, Columns 23–32 = `*_worst` (named from `wdbc.names` Section 7).
2. **`data.csv` (UCI static CSV endpoint):** Includes a header row (`ID`, `radius1`…`fractal_dimension3`, `Diagnosis`), uses numeric suffixes `1`/`2`/`3` instead of `mean`/`se`/`worst`, and moves **`Diagnosis` to Column 32 (last column)**.
3. **Cross-check:** After aligning column names and order, all 569 IDs, diagnosis labels, and 30 predictor values in `wdbc.data` and `uci_data.csv` match identically (verified in `src/data/run_s02_audit_and_eda.py`).

---

## 3. Use Terms, License & Project Storage Policy

| Aspect | Verified Status |
|---|---|
| Official UCI page license | **Creative Commons Attribution 4.0 International (CC BY 4.0)** — verified directly from the UCI dataset page HTML on `2026-11-21` (`https://creativecommons.org/licenses/by/4.0/legalcode`). |
| Permission to use vs redistribute | CC BY 4.0 permits use, adaptation, and sharing with appropriate attribution. **However**, project repository policy (`README.md`, `.gitignore`, OS Section 10.1) is stricter: **no raw dataset files, derived tables, or row-level records may be committed or pushed to GitHub.** |
| Canonical raw storage | Local ignored folder `data/raw/` only; Kaggle EDA notebook fetches the official UCI zip directly at runtime and verifies its SHA-256 checksum rather than relying on an unofficial Kaggle CSV mirror. |
| Privacy / classroom demo rule | Public de-identified benchmark records or synthetic/demo inputs only (`RF18`). Real patient records or personal identifiers are strictly excluded. |

---

## 4. Verified Data Shape, Target & Predictor Schema

Verified directly from `wdbc.data` via `src/data/load_wdbc.py` (reconciling the course guide's stated 569 rows / 30 predictors):

- **Total rows (prediction units):** `569` digitized FNA breast-mass records
- **Total columns:** `32` (`1` identifier + `1` target + `30` numeric predictors)
- **Identifier column (excluded from predictors):** `id` (`int64`, `569` unique values, `0` duplicates)
- **Target column:** `diagnosis` (`string`), exact observed values `{"B", "M"}`
  - `B` (Benign): **`357` records (`62.74%`)**
  - `M` (Malignant — **planned positive class**): **`212` records (`37.26%`)**
  - Benign-to-Malignant ratio: **`1.68 : 1`**
- **Numeric predictors (`30` `float64` columns):** Ten real-valued cell-nucleus descriptors computed per digitized fine needle aspirate (FNA) image across three aggregations — **Mean** (cols 3–12), **Standard Error (`se`)** (cols 13–22), and **"Worst" / largest** (mean of the three largest values, cols 23–32):
  1. `radius` (mean of distances from center to points on the perimeter)
  2. `texture` (standard deviation of gray-scale values)
  3. `perimeter`
  4. `area`
  5. `smoothness` (local variation in radius lengths)
  6. `compactness` (`perimeter^2 / area - 1.0`)
  7. `concavity` (severity of concave portions of the contour)
  8. `concave_points` (number of concave portions of the contour)
  9. `symmetry`
  10. `fractal_dimension` (`"coastline approximation" - 1`)
- **Precision note (`wdbc.names`):** Feature values are recorded with four significant digits; source documentation does not supply physical/clinical measurement units (`units: null` in UCI metadata), so measurements are reported on the digitized-image source scale without inventing clinical units.

---

## 5. Data Quality Summary & Transform History

Full non-destructive audit details are recorded in [docs/data_quality_audit.md](./data_quality_audit.md) and `reports/tables/TAB01`–`TAB04`.

- **Missing / sentinel / non-finite / negative values:** `0` across all 32 columns.
- **Duplicate IDs / exact duplicate rows / duplicate predictor vectors:** `0`.
- **Zero-value predictors:** Exactly `13` records (all `13` labeled `B`) have `0.0` across all six concavity/concave-points columns (`concavity_*`, `concave_points_*`), consistent with cell contours having no measured concave portions; retained as valid numeric observations.
- **Outliers (`1.5 × IQR` rule, descriptive only):** Right-skewed features (especially `area_se` with `65` flagged points [`11.42%`], `perimeter_se` and `radius_se` with `38` [`6.68%`] each, and `area_worst` with `35` [`6.15%`]) contain extreme high values. **No rows were modified or removed in S02**; any preprocessing/scaling decision is deferred to Stage S03 (`STEP-015`–`STEP-016`) inside training-only Pipelines.
- **Transform history:** `DS001` (raw read-only intake only). No derived cleaned dataset created in S02.

---

## 6. Population, Provenance Unknowns & Dataset Limitations

1. **Historical single-institution cohort:** Data originated from digitized FNA images collected at the University of Wisconsin–Madison in the early 1990s (`1993` creation / `1995` donation). Modern imaging, digitization, pathology protocols, and clinical populations differ substantially.
2. **Demographics NOT REPORTED:** UCI metadata lists `demographics: []`. Patient age, sex, ethnicity, clinical history, symptom presentation, and inclusion/exclusion enrollment criteria are **not reported** in `wdbc.names` or UCI metadata. Subgroup fairness or demographic generalization cannot be evaluated.
3. **Small sample size (`N = 569`):** Limited statistical power for small held-out test subsets; class-specific metrics (malignant recall, specificity) will have noticeable finite-sample variability.
4. **Measurement-level, not patient-symptom data:** Predictors represent image-derived nuclear geometry from FNA slides, not patient self-reported symptoms, physical exam findings, or mammogram pixels.
5. **Multicollinearity:** Strong mathematical correlation exists among size features (`radius`, `perimeter`, `area`) and contour features (`concavity`, `concave_points`), which affects linear coefficient stability and feature-attribution interpretation.
6. **Non-clinical scope:** Performance on this benchmark does not establish clinical validity, screening utility, or diagnostic safety.

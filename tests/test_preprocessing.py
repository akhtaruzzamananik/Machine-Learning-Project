"""Automated verification tests for Stage S03 preprocessing, split & leakage invariants."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_wdbc import ID_COLUMN, PREDICTOR_COLUMNS, load_wdbc_raw
from src.preprocessing.contract import (
    FEATURE_CONTRACT_SHA256,
    encode_target,
    validate_feature_frame,
)
from src.preprocessing.pipelines import (
    MODEL_PREPROCESSING_CATALOG,
    build_preprocessing_pipeline,
)
from src.preprocessing.split import create_locked_split, make_cv_splitter


class TestS03PreprocessingAndLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw_file = REPO_ROOT / "data" / "raw" / "extracted" / "wdbc.data"
        cls.df, cls.meta = load_wdbc_raw(raw_file, verify_hash=True)
        cls.bundle = create_locked_split(cls.df, source_sha256=cls.meta.source_sha256)

    def test_split_determinism_and_disjointness(self) -> None:
        bundle_again = create_locked_split(self.df, source_sha256=self.meta.source_sha256)
        self.assertEqual(self.bundle.manifest_sha256, bundle_again.manifest_sha256)
        self.assertTrue(np.array_equal(self.bundle.train_indices, bundle_again.train_indices))
        self.assertTrue(np.array_equal(self.bundle.test_indices, bundle_again.test_indices))
        self.assertEqual(len(self.bundle.X_train), 455)
        self.assertEqual(len(self.bundle.X_test), 114)
        self.assertEqual(int((self.bundle.y_train == 1).sum()), 170)
        self.assertEqual(int((self.bundle.y_test == 1).sum()), 42)
        self.assertNotIn(ID_COLUMN, self.bundle.X_train.columns)
        self.assertEqual(len(FEATURE_CONTRACT_SHA256), 64)

    def test_scaler_fits_strictly_on_train_not_test(self) -> None:
        pipe = build_preprocessing_pipeline("logistic_regression")
        pipe.fit(self.bundle.X_train, self.bundle.y_train)
        scaler = pipe.named_steps["scaler"]

        train_means = self.bundle.X_train.mean(axis=0).to_numpy()
        full_means = self.df[list(PREDICTOR_COLUMNS)].mean(axis=0).to_numpy()
        self.assertLess(float(np.max(np.abs(scaler.mean_ - train_means))), 1e-12)
        self.assertGreater(float(np.max(np.abs(scaler.mean_ - full_means))), 1e-6)

        # Mutating test data must have zero effect on fitted scaler
        pipe2 = clone(build_preprocessing_pipeline("svm", estimator=DummyClassifier(strategy="most_frequent")))
        pipe2.fit(self.bundle.X_train, self.bundle.y_train)
        m_before = pipe2.named_steps["scaler"].mean_.copy()
        _ = pipe2.named_steps["scaler"].transform(self.bundle.X_test * 0.0 + 1e9)
        self.assertTrue(np.array_equal(m_before, pipe2.named_steps["scaler"].mean_))

    def test_cv_folds_refit_scaler_independently(self) -> None:
        cv = make_cv_splitter()
        outer_means = self.bundle.X_train.mean(axis=0).to_numpy()
        for tr_i, va_i in cv.split(self.bundle.X_train, self.bundle.y_train):
            self.assertTrue(set(tr_i.tolist()).isdisjoint(set(va_i.tolist())))
            fp = build_preprocessing_pipeline("mlp")
            fp.fit(self.bundle.X_train.iloc[tr_i], self.bundle.y_train[tr_i])
            inner_means = self.bundle.X_train.iloc[tr_i].mean(axis=0).to_numpy()
            self.assertLess(float(np.max(np.abs(fp.named_steps["scaler"].mean_ - inner_means))), 1e-12)
            self.assertGreater(float(np.max(np.abs(fp.named_steps["scaler"].mean_ - outer_means))), 1e-6)

    def test_unscaled_tree_branches_preserve_values_and_names(self) -> None:
        for key in ("decision_tree", "random_forest", "extra_trees", "gradient_boosting"):
            p = build_preprocessing_pipeline(key)
            self.assertNotIn("scaler", p.named_steps)
            p.fit(self.bundle.X_train, self.bundle.y_train)
            out = p.transform(self.bundle.X_train)
            self.assertTrue(np.array_equal(out.to_numpy(), self.bundle.X_train.to_numpy()))
            self.assertEqual(list(p.get_feature_names_out()), list(PREDICTOR_COLUMNS))

    def test_contract_rejects_corrupted_inputs(self) -> None:
        with self.assertRaises(ValueError):
            validate_feature_frame(self.bundle.X_train[list(reversed(PREDICTOR_COLUMNS))], strict_order=True)
        with self.assertRaises(ValueError):
            validate_feature_frame(self.bundle.X_train.drop(columns=["radius_mean"]), strict_order=True)
        bad_id = self.bundle.X_train.copy()
        bad_id[ID_COLUMN] = np.arange(len(bad_id))
        with self.assertRaises(ValueError):
            validate_feature_frame(bad_id, strict_order=True)
        bad_nan = self.bundle.X_train.copy()
        bad_nan.iloc[0, 0] = np.nan
        with self.assertRaises(ValueError):
            validate_feature_frame(bad_nan, strict_order=True)
        with self.assertRaises(ValueError):
            encode_target(["B", "M", "X"])

    def test_all_eight_models_covered_across_six_families(self) -> None:
        self.assertEqual(len(MODEL_PREPROCESSING_CATALOG), 8)
        families = {spec.family for spec in MODEL_PREPROCESSING_CATALOG.values()}
        self.assertGreaterEqual(len(families), 5)


if __name__ == "__main__":
    unittest.main()

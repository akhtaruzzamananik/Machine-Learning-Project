"""Verification tests for STEP-006 / STEP-007 deterministic WDBC intake contract."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.load_wdbc import (
    EXPECTED_WDBC_DATA_SHA256,
    ID_COLUMN,
    PREDICTOR_COLUMNS,
    audit_wdbc_quality,
    compute_sha256,
    load_wdbc_raw,
)


class TestWDBCIntakeContract(unittest.TestCase):
    def setUp(self) -> None:
        self.raw_file = REPO_ROOT / "data" / "raw" / "extracted" / "wdbc.data"

    def test_load_verified_raw_preserves_hash_and_counts(self) -> None:
        sha_before = compute_sha256(self.raw_file)
        df, meta = load_wdbc_raw(self.raw_file, verify_hash=True)
        sha_after = compute_sha256(self.raw_file)

        self.assertEqual(sha_before, EXPECTED_WDBC_DATA_SHA256)
        self.assertEqual(sha_after, EXPECTED_WDBC_DATA_SHA256)
        self.assertEqual(df.shape, (569, 32))
        self.assertEqual(meta.n_predictors, 30)
        self.assertEqual(meta.class_counts, {"B": 357, "M": 212})
        self.assertNotIn(ID_COLUMN, PREDICTOR_COLUMNS)

        audit = audit_wdbc_quality(df, meta)
        self.assertTrue(audit["schema_verification"]["matches_wdbc_names_row_count_569"])
        self.assertTrue(audit["schema_verification"]["matches_wdbc_names_class_counts_B357_M212"])
        self.assertEqual(audit["quality_audit"]["total_missing_values"], 0)
        self.assertEqual(audit["quality_audit"]["duplicate_ids"], 0)
        self.assertEqual(audit["quality_audit"]["exact_duplicate_rows"], 0)

    def test_fails_loudly_on_sentinel_missing_token(self) -> None:
        valid_lines = self.raw_file.read_text(encoding="ascii").splitlines()[:5]
        fields = valid_lines[0].split(",")
        fields[5] = "?"
        bad_lines = [",".join(fields), *valid_lines[1:]]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_sentinel.data"
            p.write_text("\n".join(bad_lines) + "\n", encoding="ascii")
            with self.assertRaises(ValueError):
                load_wdbc_raw(p, verify_hash=False)

    def test_fails_loudly_on_unexpected_target_label(self) -> None:
        valid_lines = self.raw_file.read_text(encoding="ascii").splitlines()[:5]
        fields = valid_lines[0].split(",")
        fields[1] = "X"
        bad_lines = [",".join(fields), *valid_lines[1:]]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_target.data"
            p.write_text("\n".join(bad_lines) + "\n", encoding="ascii")
            with self.assertRaises(ValueError):
                load_wdbc_raw(p, verify_hash=False)

    def test_fails_loudly_on_wrong_column_count(self) -> None:
        valid_lines = self.raw_file.read_text(encoding="ascii").splitlines()[:5]
        fields = valid_lines[0].split(",")[:-1]
        bad_lines = [",".join(fields), *valid_lines[1:]]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad_width.data"
            p.write_text("\n".join(bad_lines) + "\n", encoding="ascii")
            with self.assertRaises(ValueError):
                load_wdbc_raw(p, verify_hash=False)


if __name__ == "__main__":
    unittest.main()

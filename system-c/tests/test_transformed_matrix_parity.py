import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "bundle"))
import adapter  # noqa: E402


class TransformedMatrixParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import numpy
            from scipy import sparse
        except ImportError:
            raise unittest.SkipTest("numpy/scipy model runtime is required") from None
        cls.np = numpy
        cls.sparse = sparse

    def test_nan_masks_are_compared_separately_from_finite_values(self):
        np = self.np
        ref = np.asarray([[1.0, np.nan, 0.0]])
        same = np.asarray([[1.0, np.nan, 0.0]])
        equal, difference, details = adapter._matrix_equal(ref, same)
        self.assertTrue(equal)
        self.assertEqual(difference, 0.0)
        self.assertEqual(details["reference_nan_count"], 1)
        self.assertEqual(details["nan_mask_mismatch_count"], 0)

        mismatch = np.asarray([[1.0, 2.0, np.nan]])
        equal, _, details = adapter._matrix_equal(ref, mismatch)
        self.assertFalse(equal)
        self.assertEqual(details["nan_mask_mismatch_count"], 2)

    def test_sparse_dense_semantics_and_infinities_are_not_ignored(self):
        np, sparse = self.np, self.sparse
        dense = np.asarray([[0.0, 1.0]])
        csr = sparse.csr_matrix(dense)
        equal, _, details = adapter._matrix_equal(dense, csr)
        self.assertFalse(equal)
        self.assertEqual(details["reason"], "sparse_dense_representation_mismatch")

        ref = np.asarray([[np.inf]])
        equal, _, details = adapter._matrix_equal(ref, ref.copy())
        self.assertFalse(equal)
        self.assertEqual(details["infinity_count"], 2)

    def test_mismatch_report_contains_fixture_column_values_and_origin(self):
        np = self.np
        fixture = {"id":"row-017", "row_index":17,
                   "endpoint_id":"GET /api/users/:id", "http_method":"GET",
                   "missing_features":[], "unknown_categories":[]}
        report = adapter._matrix_mismatches(
            np.asarray([[0.0, 1.0]]), np.asarray([[0.0, 0.0]]),
            ["numeric__cpu_utilization_pct", "categorical__endpoint_id_GET"],
            fixture, {"endpoint_id":"GET /api/users/:id", "http_method":"GET"},
            {"categorical_features":["endpoint_id", "http_method"]})
        self.assertEqual(report["fixture"]["id"], "row-017")
        self.assertEqual(report["mismatching_column_count"], 1)
        self.assertEqual(report["mismatching_columns"][0]["index"], 1)
        self.assertEqual(report["mismatching_columns"][0]["expected"], 1.0)
        self.assertEqual(report["mismatching_columns"][0]["actual"], 0.0)
        self.assertEqual(report["mismatching_columns"][0]["likely_origin"],
                         "one_hot_encoding_or_category_offset")
        bounded = adapter._matrix_mismatches(
            np.ones((1, 10)), np.zeros((1, 10)), [f"numeric__x{i}" for i in range(10)],
            fixture, {"endpoint_id":"GET /api/users/:id", "http_method":"GET"},
            {"categorical_features":["endpoint_id", "http_method"]}, max_columns=3)
        self.assertEqual(bounded["mismatching_column_count"], 10)
        self.assertEqual(len(bounded["mismatching_columns"]), 3)
        self.assertEqual(bounded["additional_columns_omitted"], 7)


if __name__ == "__main__":
    unittest.main()

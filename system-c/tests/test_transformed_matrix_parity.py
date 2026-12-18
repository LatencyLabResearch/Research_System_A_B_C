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


if __name__ == "__main__":
    unittest.main()

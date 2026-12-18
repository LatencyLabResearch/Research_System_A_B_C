import importlib.util
import math
import sys
import unittest
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[1] / "inference" / "benchmark.py"
spec = importlib.util.spec_from_file_location("inference_benchmark", BENCHMARK)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class BenchmarkUtilityTests(unittest.TestCase):
    def test_distribution_reports_tail_latency_and_throughput(self):
        result = benchmark.distribution([1, 2, 3, 4, 5], elapsed_s=2.0)
        self.assertEqual(result["mean_ms"], 3)
        self.assertEqual(result["median_ms"], 3)
        self.assertEqual(result["p95_ms"], 5)
        self.assertEqual(result["p99_ms"], 5)
        self.assertEqual(result["max_ms"], 5)
        self.assertEqual(result["throughput_per_s"], 2.5)

    def test_representative_rows_cover_supported_pairs_and_preserve_feature_order(self):
        features = ["endpoint_id", "http_method", "payload_size_kb"]
        contract = {"feature_names":features, "_categorical_vocabulary": {
            "endpoint_id":[endpoint for endpoint, _ in benchmark.SUPPORTED],
            "http_method":["GET", "POST", "PATCH"]}}
        rows = benchmark.representative_rows(contract)
        self.assertEqual(len(rows), 18)
        self.assertTrue(all(list(row) == features for row in rows))
        self.assertEqual({(row["endpoint_id"], row["http_method"]) for row in rows},
                         set(benchmark.SUPPORTED))
        self.assertEqual({row["payload_size_kb"] for row in rows}, {0.0, 0.001, 32.0})

    def test_stage_summaries_skip_missing_and_nonfinite_values(self):
        result = benchmark.stage_distributions([
            {"feature_mapping_ms":1.0},
            {"feature_mapping_ms":3.0, "preprocessing_ms":float("nan")},
            {"estimator_prediction_ms":0.5},
        ])
        self.assertEqual(result["feature_mapping_ms"]["count"], 2)
        self.assertEqual(result["feature_mapping_ms"]["mean_ms"], 2.0)
        self.assertNotIn("preprocessing_ms", result)
        self.assertEqual(result["estimator_prediction_ms"]["count"], 1)


if __name__ == "__main__":
    unittest.main()

import importlib.util
import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

BENCHMARK = Path(__file__).resolve().parents[1] / "inference" / "benchmark.py"
spec = importlib.util.spec_from_file_location("inference_benchmark", BENCHMARK)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class BenchmarkUtilityTests(unittest.TestCase):
    def test_expanded_rows_include_edges_and_are_deterministic(self):
        contract = json.loads((BENCHMARK.parent / "bundle" / "contract.json").read_text())
        contract["_categorical_vocabulary"] = {
                "endpoint_id":[endpoint for endpoint, _ in benchmark.SUPPORTED],
                "http_method":["GET", "POST", "PATCH"]}
        first = benchmark.expanded_rows(contract, count=8)
        self.assertEqual(first, benchmark.expanded_rows(contract, count=8))
        self.assertEqual(len(first), 29)
        self.assertTrue(any(all(row[name] is None for name in contract["feature_names"]
                                if name not in contract["categorical_features"]) for row in first))
        self.assertTrue(any(row["endpoint_id"] is None for row in first))
        self.assertTrue(any(row["endpoint_id"] == "__parity_unknown_category__" for row in first))

    def test_first_missing_numeric_parity_fixture_retains_python_none(self):
        contract = json.loads((BENCHMARK.parent / "bundle" / "contract.json").read_text())
        contract["_categorical_vocabulary"] = {
            "endpoint_id":[endpoint for endpoint, _ in benchmark.SUPPORTED],
            "http_method":["GET", "POST", "PATCH"]}
        row = benchmark.expanded_rows(contract)[18]
        self.assertIsNone(row["complexity_score"])

    def test_cw_parity_fixture_uses_only_its_categorical_vocabulary(self):
        contract = json.loads((BENCHMARK.parent / "bundle" / "contract.cw.json").read_text())
        contract["_categorical_vocabulary"] = {
            "endpoint_id":[endpoint for endpoint, _ in benchmark.SUPPORTED]}
        rows = benchmark.expanded_rows(contract, count=8)
        self.assertEqual(list(rows[0]), contract["feature_names"])
        self.assertTrue(all("http_method" not in row for row in rows))
        self.assertTrue(any(row["endpoint_id"] == "__parity_unknown_category__" for row in rows))
        self.assertTrue(any(all(row[name] is None for name in contract["feature_names"]
                                if name != "endpoint_id") for row in rows))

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

    def test_stage_summaries_skip_unavailable_but_reject_nonfinite_values(self):
        result = benchmark.stage_distributions([
            {"feature_mapping_ms":1.0},
            {"feature_mapping_ms":3.0},
            {"estimator_prediction_ms":0.5},
        ])
        self.assertEqual(result["feature_mapping_ms"]["count"], 2)
        self.assertEqual(result["feature_mapping_ms"]["mean_ms"], 2.0)
        self.assertNotIn("preprocessing_ms", result)
        self.assertEqual(result["estimator_prediction_ms"]["count"], 1)
        with self.assertRaisesRegex(ValueError, "non-finite timing measurement: preprocessing_ms"):
            benchmark.stage_distributions([{"preprocessing_ms":float("nan")}])

    def test_empty_measurements_remain_unavailable_with_zero_count(self):
        result = benchmark.distribution([], elapsed_s=2.0)
        self.assertEqual(result, {"count":0, "throughput_per_s":None, "elapsed_s":2.0})

    def test_nonfinite_timing_is_an_explicit_failure(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                benchmark.distribution([1.0, value])
            with self.assertRaisesRegex(ValueError, "non-finite timing"):
                benchmark.stage_distributions([{"preprocessing_ms":value}])

    def test_prediction_parity_rejects_nonfinite_and_reports_mismatch(self):
        self.assertTrue(benchmark.prediction_parity([1.0, 2.0], [1.0, 2.0])["passed"])
        mismatch = benchmark.prediction_parity([1.0], [2.0])
        self.assertFalse(mismatch["passed"])
        self.assertEqual(mismatch["error"], "prediction_parity_mismatch")
        for value in (float("nan"), float("inf")):
            report = benchmark.prediction_parity([1.0], [value])
            self.assertFalse(report["passed"])
            self.assertEqual(report["error"], "non_finite_prediction")

    def test_result_serializes_strictly_and_identifies_unexpected_nonfinite_path(self):
        valid = {"latency":benchmark.distribution([1.0, 2.0]),
                 "stages":benchmark.stage_distributions([{"preprocessing_ms":1.0}])}
        safe, failures = benchmark.json_safe_diagnostics(valid)
        self.assertEqual(failures, [])
        json.dumps(safe, allow_nan=False)

        safe, failures = benchmark.json_safe_diagnostics({"audit":{"value":float("nan")}})
        self.assertIsNone(safe["audit"]["value"])
        self.assertEqual(failures[0]["path"], "$.audit.value")
        self.assertEqual(failures[0]["value"], "NaN")
        json.dumps({**safe, "diagnostic_failures":failures}, allow_nan=False)

    def test_diagnostic_exception_is_reported_as_valid_json(self):
        completed = subprocess.run(
            [sys.executable, str(BENCHMARK), "--mode", "model", "--bundle",
             str(BENCHMARK.parent / "missing_bundle_for_test")],
            check=True, capture_output=True, text=True)
        result = json.loads(completed.stdout, parse_constant=lambda value:
                            (_ for _ in ()).throw(ValueError(value)))
        self.assertEqual(result["status"], "diagnostic_error")
        self.assertEqual(result["diagnostic_error"]["type"], "FileNotFoundError")


if __name__ == "__main__":
    unittest.main()

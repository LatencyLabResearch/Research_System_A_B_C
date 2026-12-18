"""Deserialise the frozen candidate and compare one genuine row to ML predict."""
import hashlib
import importlib.metadata
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "system-c" / "inference" / "bundle"
sys.path.insert(0, str(BUNDLE))
import adapter  # noqa: E402


class ModelReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        expected = {
            "numpy": "2.5.5", "pandas": "2.3.3", "scipy": "1.18.1",
            "scikit-learn": "1.9.1", "xgboost": "3.4.1", "joblib": "1.6.0",
            "threadpoolctl": "3.8.0",
        }
        if sys.version_info[:3] != (3, 13, 3):
            raise unittest.SkipTest("use the model's recorded Python 3.13.3 runtime")
        for package, version in expected.items():
            try:
                actual = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                raise unittest.SkipTest(f"missing model runtime dependency: {package}") from None
            if actual != version:
                raise unittest.SkipTest(f"{package} must be {version}, found {actual}")

    def test_artifact_order_preprocessing_single_row_and_parity(self):
        import joblib
        import pandas as pd

        contract_path = BUNDLE / "contract.json"
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        artifact = ROOT / contract["artifact_source"]
        # digest = hashlib.file_digest(artifact.open("rb"), "sha256").hexdigest()
        with artifact.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        self.assertEqual(digest, contract["artifact_sha256"])
        model = adapter.load_model(artifact, contract)
        self.assertEqual(list(model.feature_names_in_), contract["feature_names"])
        self.assertEqual(set(contract["_categorical_vocabulary"]), {"endpoint_id", "http_method"})
        self.assertTrue(all(contract["_categorical_vocabulary"].values()))

        source = ROOT / "ml/reports/ml/request_source_inspection/request_samples_system_a_system_b.json"
        samples = json.loads(source.read_text(encoding="utf-8-sig"))
        rows = [row for group in samples for row in group.get("rows", [])]
        row = next(row for row in rows if row.get("response_time_ms") is not None)
        context = self.context_from_real_row(row)
        env = {"C_FEATURE_MAPPING_MODE": "reference_backend_experimental",
               "C_REFERENCE_BACKEND_ID": "instance1", "C_HEALTH_TTL_MS": "5000"}
        with patch.dict(os.environ, env):
            features = adapter.build_features(context, contract)
        self.assertEqual(list(features), contract["feature_names"])
        pipeline_row = pd.DataFrame([[features[name] for name in contract["feature_names"]]],
                                    columns=contract["feature_names"])
        pipeline_prediction = joblib.load(artifact).predict(pipeline_row)
        expected = max(0.0, float(pipeline_prediction[0]))
        actual = adapter.predict_ms(model, features, contract)
        self.assertEqual(actual, expected)
        profiled, timings = adapter.predict_profiled(model, features, contract)
        self.assertAlmostEqual(profiled, expected, delta=max(1e-9, abs(expected) * 1e-7))
        self.assertTrue(all(value >= 0 for value in timings.values()))
        self.assertEqual(set(timings), {
            "feature_validation_ms", "dataframe_build_ms", "preprocessing_ms",
            "estimator_prediction_ms", "output_validation_ms", "inference_ms",
        })
        self.assertGreaterEqual(actual, 0.0)

    @staticmethod
    def context_from_real_row(row):
        now = 10000
        telemetry = {"observed_at_ms": now}
        for name in (
            "cpu_utilization_pct", "memory_usage_mb", "active_connections",
            "event_loop_lag_ms", "rolling_avg_cpu_5s", "req_per_sec",
            "rolling_avg_latency_5s", "p95_latency_5s", "p99_latency_5s",
        ):
            telemetry[name] = row[name]
        count = int(row["instance_count"])
        peers = []
        for index in range(1, count + 1):
            peers.append({"id": f"instance{index}", "telemetry": {
                "healthy": True, "observed_at_ms": now,
                "serving_features": telemetry if index == 1 else dict(telemetry),
            }})
        content_length = int(round(float(row["payload_size_kb"]) * 1024))
        return {
            "schema_version": 1,
            "observed_at_ms": now,
            "request": {
                "endpoint_id": row["endpoint_id"], "http_method": row["http_method"],
                "complexity_score": row["complexity_score"],
                "db_query_count": row["db_query_count"],
                "content_length_bytes": content_length,
            },
            "pool": {"instance_count": count, "peers": peers},
        }


class PredictionValidationTests(unittest.TestCase):
    def test_single_prediction_finite_and_nonnegative(self):
        self.assertEqual(adapter._single_finite_nonnegative([12.5]), 12.5)
        self.assertEqual(adapter._single_finite_nonnegative([-1.0]), 0.0)
        for invalid in ([], [1, 2], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                adapter._single_finite_nonnegative(invalid)


if __name__ == "__main__":
    unittest.main()

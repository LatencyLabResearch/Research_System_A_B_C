"""Deserialise the frozen candidate and compare one genuine row to ML predict."""
import hashlib
import importlib.metadata
import json
import math
import os
import sys
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / "system-c" / "inference" / "bundle"
sys.path.insert(0, str(BUNDLE.parent))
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

    def test_cw_artifact_metadata_order_and_single_row_parity(self):
        import benchmark
        contract = json.loads((BUNDLE / "contract.cw.json").read_text(encoding="utf-8"))
        artifact = ROOT / contract["artifact_source"]
        with artifact.open("rb") as stream:
            self.assertEqual(hashlib.file_digest(stream, "sha256").hexdigest(),
                             contract["artifact_sha256"])
        model = adapter.load_model(artifact, contract)
        self.assertEqual(list(model.feature_names_in_), contract["feature_names"])
        self.assertEqual(len(contract["feature_names"]), 12)
        self.assertEqual(set(contract["_categorical_vocabulary"]), {"endpoint_id"})
        rows = benchmark.expanded_rows(contract)
        optimizer = adapter.build_single_row_preprocessor(model, contract)
        parity = adapter.verify_single_row_preprocessor(model, optimizer, rows, contract)
        self.assertTrue(parity["passed"], parity)
        self.assertEqual(parity["max_abs_matrix_difference"], 0.0)
        self.assertTrue(parity["prediction_parity"], parity)

        context = benchmark.make_context("cw-model-reference")
        for name in ("http_method", "complexity_score", "db_query_count"):
            context["request"].pop(name)
        with patch.dict(os.environ, {"C_FEATURE_MAPPING_MODE":"reference_backend_experimental",
                                     "C_REFERENCE_BACKEND_ID":"instance1"}):
            mapped = adapter.build_features(context, contract)
        self.assertEqual(list(mapped), contract["feature_names"])
        self.assertEqual(adapter.predict_ms(model, mapped, contract),
                         adapter._single_finite_nonnegative(model.predict(
                             adapter._dataframe(mapped, contract))))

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

    def test_pipeline_split_stage_parity_for_all_supported_endpoints_and_edges(self):
        contract = json.loads((BUNDLE / "contract.json").read_text(encoding="utf-8"))
        artifact = ROOT / contract["artifact_source"]
        with artifact.open("rb") as file:
            digest_before = hashlib.file_digest(file, "sha256").hexdigest()
        model = adapter.load_model(artifact, contract)
        endpoint_methods = (
            ("GET /api/users/:id", "GET"),
            ("GET /api/orders/:id", "GET"),
            ("POST /api/orders", "POST"),
            ("PATCH /api/orders/:id/status", "PATCH"),
            ("GET /api/reports/user-orders", "GET"),
            ("GET /api/analytics/order-summary", "GET"),
        )
        vocabulary = contract["_categorical_vocabulary"]
        with patch.dict(os.environ, {"C_FEATURE_MAPPING_MODE": "reference_backend_experimental",
                                     "C_REFERENCE_BACKEND_ID": "instance1",
                                     "C_HEALTH_TTL_MS": "5000"}):
            for endpoint, method in endpoint_methods:
                self.assertIn(endpoint, vocabulary["endpoint_id"])
                self.assertIn(method, vocabulary["http_method"])
                for content_length, telemetry in self.edge_inputs():
                    context = self.context_for_endpoint(endpoint, method, content_length, telemetry)
                    features = adapter.build_features(context, contract)
                    self.assertEqual(list(features), contract["feature_names"])
                    reference = adapter.predict_ms(model, features, contract)
                    pipeline_profiled, pipeline_stages = adapter.predict_pipeline_profiled(
                        model, features, contract)
                    candidate, candidate_stages = adapter.predict_profiled(model, features, contract)
                    tolerance = max(1e-9, abs(reference)*1e-7)
                    self.assertAlmostEqual(pipeline_profiled, reference, delta=tolerance)
                    self.assertAlmostEqual(candidate, reference, delta=tolerance,
                                           msg=f"parity failed for {endpoint}, payload={content_length}")
                    self.assertTrue(all(math.isfinite(value) and value >= 0
                                        for value in pipeline_stages.values()))
                    self.assertTrue(all(math.isfinite(value) and value >= 0
                                        for value in candidate_stages.values()))
        with artifact.open("rb") as file:
            self.assertEqual(hashlib.file_digest(file, "sha256").hexdigest(), digest_before)

    def test_single_row_transform_and_prediction_parity_expanded_corpus(self):
        import benchmark
        contract = json.loads((BUNDLE / "contract.json").read_text(encoding="utf-8"))
        artifact = ROOT / contract["artifact_source"]
        model = adapter.load_model(artifact, contract)
        optimizer = adapter.build_single_row_preprocessor(model, contract)
        rows = benchmark.expanded_rows(contract)
        result = adapter.verify_single_row_preprocessor(model, optimizer, rows, contract)
        self.assertTrue(result["passed"], result)
        self.assertEqual(result["rows"], len(rows))
        self.assertEqual(result["max_abs_matrix_difference"], 0.0)
        self.assertTrue(result["prediction_parity"], result)
        self.assertEqual(len(optimizer.audit()["transformed_feature_order"]), optimizer.output_width)

    def test_categorical_missing_and_unknown_semantics_match_fitted_transform(self):
        import numpy as np
        import benchmark
        contract = json.loads((BUNDLE / "contract.json").read_text(encoding="utf-8"))
        artifact = ROOT / contract["artifact_source"]
        model = adapter.load_model(artifact, contract)
        optimizer = adapter.build_single_row_preprocessor(model, contract)
        base = benchmark.representative_rows(contract)[0]
        endpoint, method = "endpoint_id", "http_method"
        numeric = [name for name in contract["feature_names"]
                   if name not in contract["categorical_features"]]
        cases = [("known_categories", dict(base), True)]
        for name, value in ((endpoint, None), (method, None)):
            row = dict(base); row[name] = value; cases.append((f"none_{name}", row, True))
        row = dict(base); row[endpoint] = None; row[method] = None
        cases.append(("none_both", row, True))
        for name, value in ((endpoint, np.nan), (method, np.nan)):
            row = dict(base); row[name] = value; cases.append((f"nan_{name}", row, False))
        row = dict(base); row[endpoint] = np.nan; row[method] = np.nan
        cases.append(("nan_both", row, False))
        for name in (endpoint, method):
            row = dict(base); row[name] = "__unknown_category__"
            cases.append((f"unknown_{name}", row, True))
        row = dict(base); row[numeric[0]] = None
        cases.append(("numeric_none", row, True))
        row = dict(base); row[numeric[0]] = np.nan
        cases.append(("numeric_nan", row, False))
        row = dict(base)
        for name in numeric[:4]:
            row[name] = None
        cases.append(("multiple_numeric_none", row, True))
        row = dict(base); row[numeric[0]] = None; row[endpoint] = None
        cases.append(("mixed_numeric_and_categorical_none", row, True))
        row = dict(base); row[numeric[0]] = np.nan; row[endpoint] = np.nan
        cases.append(("mixed_numeric_and_categorical_nan", row, False))

        for fixture_id, row, validation_allowed in cases:
            frame = adapter._dataframe(row, contract)
            expected_matrix = model.named_steps["preprocessor"].transform(frame)
            actual_matrix = optimizer.transform(row)
            equal, difference, details = adapter._matrix_equal(expected_matrix, actual_matrix)
            self.assertTrue(equal, f"{fixture_id}: {difference=}, {details=}")
            expected_prediction = adapter._single_finite_nonnegative(model.predict(frame))
            actual_prediction = adapter._single_finite_nonnegative(
                model.named_steps["model"].predict(actual_matrix))
            self.assertAlmostEqual(actual_prediction, expected_prediction,
                                   delta=max(1e-9, abs(expected_prediction)*1e-7),
                                   msg=fixture_id)
            if validation_allowed:
                adapter.validate_ordered_features(row, contract)
            else:
                with self.assertRaises(ValueError, msg=fixture_id):
                    adapter.validate_ordered_features(row, contract)

        missing_key = dict(base); missing_key.pop(endpoint)
        with self.assertRaises(ValueError):
            adapter.validate_ordered_features(missing_key, contract)

    @staticmethod
    def edge_inputs():
        base = {"cpu_utilization_pct": 35, "memory_usage_mb": 256,
                "active_connections": 2, "event_loop_lag_ms": .5,
                "rolling_avg_cpu_5s": 34, "req_per_sec": 3,
                "rolling_avg_latency_5s": 12, "p95_latency_5s": 18,
                "p99_latency_5s": 22}
        zeros = {name: 0 for name in base}
        boundary = dict(base, cpu_utilization_pct=100, rolling_avg_cpu_5s=100,
                        memory_usage_mb=0, active_connections=0, req_per_sec=0,
                        event_loop_lag_ms=0, rolling_avg_latency_5s=0,
                        p95_latency_5s=0, p99_latency_5s=0)
        return ((None, zeros), (0, base), (1, boundary), (32768, base))

    @staticmethod
    def context_for_endpoint(endpoint, method, content_length, telemetry):
        now = 10000
        instance_count = 2
        serving = dict(telemetry, observed_at_ms=now)
        peers = [{"id": f"instance{i}", "telemetry": {
            "healthy": True, "observed_at_ms": now,
            "serving_features": serving if i == 1 else dict(serving)}}
            for i in range(1, instance_count+1)]
        complexity, queries = {
            "light": (1, 1), "moderate": (2, 2), "heavy": (3, 1),
        }["light" if "users" in endpoint or "orders/:id" in endpoint
          else "moderate" if endpoint.startswith(("POST", "PATCH")) else "heavy"]
        return {"schema_version": 1, "observed_at_ms": now,
                "request": {"endpoint_id": endpoint, "http_method": method,
                            "complexity_score": complexity, "db_query_count": queries,
                            "content_length_bytes": content_length},
                "pool": {"instance_count": instance_count, "peers": peers}}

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
    def test_audit_encodes_nan_missing_sentinel_as_json_text(self):
        self.assertEqual(adapter._audit_missing_sentinel(float("nan")), "NaN")
        self.assertEqual(adapter._audit_missing_sentinel(-1), -1)

    def test_nan_sentinel_does_not_treat_none_as_missing(self):
        self.assertFalse(adapter._is_missing(None, float("nan")))
        self.assertTrue(adapter._is_missing(float("nan"), float("nan")))
        self.assertFalse(adapter._is_missing("__unknown__", float("nan")))

    def test_numeric_nan_sentinel_matches_dataframe_none_coercion(self):
        sentinel = float("nan")
        self.assertTrue(adapter._is_numeric_missing(None, sentinel))
        self.assertTrue(adapter._is_numeric_missing(float("nan"), sentinel))
        self.assertFalse(adapter._is_numeric_missing(0.0, sentinel))
        self.assertEqual(adapter._numeric_input_value("complexity_score", None, 2.5, sentinel), 2.5)
        with self.assertRaisesRegex(ValueError,
                                    r"feature='complexity_score'.*value_type=str.*float\(value\)"):
            adapter._numeric_input_value("complexity_score", "not-numeric", 2.5, sentinel)

    def test_single_prediction_finite_and_nonnegative(self):
        self.assertEqual(adapter._single_finite_nonnegative([12.5]), 12.5)
        self.assertEqual(adapter._single_finite_nonnegative([-1.0]), 0.0)
        for invalid in ([], [1, 2], [float("nan")], [float("inf")]):
            with self.assertRaises(ValueError):
                adapter._single_finite_nonnegative(invalid)

    def test_pipeline_component_timers_restore_original_methods(self):
        class Preprocessor:
            def transform(self, frame):
                return frame

        class Estimator:
            def predict(self, frame):
                return [5.0]

        class Pipeline:
            def __init__(self):
                self.named_steps = {"preprocessor":Preprocessor(), "model":Estimator()}

            def predict(self, frame):
                transformed = self.named_steps["preprocessor"].transform(frame)
                return self.named_steps["model"].predict(transformed)

        fake_pandas = SimpleNamespace(DataFrame=lambda data, columns: (data, columns))
        contract = {"feature_names":["x"], "categorical_features":[]}
        row = {"x":1.0}
        model = Pipeline()
        with patch.dict(sys.modules, {"pandas":fake_pandas}):
            value, timings = adapter.predict_pipeline_profiled(model, row, contract)
            self.assertEqual(value, 5.0)
            self.assertIn("preprocessing_ms", timings)
            self.assertIn("estimator_prediction_ms", timings)
            self.assertNotIn("transform", model.named_steps["preprocessor"].__dict__)
            self.assertNotIn("predict", model.named_steps["model"].__dict__)
            self.assertEqual(adapter.predict_ms(model, row, contract), value)


if __name__ == "__main__":
    unittest.main()

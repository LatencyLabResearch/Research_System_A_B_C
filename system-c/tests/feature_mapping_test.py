import copy
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "bundle"))
from feature_mapping import EXPERIMENTAL_MODE, FeatureMappingError, build_features  # noqa: E402
from feature_mapping import CW_FEATURES  # noqa: E402


FEATURE_NAMES = [
    "endpoint_id", "http_method", "complexity_score", "db_query_count", "payload_size_kb",
    "cpu_utilization_pct", "memory_usage_mb", "active_connections", "event_loop_lag_ms",
    "rolling_avg_cpu_5s", "req_per_sec", "instance_count", "rolling_avg_latency_5s",
    "p95_latency_5s", "p99_latency_5s",
]
TELEMETRY = {
    "observed_at_ms": 10000,
    "cpu_utilization_pct": 11,
    "memory_usage_mb": 41,
    "active_connections": 3,
    "event_loop_lag_ms": 1.2,
    "rolling_avg_cpu_5s": 10,
    "req_per_sec": 2,
    "rolling_avg_latency_5s": 21,
    "p95_latency_5s": 31,
    "p99_latency_5s": 41,
}


class FeatureMappingTests(unittest.TestCase):
    def setUp(self):
        self.context = {
            "schema_version": 1,
            "observed_at_ms": 10000,
            "request": {
                "endpoint_id": "GET /api/users/:id", "http_method": "GET",
                "complexity_score": 1, "db_query_count": 1, "content_length_bytes": 64,
            },
            "pool": {"instance_count": 2, "peers": [
                {"id": "instance1", "telemetry": {
                    "healthy": True, "observed_at_ms": 10000,
                    "serving_features": copy.deepcopy(TELEMETRY),
                }},
                {"id": "instance2", "telemetry": {
                    "healthy": True, "observed_at_ms": 10000,
                    "serving_features": {**TELEMETRY, "cpu_utilization_pct": 99},
                }},
            ]},
        }
        self.contract = {
            "feature_mapping_mode": EXPERIMENTAL_MODE,
            "configuration": "CU",
            "feature_names": FEATURE_NAMES,
            "_categorical_vocabulary": {
                "endpoint_id": ["GET /api/users/:id"],
                "http_method": ["GET"],
            },
        }

    def test_mapping_is_disabled_by_default(self):
        with patch.dict(os.environ, {"C_FEATURE_MAPPING_MODE": "disabled"}):
            with self.assertRaisesRegex(FeatureMappingError, "disabled"):
                build_features(self.context, self.contract)

    def test_one_reference_snapshot_and_exact_feature_order(self):
        env = {"C_FEATURE_MAPPING_MODE": EXPERIMENTAL_MODE,
               "C_REFERENCE_BACKEND_ID": "instance1", "C_HEALTH_TTL_MS": "5000"}
        with patch.dict(os.environ, env):
            result = build_features(self.context, self.contract)
        self.assertEqual(list(result), FEATURE_NAMES)
        self.assertEqual(result["payload_size_kb"], 0.063)
        self.assertEqual(result["cpu_utilization_pct"], 11)
        self.assertNotEqual(result["cpu_utilization_pct"], 99)
        self.assertEqual(result["memory_usage_mb"], 41)
        self.assertEqual(result["instance_count"], 2)

    def test_missing_or_unhealthy_reference_fails_closed(self):
        env = {"C_FEATURE_MAPPING_MODE": EXPERIMENTAL_MODE,
               "C_REFERENCE_BACKEND_ID": "instance3"}
        with patch.dict(os.environ, env):
            with self.assertRaisesRegex(FeatureMappingError, "not in the active pool"):
                build_features(self.context, self.contract)
        context = copy.deepcopy(self.context)
        context["pool"]["peers"][0]["telemetry"]["healthy"] = False
        with patch.dict(os.environ, {**env, "C_REFERENCE_BACKEND_ID": "instance1"}):
            with self.assertRaisesRegex(FeatureMappingError, "unhealthy"):
                build_features(context, self.contract)

    def test_cw_maps_only_its_exact_ordered_features(self):
        context = copy.deepcopy(self.context)
        for name in ("http_method", "complexity_score", "db_query_count"):
            context["request"].pop(name)
        context["request"]["http_method"] = "GET"
        contract = {"feature_mapping_mode":EXPERIMENTAL_MODE, "configuration":"CW",
                    "feature_names":CW_FEATURES,
                    "categorical_features":["endpoint_id"],
                    "_categorical_vocabulary":{"endpoint_id":["GET /api/users/:id"]}}
        with patch.dict(os.environ, {"C_FEATURE_MAPPING_MODE":EXPERIMENTAL_MODE,
                                     "C_REFERENCE_BACKEND_ID":"instance1"}):
            result = build_features(context, contract)
        self.assertEqual(list(result), CW_FEATURES)
        self.assertEqual(result["payload_size_kb"], 0.063)
        self.assertNotIn("http_method", result)
        self.assertNotIn("complexity_score", result)
        self.assertNotIn("db_query_count", result)

    def test_cw_does_not_require_cu_only_fields_but_cu_still_does(self):
        context = copy.deepcopy(self.context)
        for name in ("http_method", "complexity_score", "db_query_count"):
            context["request"].pop(name)
        context["request"]["http_method"] = "GET"
        cw = {"feature_mapping_mode":EXPERIMENTAL_MODE, "configuration":"CW",
              "feature_names":CW_FEATURES, "categorical_features":["endpoint_id"],
              "_categorical_vocabulary":{"endpoint_id":["GET /api/users/:id"]}}
        with patch.dict(os.environ, {"C_FEATURE_MAPPING_MODE":EXPERIMENTAL_MODE,
                                     "C_REFERENCE_BACKEND_ID":"instance1"}):
            build_features(context, cw)
            with self.assertRaisesRegex(FeatureMappingError, "complexity_score"):
                build_features(context, self.contract)

    def test_cw_still_rejects_unavailable_required_telemetry(self):
        context = copy.deepcopy(self.context)
        context["pool"]["peers"][0]["telemetry"]["serving_features"].pop("p99_latency_5s")
        contract = {"feature_mapping_mode":EXPERIMENTAL_MODE, "configuration":"CW",
                    "feature_names":CW_FEATURES, "categorical_features":["endpoint_id"],
                    "_categorical_vocabulary":{"endpoint_id":["GET /api/users/:id"]}}
        with patch.dict(os.environ, {"C_FEATURE_MAPPING_MODE":EXPERIMENTAL_MODE,
                                     "C_REFERENCE_BACKEND_ID":"instance1"}):
            with self.assertRaisesRegex(FeatureMappingError, "p99_latency_5s"):
                build_features(context, contract)

    def test_stale_invalid_or_unknown_inputs_fail_closed(self):
        env = {"C_FEATURE_MAPPING_MODE": EXPERIMENTAL_MODE,
               "C_REFERENCE_BACKEND_ID": "instance1"}
        context = copy.deepcopy(self.context)
        context["pool"]["peers"][0]["telemetry"]["serving_features"]["observed_at_ms"] = 1
        with patch.dict(os.environ, env):
            with self.assertRaisesRegex(FeatureMappingError, "stale"):
                build_features(context, self.contract)
        context = copy.deepcopy(self.context)
        context["pool"]["peers"][0]["telemetry"]["serving_features"]["cpu_utilization_pct"] = float("nan")
        with patch.dict(os.environ, env):
            with self.assertRaisesRegex(FeatureMappingError, "valid range"):
                build_features(context, self.contract)
        context = copy.deepcopy(self.context)
        context["request"]["endpoint_id"] = "GET /api/unseen/:id"
        with patch.dict(os.environ, env):
            with self.assertRaisesRegex(FeatureMappingError, "fitted model vocabulary"):
                build_features(context, self.contract)


if __name__ == "__main__":
    unittest.main()

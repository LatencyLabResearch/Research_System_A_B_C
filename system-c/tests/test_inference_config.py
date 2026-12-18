import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
import app


class RuntimeConfigTests(unittest.TestCase):
    def test_safe_off_defaults(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(app.runtime_config(), ("off", "disabled", 1, 1, 0, "pipeline"))

    def test_experimental_model_mode(self):
        with patch.dict(os.environ, {
            "C_INFERENCE_MODE": "model",
            "C_FEATURE_MAPPING_MODE": "reference_backend_experimental",
        }, clear=True):
            self.assertEqual(app.runtime_config(), ("model", "reference_backend_experimental", 1, 1, 0, "pipeline"))

    def test_bounded_queue_accepts_only_zero_or_two(self):
        for capacity in ("0", "2"):
            with patch.dict(os.environ, {"C_INFERENCE_QUEUE_CAPACITY": capacity}, clear=True):
                self.assertEqual(app.runtime_config()[-2], int(capacity))
        with patch.dict(os.environ, {"C_INFERENCE_QUEUE_CAPACITY": "3"}, clear=True):
            with self.assertRaises(ValueError):
                app.runtime_config()

    def test_rejects_unknown_mode_and_unsupported_mapping(self):
        for env in ({"C_INFERENCE_MODE": "automatic"},
                    {"C_INFERENCE_MODE": "model", "C_FEATURE_MAPPING_MODE": "disabled"}):
            with patch.dict(os.environ, env, clear=True):
                with self.assertRaises(ValueError):
                    app.runtime_config()

    def test_single_row_is_opt_in_and_model_only(self):
        with patch.dict(os.environ, {"C_INFERENCE_IMPLEMENTATION":"single_row",
                                     "C_INFERENCE_MODE":"model",
                                     "C_FEATURE_MAPPING_MODE":"reference_backend_experimental"}, clear=True):
            self.assertEqual(app.runtime_config()[-1], "single_row")
        with patch.dict(os.environ, {"C_INFERENCE_IMPLEMENTATION":"single_row"}, clear=True):
            with self.assertRaises(ValueError):
                app.runtime_config()
        with patch.dict(os.environ, {"C_INFERENCE_IMPLEMENTATION":"unknown"}, clear=True):
            with self.assertRaises(ValueError):
                app.runtime_config()

    def test_rejects_invalid_worker_and_unverified_concurrency(self):
        for env in ({"C_INFERENCE_WORKERS": "3"},
                    {"C_INFERENCE_MAX_CONCURRENCY": "0"},
                    {"C_INFERENCE_MAX_CONCURRENCY": "2"},
                    {"C_INFERENCE_CPUS": "3"}):
            with patch.dict(os.environ, env, clear=True):
                with self.assertRaises(ValueError):
                    app.runtime_config()

    def test_rejects_timeout_range_and_intervention_without_inference(self):
        for env in ({"C_RPC_TIMEOUT_MS": "0"},
                    {"C_RPC_TIMEOUT_MS": "not-a-number"},
                    {"C_INFERENCE_MODE": "off", "C_ROUTING_ENABLED": "1"}):
            with patch.dict(os.environ, env, clear=True):
                with self.assertRaises(ValueError):
                    app.runtime_config()


if __name__ == "__main__":
    unittest.main()

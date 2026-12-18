import os
import json
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
import app
import benchmark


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

    def test_variant_selection_defaults_to_cu_and_maps_fixed_artifacts(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(app.bundle_selection("CU"), (
                "contract.json", "model.joblib", "CU__xgboost__T00__100000",
                "d15a490add0d39d3489a9f61861e8adec9c8812e12e8597636314b06d5b250b8"))
            self.assertEqual(app.runtime_config()[0], "off")
        self.assertEqual(app.bundle_selection("CW"), (
            "contract.cw.json", "model-cw.joblib", "CW__xgboost__T00__400000",
            "99531b48308e63bf0082771235365cb740696bec4c8ee00c97ba2c308719b89d"))
        with self.assertRaisesRegex(ValueError, "C_MODEL_VARIANT"):
            app.bundle_selection("other")

    def test_runtime_rejects_invalid_variant(self):
        with patch.dict(os.environ, {"C_MODEL_VARIANT":"CU-or-CW"}, clear=True):
            with self.assertRaisesRegex(ValueError, "C_MODEL_VARIANT"):
                app.runtime_config()

    def test_variant_contract_mismatch_is_rejected_before_artifact_loading(self):
        cw_path = (Path(__file__).resolve().parents[1] / "inference" / "bundle" /
                   "contract.cw.json")
        cw_contract = json.loads(cw_path.read_text(encoding="utf-8"))
        self.assertEqual(app.validate_contract_identity(cw_contract, "CW"),
                         ("contract.cw.json", "model-cw.joblib"))
        for variant, altered in (("CU", cw_contract),
                                 ("CW", {**cw_contract, "artifact_sha256":"0" * 64}),
                                 ("CW", {**cw_contract, "feature_names":cw_contract["feature_names"][:-1]})):
            with self.subTest(variant=variant):
                with self.assertRaisesRegex(ValueError, "identity|feature count"):
                    app.validate_contract_identity(altered, variant)

    def test_startup_parity_failure_keeps_pipeline_fallback(self):
        old = {name:getattr(app, name) for name in (
            "MODE", "FEATURE_MAPPING_MODE", "REQUESTED_IMPLEMENTATION", "ADAPTER", "MODEL",
            "CONTRACT", "LOAD_ERROR", "EFFECTIVE_IMPLEMENTATION", "SINGLE_ROW_PREPROCESSOR",
            "IMPLEMENTATION_FALLBACK_REASON")}
        contract = json.loads((Path(__file__).resolve().parents[1] / "inference" / "bundle" /
                               "contract.cw.json").read_text(encoding="utf-8"))
        contract["_categorical_vocabulary"] = {
            "endpoint_id":[endpoint for endpoint, _ in benchmark.SUPPORTED]}
        fake_adapter = Mock()
        fake_adapter.build_single_row_preprocessor.return_value = object()
        fake_adapter.verify_single_row_preprocessor.return_value = {"passed":False}
        model = Mock()
        model.named_steps = {"model":Mock()}
        model.named_steps["model"].get_params.return_value = {"n_jobs":2}
        try:
            app.MODE = "model"
            app.FEATURE_MAPPING_MODE = "reference_backend_experimental"
            app.REQUESTED_IMPLEMENTATION = "single_row"
            app.ADAPTER = app.MODEL = app.CONTRACT = None
            app.LOAD_ERROR = None
            app.EFFECTIVE_IMPLEMENTATION = "pipeline"
            app.SINGLE_ROW_PREPROCESSOR = None
            app.IMPLEMENTATION_FALLBACK_REASON = None
            with patch("app.load_bundle", return_value=(fake_adapter, model, contract)), \
                    contextlib.redirect_stdout(io.StringIO()):
                app.initialize()
            self.assertEqual(app.EFFECTIVE_IMPLEMENTATION, "pipeline")
            self.assertIsNone(app.SINGLE_ROW_PREPROCESSOR)
            self.assertEqual(app.IMPLEMENTATION_FALLBACK_REASON, "startup_parity_failed")
        finally:
            for name, value in old.items():
                setattr(app, name, value)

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

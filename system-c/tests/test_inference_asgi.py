import asyncio
from concurrent.futures import ThreadPoolExecutor
import contextlib
import io
import json
import os
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference" / "bundle"))
import app as inference_app  # noqa: E402
import adapter as model_adapter  # noqa: E402
import benchmark  # noqa: E402


class FakeModelAdapter:
    execution_threads = []

    @classmethod
    def build_features(cls, context, contract):
        from feature_mapping import build_features
        return build_features(context, contract)

    @staticmethod
    def validate_ordered_features(features, contract):
        return model_adapter.validate_ordered_features(features, contract)

    @classmethod
    def predict_pipeline_profiled(cls, model, features, contract, *, validate=False):
        cls.execution_threads.append(threading.current_thread().name)
        return 12.5, {"dataframe_build_ms":0.1, "pipeline_predict_ms":0.4,
                       "output_validation_ms":0.01, "inference_ms":0.51}

    @classmethod
    def predict_single_row_profiled(cls, model, optimizer, features, contract, *, validate=False):
        cls.execution_threads.append(threading.current_thread().name)
        return 12.5, {"preprocessing_ms":0.2, "estimator_prediction_ms":0.2,
                       "output_validation_ms":0.01, "inference_ms":0.41,
                       "dataframe_construction_avoided":True}


class InferenceAsgiIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.originals = {name:getattr(inference_app, name) for name in (
            "MODE", "ADAPTER", "MODEL", "CONTRACT", "EXECUTOR", "COORDINATOR",
            "QUEUE_CAPACITY", "EFFECTIVE_IMPLEMENTATION", "SINGLE_ROW_PREPROCESSOR",
            "REFERENCE_BACKEND_ID")}
        self.original_single_predict = FakeModelAdapter.__dict__["predict_single_row_profiled"]
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-inference-test")
        inference_app.MODE = "model"
        inference_app.ADAPTER = FakeModelAdapter
        inference_app.MODEL = object()
        contract_path = (Path(__file__).resolve().parents[1] / "inference" / "bundle" / "contract.json")
        inference_app.CONTRACT = json.loads(contract_path.read_text(encoding="utf-8"))
        inference_app.CONTRACT["_categorical_vocabulary"] = {
            "endpoint_id":[endpoint for endpoint, _ in benchmark.SUPPORTED],
            "http_method":["GET", "POST", "PATCH"]}
        inference_app.EXECUTOR = self.executor
        inference_app.QUEUE_CAPACITY = 2
        inference_app.COORDINATOR = inference_app.InferenceQueue(self.executor, 2)
        inference_app.SINGLE_ROW_PREPROCESSOR = object()
        inference_app.REFERENCE_BACKEND_ID = "instance1"
        FakeModelAdapter.execution_threads = []
        self.rpc_env = patch.dict("os.environ", {"C_RPC_TIMEOUT_MS":"500"})
        self.rpc_env.start()
        self.mapping_env = patch.dict("os.environ", {
            "C_FEATURE_MAPPING_MODE":"reference_backend_experimental",
            "C_REFERENCE_BACKEND_ID":"instance1", "C_HEALTH_TTL_MS":"5000"})
        self.mapping_env.start()

    async def asyncTearDown(self):
        self.executor.shutdown(wait=True, cancel_futures=True)
        self.rpc_env.stop()
        self.mapping_env.stop()
        for name, value in self.originals.items():
            setattr(inference_app, name, value)
        FakeModelAdapter.predict_single_row_profiled = self.original_single_predict

    async def request(self, implementation, request_id="req-asgi", context=None):
        inference_app.EFFECTIVE_IMPLEMENTATION = implementation
        context = context or benchmark.make_context(request_id)
        body = json.dumps(context).encode()
        incoming = iter(({"type":"http.request", "body":body, "more_body":False},
                         {"type":"http.request", "body":b"", "more_body":False}))
        sent = []

        async def receive():
            try:
                return next(incoming)
            except StopIteration:
                await asyncio.Future()

        async def send(message):
            sent.append(message)

        await inference_app.app({"type":"http", "path":"/predict", "method":"POST",
                                 "headers":[(b"x-inference-budget-ms", b"100")]}, receive, send)
        status = sent[0]["status"]
        result = json.loads(sent[1]["body"])
        return status, result

    async def test_pipeline_and_single_row_run_through_bounded_executor(self):
        pipeline_status, pipeline = await self.request("pipeline", "req-pipeline")
        single_status, single = await self.request("single_row", "req-single")
        self.assertEqual((pipeline_status, single_status), (200, 200))
        self.assertEqual(pipeline["predicted_latency_ms"], single["predicted_latency_ms"])
        self.assertEqual(pipeline["model_id"], "CU__xgboost__T00__100000")
        self.assertEqual(pipeline["model_variant"], "CU")
        self.assertEqual(pipeline["artifact_sha256"],
                         "d15a490add0d39d3489a9f61861e8adec9c8812e12e8597636314b06d5b250b8")
        self.assertEqual(pipeline["feature_count"], 15)
        self.assertEqual(pipeline["inference_implementation"], "pipeline")
        self.assertEqual(single["inference_implementation"], "single_row")
        self.assertIn("dataframe_build_ms", pipeline)
        self.assertNotIn("dataframe_build_ms", single)
        self.assertTrue(single["dataframe_construction_avoided"])
        self.assertEqual(len(FakeModelAdapter.execution_threads), 2)
        self.assertTrue(all(name.startswith("model-inference-test_")
                            for name in FakeModelAdapter.execution_threads))
        self.assertEqual(inference_app.COORDINATOR.stats["completed"], 2)
        for _ in range(50):
            if inference_app.COORDINATOR.snapshot()["active_inference_count"] == 0:
                break
            await asyncio.sleep(0.001)
        self.assertEqual(inference_app.COORDINATOR.snapshot()["active_inference_count"], 0)

    async def test_cw_model_identity_survives_pipeline_and_single_row_asgi_paths(self):
        path = Path(__file__).resolve().parents[1] / "inference" / "bundle" / "contract.cw.json"
        inference_app.CONTRACT = json.loads(path.read_text(encoding="utf-8"))
        inference_app.CONTRACT["_categorical_vocabulary"] = {
            "endpoint_id":[endpoint for endpoint, _ in benchmark.SUPPORTED]}
        context = benchmark.make_context("req-cw")
        for name in ("http_method", "complexity_score", "db_query_count"):
            context["request"].pop(name)
        for implementation in ("pipeline", "single_row"):
            status, body = await self.request(implementation, "req-cw-" + implementation, context)
            self.assertEqual(status, 200)
            self.assertEqual(body["model_id"], "CW__xgboost__T00__400000")
            self.assertEqual(body["model_variant"], "CW")
            self.assertEqual(body["feature_count"], 12)
            self.assertEqual(body["inference_implementation"], implementation)

    async def test_internal_adapter_keyerror_is_500_and_logged_not_misreported_as_422(self):
        def fail(*args, **kwargs):
            raise KeyError("pipeline_predict_ms")
        FakeModelAdapter.predict_single_row_profiled = fail
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status, result = await self.request("single_row", "req-internal")
        self.assertEqual(status, 500)
        self.assertEqual(result["error"], "internal_inference_error")
        self.assertNotIn("pipeline_predict_ms", json.dumps(result))
        log_line = next(line for line in output.getvalue().splitlines()
                        if line.startswith("INFERENCE_ERROR "))
        record = json.loads(log_line.removeprefix("INFERENCE_ERROR "))
        self.assertEqual(record["request_id"], "req-internal")
        self.assertEqual(record["implementation"], "single_row")
        self.assertEqual(record["stage"], "single_row_transform_or_prediction")
        self.assertEqual(record["exception_type"], "KeyError")

    async def test_invalid_mapped_request_remains_client_422(self):
        context = benchmark.make_context("req-invalid")
        context["pool"]["instance_count"] += 1
        status, result = await self.request("pipeline", "req-invalid", context)
        self.assertEqual(status, 422)
        self.assertEqual(result["error"], "invalid_features")


if __name__ == "__main__":
    unittest.main()

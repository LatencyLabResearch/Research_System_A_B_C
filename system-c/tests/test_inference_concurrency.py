import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
import app


class InferenceAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.env = patch.dict('os.environ', {'C_RPC_TIMEOUT_MS': '5000'})
        self.env.start()
        self.old = (app.MODE, app.EXECUTOR, app.COORDINATOR,
                    app.QUEUE_CAPACITY, app.prediction, app.ADAPTER, app.MODEL, app.CONTRACT)
        self.original_prediction = app.prediction
        app.MODE = "synthetic"
        app.EXECUTOR = ThreadPoolExecutor(max_workers=1)
        app.QUEUE_CAPACITY = 0
        app.COORDINATOR = app.InferenceQueue(app.EXECUTOR, 0)
        app.ADAPTER = app.MODEL = app.CONTRACT = app.LOAD_ERROR = None
        self.started = threading.Event()
        self.finish = threading.Event()
        self.active = 0
        self.max_active = 0
        self.guard = threading.Lock()

        def slow_prediction(context):
            with self.guard:
                self.active += 1
                self.max_active = max(self.active, self.max_active)
            self.started.set()
            self.finish.wait(3)
            with self.guard:
                self.active -= 1
            return {"predicted_latency_ms": 1.0, "source": "synthetic",
                    "model_id": "SYNTHETIC_NOT_ML", "feature_build_ms": 0.0,
                    "inference_ms": 0.0, "server_ms": 0.0,
                    "mapping_mode": "synthetic", "reference_backend_id": ""}
        app.prediction = slow_prediction

    async def asyncTearDown(self):
        self.finish.set()
        app.EXECUTOR.shutdown(wait=True, cancel_futures=True)
        (app.MODE, app.EXECUTOR, app.COORDINATOR,
         app.QUEUE_CAPACITY, app.prediction, app.ADAPTER, app.MODEL, app.CONTRACT) = self.old
        self.env.stop()

    async def call(self, path="/predict", budget=1000):
        payload = b'{"schema_version":1,"request_id":"req-1"}'
        incoming = [{'type': 'http.request', 'body': payload, 'more_body': False}]
        hold = asyncio.Event()
        async def receive():
            if incoming:
                return incoming.pop(0)
            await hold.wait()
            return {'type': 'http.disconnect'}
        output = []
        async def send(message): output.append(message)
        scope = {'type':'http', 'path':path, 'method':'GET' if path=='/health' else 'POST',
                 'headers':[(b'x-inference-budget-ms', str(budget).encode())]}
        await app.app(scope, receive, send)
        status = next(m['status'] for m in output if m['type']=='http.response.start')
        body = next(m['body'] for m in output if m['type']=='http.response.body')
        result = json.loads(body)
        response_headers = dict(next(m['headers'] for m in output if m['type']=='http.response.start'))
        for header, field in ((b'x-inference-response-construction-ms', 'response_construction_ms'),
                              (b'x-inference-response-serialization-ms', 'response_serialization_ms'),
                              (b'x-inference-server-processing-ms', 'server_processing_ms')):
            result[field] = float(response_headers[header])
        return status, result

    def coordinator(self, capacity):
        app.COORDINATOR = app.InferenceQueue(app.EXECUTOR, capacity)

    async def test_zero_queue_rejects_saturation_and_health_stays_responsive(self):
        first = asyncio.create_task(self.call())
        self.assertTrue(await asyncio.to_thread(self.started.wait, 1))
        status, result = await self.call()
        self.assertEqual(status, 429)
        self.assertEqual(result['error'], 'inference_overloaded')
        self.assertTrue(result['capacity_rejection'])
        self.assertGreater(result['response_serialization_ms'], 0)
        self.assertGreater(result['server_processing_ms'], 0)
        health_status, health = await self.call('/health')
        self.assertEqual(health_status, 200)
        self.assertEqual(health['active_inference_count'], 1)
        self.finish.set()
        self.assertEqual((await first)[0], 200)

    async def test_capacity_two_queues_fifo_and_reports_real_wait(self):
        self.coordinator(2)
        first = asyncio.create_task(self.call())
        self.assertTrue(await asyncio.to_thread(self.started.wait, 1))
        queued1 = asyncio.create_task(self.call())
        queued2 = asyncio.create_task(self.call())
        await asyncio.sleep(0.03)
        self.assertEqual(app.COORDINATOR.snapshot()['queue_length'], 2)
        rejected_status, rejected = await self.call()
        self.assertEqual(rejected_status, 429)
        self.finish.set()
        results = await asyncio.gather(first, queued1, queued2)
        self.assertEqual([status for status, _ in results], [200, 200, 200])
        self.assertGreater(results[1][1]['queue_wait_ms'], 0)
        self.assertEqual(results[1][1]['queue_capacity'], 2)
        self.assertEqual(rejected['queue_capacity'], 2)
        self.assertEqual(self.max_active, 1)
        self.assertEqual(app.COORDINATOR.snapshot()['queue_length'], 0)
        self.assertEqual(app.COORDINATOR.snapshot()['active_inference_count'], 0)

    async def test_queued_deadline_expires_without_starting_work(self):
        self.coordinator(2)
        first = asyncio.create_task(self.call(budget=1000))
        self.assertTrue(await asyncio.to_thread(self.started.wait, 1))
        queued = asyncio.create_task(self.call(budget=30))
        status, result = await queued
        self.assertEqual(status, 504)
        self.assertEqual(result['error'], 'inference_queued_expired')
        self.assertTrue(result['queued_request_expiry'])
        self.assertEqual(app.COORDINATOR.snapshot()['queue_length'], 0)
        self.finish.set()
        await first
        self.assertEqual(self.max_active, 1)

    async def test_active_deadline_is_a_service_failure_and_retains_slot(self):
        request = asyncio.create_task(self.call(budget=30))
        self.assertTrue(await asyncio.to_thread(self.started.wait, 1))
        status, result = await request
        self.assertEqual(status, 504)
        self.assertEqual(result['error'], 'inference_active_deadline_exceeded')
        self.assertFalse(result['queued_request_expiry'])
        self.assertTrue(result['service_failure'])
        self.assertEqual(app.COORDINATOR.snapshot()['active_inference_count'], 1)
        self.finish.set()
        for _ in range(100):
            if not app.COORDINATOR.snapshot()['active_inference_count']:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(app.COORDINATOR.snapshot()['active_inference_count'], 0)

    async def test_cancelling_queued_request_removes_it(self):
        self.coordinator(2)
        first = asyncio.create_task(self.call())
        self.assertTrue(await asyncio.to_thread(self.started.wait, 1))
        queued = asyncio.create_task(self.call())
        await asyncio.sleep(0.02)
        self.assertEqual(app.COORDINATOR.snapshot()['queue_length'], 1)
        queued.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await queued
        self.assertEqual(app.COORDINATOR.snapshot()['queue_length'], 0)
        self.assertEqual(app.COORDINATOR.snapshot()['active_inference_count'], 1)
        self.finish.set()
        await first

    async def test_active_cancellation_retains_execution_permit(self):
        first = asyncio.create_task(self.call())
        self.assertTrue(await asyncio.to_thread(self.started.wait, 1))
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertEqual(app.COORDINATOR.snapshot()['active_inference_count'], 1)
        status, _ = await self.call()
        self.assertEqual(status, 429)
        self.finish.set()
        for _ in range(100):
            if not app.COORDINATOR.snapshot()['active_inference_count']:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(app.COORDINATOR.snapshot()['active_inference_count'], 0)
        self.assertEqual(self.max_active, 1)

    async def test_model_exception_releases_slot_for_next_request(self):
        def failing_prediction(context):
            raise RuntimeError('model execution failed')
        app.prediction = failing_prediction
        status, body = await self.call()
        self.assertEqual(status, 503)
        self.assertTrue(body['service_failure'])
        for _ in range(100):
            if app.COORDINATOR.snapshot()['active_inference_count'] == 0:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(app.COORDINATOR.snapshot()['active_inference_count'], 0)
        app.prediction = lambda context: {
            'predicted_latency_ms': 1.0, 'source': 'synthetic',
            'model_id': 'SYNTHETIC_NOT_ML', 'feature_build_ms': 0.0,
            'inference_ms': 0.0, 'server_ms': 0.0,
            'mapping_mode': 'synthetic', 'reference_backend_id': ''}
        self.assertEqual((await self.call())[0], 200)

    async def test_live_model_path_reports_timing_without_split_stage_fallbacks(self):
        app.MODE = 'model'
        app.CONTRACT = {'model_id':'CU__xgboost__T00__100000',
                        'feature_mapping_mode':'reference_backend_experimental'}
        class TimedAdapter:
            @staticmethod
            def build_features(context, contract):
                return {'endpoint_id':'GET /api/users/:id'}
            @staticmethod
            def validate_ordered_features(features, contract):
                return features
            @staticmethod
            def predict_pipeline_profiled(model, features, contract, validate=True):
                return 1.5, {'dataframe_build_ms':0.02, 'pipeline_predict_ms':0.5,
                             'output_validation_ms':0.01, 'inference_ms':0.53}
        app.ADAPTER = TimedAdapter
        app.MODEL = object()
        context = {'schema_version':1}
        result = self.original_prediction(context)
        self.assertGreaterEqual(result['feature_mapping_ms'], 0)
        self.assertGreaterEqual(result['feature_validation_ms'], 0)
        self.assertEqual(result['pipeline_predict_ms'], 0.5)
        self.assertEqual(result['inference_ms'], 0.53)
        self.assertNotIn('preprocessing_ms', result)
        self.assertNotIn('estimator_prediction_ms', result)


if __name__ == "__main__":
    unittest.main()

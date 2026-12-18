import asyncio
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inference"))
import app


class InferenceAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.old = (app.MODE, app.EXECUTOR, app.CAPACITY, app.prediction)
        app.MODE = "synthetic"
        app.EXECUTOR = ThreadPoolExecutor(max_workers=1)
        app.CAPACITY = asyncio.Semaphore(1)
        app.ADAPTER = None
        app.CONTRACT = None
        app.LOAD_ERROR = None
        self.started = threading.Event()
        self.finish = threading.Event()

        def slow_prediction(context):
            self.started.set()
            self.finish.wait(2)
            return {"predicted_latency_ms": 1.0, "source": "synthetic",
                    "model_id": "SYNTHETIC_NOT_ML", "feature_build_ms": 0.0,
                    "inference_ms": 0.0, "server_ms": 0.0,
                    "mapping_mode": "synthetic", "reference_backend_id": ""}
        app.prediction = slow_prediction

    async def asyncTearDown(self):
        self.finish.set()
        app.EXECUTOR.shutdown(wait=True, cancel_futures=True)
        app.MODE, app.EXECUTOR, app.CAPACITY, app.prediction = self.old

    async def call(self, path="/predict", payload=b'{"schema_version":1,"request_id":"req-1"}'):
        incoming = [{'type': 'http.request', 'body': payload, 'more_body': False}]
        hold = asyncio.Event()
        async def receive():
            if incoming:
                return incoming.pop(0)
            await hold.wait()
            return {'type': 'http.disconnect'}
        output = []
        async def send(message): output.append(message)
        scope = {'type':'http', 'path':path, 'method':'GET' if path=='/health' else 'POST', 'headers':[]}
        await app.app(scope, receive, send)
        status = next(m['status'] for m in output if m['type']=='http.response.start')
        body = next(m['body'] for m in output if m['type']=='http.response.body')
        return status, body

    async def test_capacity_rejects_excess_and_health_stays_responsive(self):
        first = asyncio.create_task(self.call())
        self.assertTrue(await asyncio.to_thread(self.started.wait, 1))
        status, body = await self.call()
        self.assertEqual(status, 429)
        self.assertIn(b'inference_overloaded', body)
        health_status, _ = await self.call('/health', b'')
        self.assertEqual(health_status, 200)
        self.finish.set()
        first_status, _ = await first
        self.assertEqual(first_status, 200)
        self.assertFalse(app.CAPACITY.locked())
        second_status, _ = await self.call()
        self.assertEqual(second_status, 200)

    async def test_prediction_exception_releases_capacity(self):
        def failing_prediction(context):
            raise ValueError('prediction failed')
        app.prediction = failing_prediction
        status, body = await self.call()
        self.assertEqual(status, 422)
        self.assertIn(b'invalid_or_unavailable_features', body)
        for _ in range(50):
            if not app.CAPACITY.locked(): break
            await asyncio.sleep(0.01)
        self.assertFalse(app.CAPACITY.locked())

    async def test_cancellation_holds_permit_until_thread_finishes(self):
        request = asyncio.create_task(self.call())
        self.assertTrue(await asyncio.to_thread(self.started.wait, 1))
        request.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await request
        self.assertTrue(app.CAPACITY.locked())
        self.finish.set()
        for _ in range(50):
            if not app.CAPACITY.locked(): break
            await asyncio.sleep(0.01)
        self.assertFalse(app.CAPACITY.locked())


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from analyze_decisions import analyze  # noqa: E402


class QueueWaitAnalysisTests(unittest.TestCase):
    def test_current_and_historical_queue_fields_are_all_summarized(self):
        rows = [
            {"source":"model", "clock":"monotonic_ns", "prediction_attempted":"1",
             "inference_queue_wait_ms":"1.0"},
            {"source":"model", "clock":"monotonic_ns", "prediction_attempted":"1",
             "inference_queue_wait_ms":"3.0"},
            {"source":"model", "clock":"monotonic_ns", "prediction_attempted":"1",
             "queue_wait_ms":"5.0"},
            {"source":"no_valid_prediction", "clock":"monotonic_ns", "prediction_attempted":"1",
             "inference_queue_wait_ms":"", "queue_wait_ms":"7.0"},
            {"source":"model", "clock":"monotonic_ns", "prediction_attempted":"1",
             "inference_queue_wait_ms":""},
        ]
        result = analyze(rows)
        self.assertEqual(result["queue_wait_ms"], {
            "n":3, "p50":3.0, "p95":5.0, "p99":5.0, "mean":3.0})
        self.assertEqual(result["attempt_timing_ms"]["queue_wait_ms"], {
            "n":4, "p50":3.0, "p95":7.0, "p99":7.0, "mean":4.0})

    def test_missing_queue_timings_remain_missing(self):
        result = analyze([{"source":"model", "clock":"monotonic_ns",
                          "prediction_attempted":"1", "inference_queue_wait_ms":""}])
        self.assertEqual(result["queue_wait_ms"], {"n":0})
        self.assertEqual(result["attempt_timing_ms"]["queue_wait_ms"], {"n":0})

    def test_profiled_baseline_raw_records_have_all_success_queue_samples(self):
        path = Path(__file__).resolve().parents[1] / "decision_logs" / "requests.jsonl"
        if not path.is_file():
            self.skipTest("runtime decision log is not present")
        records = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
                   if line.strip()]
        records = [row for row in records
                   if row.get("run_id") == "C-profiled-baseline-001"
                   and row.get("experiment_id") == "C-profiled-http-20261218-074016"]
        if not records:
            self.skipTest("profiled baseline experiment is not present")
        result = analyze(records)
        self.assertEqual(result["queue_wait_ms"]["n"], 38)
        self.assertAlmostEqual(result["queue_wait_ms"]["mean"], 3.1994694737046814, places=9)
        self.assertAlmostEqual(result["queue_wait_ms"]["p50"], 0.24409599973296, places=9)


if __name__ == "__main__":
    unittest.main()

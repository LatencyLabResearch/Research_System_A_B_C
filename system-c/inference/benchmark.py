"""Reproducible model-only, UDS, and gateway HTTP diagnostic benchmarks.

Model mode compares the frozen Pipeline.predict route with an experimental
split-stage call over identical mapped rows. It never writes the model artifact.
UDS and HTTP modes use only Python's standard library.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import socket
import statistics
import sys
import time
import urllib.error
import urllib.request


SUPPORTED = (
    ("GET /api/users/:id", "GET"),
    ("GET /api/orders/:id", "GET"),
    ("POST /api/orders", "POST"),
    ("PATCH /api/orders/:id/status", "PATCH"),
    ("GET /api/reports/user-orders", "GET"),
    ("GET /api/analytics/order-summary", "GET"),
)
TOLERANCE_ABS = 1e-9
TOLERANCE_REL = 1e-7


def percentile(values, p):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)] if ordered else None


def distribution(values, elapsed_s=None):
    if not values:
        return {"count": 0}
    result = {
        "count": len(values),
        "mean_ms": statistics.fmean(values),
        "median_ms": statistics.median(values),
        "p95_ms": percentile(values, .95),
        "p99_ms": percentile(values, .99),
        "max_ms": max(values),
    }
    if elapsed_s is not None:
        result["throughput_per_s"] = len(values) / elapsed_s if elapsed_s > 0 else None
        result["elapsed_s"] = elapsed_s
    return result


def stage_distributions(samples):
    names = sorted({key for sample in samples for key, value in sample.items()
                    if key.endswith("_ms") and isinstance(value, (int, float))
                    and math.isfinite(value)})
    return {name: distribution([sample[name] for sample in samples
                                if isinstance(sample.get(name), (int, float))
                                and math.isfinite(sample[name])]) for name in names}


def representative_rows(contract):
    """Mapped valid rows across all endpoints and mapper boundary cases."""
    vocab = contract.get("_categorical_vocabulary", {})
    for endpoint, method in SUPPORTED:
        if endpoint not in vocab.get("endpoint_id", []) or method not in vocab.get("http_method", []):
            raise ValueError(f"required endpoint/method is absent from fitted vocabulary: {endpoint}")
    numeric_cases = (
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1),
        (0.001, 100.0, 0.0, 0.0, 0.0, 0.0, 2),
        (32.0, 75.0, 16384.0, 1000.0, 100.0, 10000.0, 5),
    )
    rows = []
    for pair_index, (endpoint, method) in enumerate(SUPPORTED):
        for payload, cpu, memory, active, lag, rate, instances in numeric_cases:
            values = {
                "endpoint_id": endpoint,
                "http_method": method,
                "complexity_score": (1, 2, 3)[pair_index % 3],
                "db_query_count": (1, 2, 3)[pair_index % 3],
                "payload_size_kb": payload,
                "cpu_utilization_pct": cpu,
                "memory_usage_mb": memory,
                "active_connections": active,
                "event_loop_lag_ms": lag,
                "rolling_avg_cpu_5s": cpu,
                "req_per_sec": rate,
                "instance_count": instances,
                "rolling_avg_latency_5s": lag,
                "p95_latency_5s": lag,
                "p99_latency_5s": lag,
            }
            rows.append({name: values[name] for name in contract["feature_names"]})
    return rows


def model_benchmark(args):
    bundle = Path(args.bundle).resolve()
    contract = json.loads((bundle / "contract.json").read_text(encoding="utf-8"))
    artifact = Path(args.artifact).resolve() if args.artifact else (bundle / contract["artifact"]).resolve()
    if not artifact.is_file():
        raise FileNotFoundError(f"model artifact is missing: {artifact}")
    with artifact.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != contract["artifact_sha256"]:
        raise ValueError("model artifact checksum does not match the frozen contract")
    sys.path.insert(0, str(bundle))
    spec = importlib.util.spec_from_file_location("diagnostic_adapter", bundle / "adapter.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    model = adapter.load_model(artifact, contract)
    estimator = model.named_steps["model"]
    recorded_threads = estimator.get_params().get("n_jobs")
    rows = representative_rows(contract)
    reference_predictions = [adapter.predict_ms(model, row, contract) for row in rows]

    estimator.set_params(n_jobs=args.threads)
    try:
        from threadpoolctl import threadpool_info, threadpool_limits
    except ImportError as exc:
        raise RuntimeError("threadpoolctl from requirements-model.txt is required") from exc
    thread_info_before = threadpool_info()
    native_context = threadpool_limits(limits=args.native_threads)
    native_context.__enter__()
    try:
        thread_info_active = threadpool_info()
        thread_error = None
        try:
            changed_pipeline = [adapter.predict_ms(model, row, contract) for row in rows]
            thread_differences = [abs(a-b) for a, b in zip(reference_predictions, changed_pipeline)]
            thread_tolerance = [max(TOLERANCE_ABS, abs(a)*TOLERANCE_REL)
                                for a in reference_predictions]
            thread_parity = all(diff <= tol for diff, tol in zip(thread_differences, thread_tolerance))
        except Exception as exc:
            changed_pipeline, thread_differences, thread_parity = None, [], False
            thread_error = repr(exc)
        candidate_error = None
        if thread_parity:
            try:
                candidate_predictions = [adapter.predict_profiled(model, row, contract)[0] for row in rows]
                candidate_differences = [abs(a-b) for a, b in zip(changed_pipeline, candidate_predictions)]
                parity_tolerance = [max(TOLERANCE_ABS, abs(a)*TOLERANCE_REL) for a in changed_pipeline]
                parity = all(diff <= tol for diff, tol in zip(candidate_differences, parity_tolerance))
            except Exception as exc:
                candidate_differences, parity = [], False
                candidate_error = repr(exc)
        else:
            candidate_differences, parity = [], False

        output = {"mode": "model_only", "model_id": contract["model_id"],
                  "selection_status": contract["selection_status"],
                  "artifact_sha256": digest, "feature_count": len(contract["feature_names"]),
                  "input_rows": len(rows), "warmup_per_path": args.warmup,
                  "repetitions_per_path": args.repetitions,
                  "thread_settings": {
                      "saved_estimator_n_jobs": recorded_threads,
                      "benchmark_estimator_n_jobs": estimator.get_params().get("n_jobs"),
                      "native_thread_limit": args.native_threads,
                      "native_threadpools_before": thread_info_before,
                      "native_threadpools_active": thread_info_active,
                      "environment": {name: os.getenv(name) for name in (
                          "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
                  "thread_override_parity": {
                      "passed": thread_parity,
                      "max_abs_difference": max(thread_differences) if thread_differences else None,
                      "error": thread_error,
                      "tolerance": f"max({TOLERANCE_ABS}, abs(reference) * {TOLERANCE_REL})"},
                  "split_stage_parity": {
                      "passed": parity,
                      "max_abs_difference": max(candidate_differences) if candidate_differences else None,
                      "error": candidate_error,
                      "tolerance": f"max({TOLERANCE_ABS}, abs(reference) * {TOLERANCE_REL})"}}

        def benchmark_path(path):
            fn = (lambda row: adapter.predict_pipeline_profiled(model, row, contract)) if path == "pipeline" \
                else (lambda row: adapter.predict_profiled(model, row, contract))
            for index in range(args.warmup):
                fn(rows[index % len(rows)])
            durations, stages = [], []
            run_start = time.perf_counter_ns()
            for index in range(args.repetitions):
                start = time.perf_counter_ns()
                value, timing = fn(rows[index % len(rows)])
                durations.append((time.perf_counter_ns()-start)/1e6)
                timing = dict(timing)
                timing["total_call_ms"] = durations[-1]
                stages.append(timing)
                if not math.isfinite(value):
                    raise ValueError("non-finite model prediction")
            elapsed = (time.perf_counter_ns()-run_start)/1e9
            return {"latency": distribution(durations, elapsed),
                    "stages": stage_distributions(stages)}

        output["benchmarks"] = {}
        if thread_parity:
            output["benchmarks"]["pipeline_predict"] = benchmark_path("pipeline")
            if parity:
                output["benchmarks"]["split_stage_candidate"] = benchmark_path("split")
        output["candidate_status"] = "benchmarked" if parity else "skipped_parity_gate"
        return output
    finally:
        native_context.__exit__(None, None, None)


def make_context(request_id):
    now_ms = time.time() * 1000
    telemetry_features = {
        "observed_at_ms": now_ms, "cpu_utilization_pct": 35.0,
        "memory_usage_mb": 256.0, "active_connections": 2,
        "event_loop_lag_ms": 0.5, "rolling_avg_cpu_5s": 34.0,
        "req_per_sec": 3.0, "rolling_avg_latency_5s": 12.0,
        "p95_latency_5s": 18.0, "p99_latency_5s": 22.0,
    }
    peers = [{"id": f"instance{i}", "telemetry": {
        "healthy": True, "observed_at_ms": now_ms,
        "serving_features": dict(telemetry_features)}} for i in (1, 2)]
    return {"schema_version": 1, "request_id": request_id, "observed_at_ms": now_ms,
            "request": {"http_method": "GET", "endpoint_id": "GET /api/users/:id",
                        "endpoint_complexity": "light", "complexity_score": 1,
                        "db_query_count": 1, "content_length_bytes": None},
            "pool": {"instance_count": 2, "peers": peers}}


def uds_call(index, socket_path, timeout_s):
    context = make_context(f"benchmark-uds-{index}")
    body = json.dumps(context, separators=(",", ":")).encode()
    request = (b"POST /predict HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
               b"Content-Type: application/json\r\nContent-Length: " + str(len(body)).encode()
               + b"\r\n\r\n" + body)
    started = time.perf_counter_ns()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout_s)
        client.connect(socket_path)
        client.sendall(request)
        response = bytearray()
        while b"\r\n\r\n" not in response:
            chunk = client.recv(4096)
            if not chunk:
                raise ConnectionError("UDS closed before response headers")
            response.extend(chunk)
        head, payload = bytes(response).split(b"\r\n\r\n", 1)
        header_lines = head.split(b"\r\n")
        status = int(header_lines[0].split()[1])
        headers = {}
        for line in header_lines[1:]:
            if b":" in line:
                key, value = line.split(b":", 1)
                headers[key.strip().lower()] = value.strip()
        length = int(headers.get(b"content-length", b"0"))
        while len(payload) < length:
            chunk = client.recv(4096)
            if not chunk:
                raise ConnectionError("UDS response body ended early")
            payload += chunk
    elapsed_ms = (time.perf_counter_ns()-started)/1e6
    body_data = json.loads(payload[:length])
    timing_headers = {
        name.decode(): float(headers[key]) for key, name in (
            (b"x-inference-response-construction-ms", b"response_construction_ms"),
            (b"x-inference-response-serialization-ms", b"response_serialization_ms"),
            (b"x-inference-server-processing-ms", b"server_processing_ms")) if key in headers}
    body_data.update(timing_headers)
    return status, elapsed_ms, body_data


def http_call(index, url, timeout_s, experiment_id):
    request = urllib.request.Request(url, method="GET", headers={
        "x-system-type": "system-c", "x-experiment-id": experiment_id,
        "x-test-tool": "system-c-diagnostic-benchmark"})
    started = time.perf_counter_ns()
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            response.read()
            status = response.status
    except urllib.error.HTTPError as exc:
        exc.read()
        status = exc.code
    except Exception as exc:
        return None, (time.perf_counter_ns()-started)/1e6, repr(exc)
    return status, (time.perf_counter_ns()-started)/1e6, None


def decision_log_stages(path, experiment_id):
    if not path or not Path(path).is_file():
        return {}
    fields = ("feature_mapping_ms", "feature_validation_ms", "dataframe_build_ms",
              "preprocessing_ms", "estimator_prediction_ms", "output_validation_ms",
              "queue_wait_ms", "server_ms", "response_construction_ms",
              "response_serialization_ms", "server_processing_ms", "rpc_ms", "pre_route_ms")
    samples = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("experiment_id") != experiment_id:
                continue
            sample = {}
            for name in fields:
                try:
                    value = float(row.get(name, ""))
                    if math.isfinite(value):
                        sample[name] = value
                except (TypeError, ValueError):
                    pass
            samples.append(sample)
    return {"rows": len(samples), "stages": stage_distributions(samples)}


def service_benchmark(args):
    if args.mode == "uds":
        def call(index):
            started = time.perf_counter_ns()
            try:
                return uds_call(index, args.socket, args.timeout)
            except Exception as exc:
                return None, (time.perf_counter_ns()-started)/1e6, {"client_error":repr(exc)}
    else:
        if not args.url:
            raise ValueError("--url is required for HTTP mode")
        call = lambda i: http_call(i, args.url, args.timeout, args.experiment_id)
    started = time.perf_counter_ns()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(call, range(args.requests)))
    elapsed = (time.perf_counter_ns()-started)/1e9
    statuses = Counter(str(result[0]) if result[0] is not None else "client_error" for result in results)
    latencies = [result[1] for result in results]
    output = {"mode": args.mode, "requests": args.requests,
              "concurrency": args.concurrency, "timeout_s": args.timeout,
              "statuses": dict(statuses), "latency": distribution(latencies, elapsed)}
    if args.mode == "uds":
        output["response_stages"] = stage_distributions(
            [result[2] for result in results if isinstance(result[2], dict)])
        output["errors"] = [result[2] for result in results if result[0] != 200]
    else:
        output["client_errors"] = [result[2] for result in results if result[2]]
        if args.decision_log:
            time.sleep(1.1)  # allow Nginx's configured access-log flush interval
            output["gateway_log_stages"] = decision_log_stages(args.decision_log, args.experiment_id)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("model", "uds", "http"), required=True)
    parser.add_argument("--bundle", default=os.getenv("C_MODEL_BUNDLE", "/bundle"))
    parser.add_argument("--artifact")
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2,
                        help="in-memory estimator n_jobs override; artifact remains unchanged")
    parser.add_argument("--native-threads", type=int, choices=(1, 2), default=1,
                        help="temporary threadpoolctl limit during model benchmark")
    parser.add_argument("--warmup", type=int, default=200)
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--socket", default="/run/ml/predict.sock")
    parser.add_argument("--url", help="full gateway URL, preferably a safe GET endpoint")
    parser.add_argument("--requests", type=int, default=51)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--experiment-id", default="C-inference-benchmark")
    parser.add_argument("--decision-log")
    parser.add_argument("--output", help="optional JSON output path; stdout is the default")
    args = parser.parse_args()
    if args.requests < 1 or args.concurrency < 1 or args.concurrency > args.requests:
        parser.error("requests and concurrency must be positive; concurrency cannot exceed requests")
    if args.mode == "model" and (args.repetitions < 1 or args.warmup < 0):
        parser.error("model repetitions must be positive and warmup non-negative")
    result = model_benchmark(args) if args.mode == "model" else service_benchmark(args)
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        Path(args.output).write_text(rendered+"\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()

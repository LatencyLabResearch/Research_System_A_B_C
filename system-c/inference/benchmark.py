"""Reproducible model-only, UDS, and gateway HTTP diagnostic benchmarks.

Model mode compares the frozen Pipeline.predict route with an experimental
split-stage call over identical mapped rows. It never writes the model artifact.
UDS and HTTP modes use only Python's standard library.
"""
import argparse
from contextlib import nullcontext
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
MODEL_IDENTITIES = {
    "CU": {"model_variant":"CU", "model_id":"CU__xgboost__T00__100000",
           "artifact_sha256":"d15a490add0d39d3489a9f61861e8adec9c8812e12e8597636314b06d5b250b8",
           "feature_count":15},
    "CW": {"model_variant":"CW", "model_id":"CW__xgboost__T00__400000",
           "artifact_sha256":"99531b48308e63bf0082771235365cb740696bec4c8ee00c97ba2c308719b89d",
           "feature_count":12},
}


def percentile(values, p):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p * len(ordered)) - 1)] if ordered else None


def distribution(values, elapsed_s=None):
    if elapsed_s is not None and (not math.isfinite(elapsed_s) or elapsed_s < 0):
        raise ValueError("non-finite or negative benchmark elapsed time")
    if not values:
        result = {"count": 0}
        if elapsed_s is not None:
            result.update({"throughput_per_s":None, "elapsed_s":elapsed_s})
        return result
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values):
        raise ValueError("non-finite timing or statistical sample")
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
                    if key.endswith("_ms") and isinstance(value, (int, float))})
    result = {}
    for name in names:
        values = [sample[name] for sample in samples if name in sample]
        if any(not math.isfinite(value) for value in values):
            raise ValueError(f"non-finite timing measurement: {name}")
        result[name] = distribution(values)
    return result


def prediction_parity(reference, candidate):
    """Strict parity report; non-finite values are failures, never filtered."""
    if len(reference) != len(candidate):
        return {"passed":False, "error":"prediction_count_mismatch",
                "reference_count":len(reference), "candidate_count":len(candidate),
                "max_abs_difference":None}
    differences = []
    for index, (expected, actual) in enumerate(zip(reference, candidate)):
        if not math.isfinite(expected) or not math.isfinite(actual):
            return {"passed":False, "error":"non_finite_prediction",
                    "row":index, "reference_finite":math.isfinite(expected),
                    "candidate_finite":math.isfinite(actual), "max_abs_difference":None}
        differences.append(abs(expected-actual))
        if not math.isfinite(differences[-1]):
            return {"passed":False, "error":"non_finite_prediction_difference",
                    "row":index, "max_abs_difference":None}
    passed = all(difference <= max(TOLERANCE_ABS, abs(expected)*TOLERANCE_REL)
                 for expected, difference in zip(reference, differences))
    return {"passed":passed, "max_abs_difference":max(differences) if differences else 0.0,
            "error":None if passed else "prediction_parity_mismatch"}


def json_safe_diagnostics(value):
    """Replace non-finite numbers with null and report each exact result path."""
    failures = []
    def visit(node, path="$" ):
        if isinstance(node, float) and not math.isfinite(node):
            failures.append({"kind":"non_finite_result_value", "path":path,
                             "value":"NaN" if math.isnan(node) else ("Infinity" if node > 0 else "-Infinity")})
            return None
        if isinstance(node, dict):
            return {key:visit(item, f"{path}.{key}") for key,item in node.items()}
        if isinstance(node, (list, tuple)):
            return [visit(item, f"{path}[{index}]") for index,item in enumerate(node)]
        return node
    return visit(value), failures


def representative_rows(contract):
    """Mapped valid rows across all endpoints and mapper boundary cases."""
    vocab = contract.get("_categorical_vocabulary", {})
    for endpoint, method in SUPPORTED:
        if endpoint not in vocab.get("endpoint_id", []):
            raise ValueError(f"required endpoint is absent from fitted vocabulary: {endpoint}")
        if "http_method" in contract["feature_names"] and method not in vocab.get("http_method", []):
            raise ValueError(f"required method is absent from fitted vocabulary: {method}")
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


def expanded_rows(contract, count=256):
    """Deterministic parity corpus: endpoints, boundaries, nulls, unknown categories."""
    rows = representative_rows(contract)
    categorical = set(contract.get("categorical_features", ()))
    numeric = [name for name in contract["feature_names"] if name not in categorical]
    if rows:
        missing = dict(rows[0])
        for name in numeric:
            missing[name] = None
        rows.append(missing)
        missing_categories = dict(rows[0])
        for name in categorical:
            missing_categories[name] = None
        rows.append(missing_categories)
        unknown = dict(rows[-2])
        for name in categorical:
            unknown[name] = "__parity_unknown_category__"
        rows.append(unknown)
        for i in range(count):
            base = dict(rows[i % len(rows)])
            for j, name in enumerate(numeric):
                base[name] = float(((i * 37 + j * 13) % 10001) / 100.0)
            rows.append(base)
    return rows


def model_benchmark(args):
    bundle = Path(args.bundle).resolve()
    contract_name, artifact_name = {"CU":("contract.json", "model.joblib"),
                                    "CW":("contract.cw.json", "model-cw.joblib")}[args.variant]
    contract = json.loads((bundle / contract_name).read_text(encoding="utf-8"))
    artifact = Path(args.artifact).resolve() if args.artifact else (bundle / artifact_name).resolve()
    expected_identity = MODEL_IDENTITIES[args.variant]
    if (contract.get("configuration") != args.variant
            or contract.get("model_id") != expected_identity["model_id"]
            or contract.get("artifact_sha256") != expected_identity["artifact_sha256"]
            or contract.get("selection_status") != "experimental_only"
            or len(contract.get("feature_names", [])) != expected_identity["feature_count"]):
        raise ValueError("selected model variant does not match its runtime contract")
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
    rows = expanded_rows(contract)
    reference_predictions = [adapter.predict_ms(model, row, contract) for row in rows]

    try:
        from threadpoolctl import threadpool_info, threadpool_limits
    except ImportError as exc:
        raise RuntimeError("threadpoolctl from requirements-model.txt is required") from exc
    thread_info_before = threadpool_info()
    if args.threads is not None:
        estimator.set_params(n_jobs=args.threads)
    native_context = (threadpool_limits(limits=args.native_threads)
                      if args.native_threads is not None else nullcontext())
    native_context.__enter__()
    try:
        thread_info_active = threadpool_info()
        thread_error = None
        try:
            changed_pipeline = [adapter.predict_ms(model, row, contract) for row in rows]
            thread_report = prediction_parity(reference_predictions, changed_pipeline)
            thread_differences = ([thread_report["max_abs_difference"]]
                                  if thread_report["max_abs_difference"] is not None else [])
            thread_parity = thread_report["passed"]
        except Exception as exc:
            changed_pipeline, thread_differences, thread_parity = None, [], False
            thread_error = repr(exc)
        candidate_error = None
        if thread_parity:
            try:
                candidate_predictions = [adapter.predict_profiled(model, row, contract)[0] for row in rows]
                candidate_report = prediction_parity(changed_pipeline, candidate_predictions)
                candidate_differences = ([candidate_report["max_abs_difference"]]
                                         if candidate_report["max_abs_difference"] is not None else [])
                parity = candidate_report["passed"]
                if not parity:
                    candidate_error = candidate_report.get("error")
            except Exception as exc:
                candidate_differences, parity = [], False
                candidate_error = repr(exc)
        else:
            candidate_differences, parity = [], False
            candidate_error = "baseline_prediction_parity_failed"

        optimizer = None
        optimizer_parity = {"passed":False,
                            "error":None if thread_parity else "baseline_prediction_parity_failed"}
        if thread_parity:
            try:
                optimizer = adapter.build_single_row_preprocessor(model, contract)
                optimizer_parity = adapter.verify_single_row_preprocessor(
                    model, optimizer, rows, contract)
            except Exception as exc:
                optimizer_parity = {"passed":False, "error":repr(exc)}

        output = {"mode": "model_only", "model_variant":args.variant,
                  "model_id": contract["model_id"],
                  "selection_status": contract["selection_status"],
                  "artifact_sha256": digest, "feature_count": len(contract["feature_names"]),
                  "input_rows": len(rows), "warmup_per_path": args.warmup,
                  "repetitions_per_path": args.repetitions * 2,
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
                      "error": thread_error if thread_error else (
                          None if thread_parity else thread_report.get("error")),
                      "tolerance": f"max({TOLERANCE_ABS}, abs(reference) * {TOLERANCE_REL})"},
                  "split_stage_parity": {
                      "passed": parity,
                      "max_abs_difference": max(candidate_differences) if candidate_differences else None,
                      "error": candidate_error,
                      "tolerance": f"max({TOLERANCE_ABS}, abs(reference) * {TOLERANCE_REL})"},
                  "single_row_parity": optimizer_parity,
                  "preprocessor_audit": optimizer.audit() if optimizer else None,
                  "profiling_note": "stage timers instrument calls; total_call_ms includes instrumentation overhead",
                  "benchmark_order": "two passes with opposite interleaved path order; each path sees identical rows",
                  "passes": 2}

        functions = {
            "pipeline_predict": lambda row: (adapter.predict_ms(model, row, contract), {}),
            "pipeline_profiled": lambda row: adapter.predict_pipeline_profiled(model, row, contract),
            "split_stage_candidate": lambda row: adapter.predict_profiled(model, row, contract),
            "single_row_candidate": lambda row: adapter.predict_single_row_profiled(
                model, optimizer, row, contract),
        }
        def benchmark_paths(names):
            for name, fn in functions.items():
                if name not in names:
                    continue
                for index in range(args.warmup):
                    fn(rows[index % len(rows)])
            durations, stages = {name:[] for name in names}, {name:[] for name in names}
            run_start = time.perf_counter_ns()
            # Interleave paths per input to limit warm-up and drift bias.
            for pass_index in range(2):
                for index in range(args.repetitions):
                    forward = (index + pass_index) % 2 == 0
                    order = names if forward else tuple(reversed(names))
                    for name in order:
                        start = time.perf_counter_ns()
                        value, timing = functions[name](rows[index % len(rows)])
                        elapsed = (time.perf_counter_ns()-start)/1e6
                        durations[name].append(elapsed)
                        sample = dict(timing)
                        sample["total_call_ms"] = elapsed
                        stages[name].append(sample)
                        if not math.isfinite(value):
                            raise ValueError("non-finite model prediction")
            elapsed_s = (time.perf_counter_ns()-run_start)/1e9
            output["interleaved_benchmark_wall_elapsed_s"] = elapsed_s
            output["throughput_note"] = (
                "Per-path throughput is omitted: implementations shared an interleaved wall-clock interval. "
                "Each path reports measured call latency and summed call time.")
            return {name:{"latency":distribution(durations[name]),
                          "measured_call_count":len(durations[name]),
                          "measured_call_time_ms_total":sum(durations[name]),
                          "stages":stage_distributions(stages[name])} for name in names}

        output["benchmarks"] = {}
        if thread_parity:
            names = ["pipeline_predict", "pipeline_profiled"]
            if parity:
                names.append("split_stage_candidate")
            if optimizer_parity.get("passed"):
                names.append("single_row_candidate")
            output["benchmarks"] = benchmark_paths(tuple(names))
        output["candidate_status"] = "benchmarked" if parity else "skipped_parity_gate"
        output["single_row_candidate_status"] = (
            "benchmarked" if optimizer_parity.get("passed") else "skipped_parity_gate")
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
    identities = Counter()
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("experiment_id") != experiment_id:
                continue
            identity = (row.get("model_variant"), row.get("model_id"),
                        row.get("artifact_sha256"))
            if identity[1]:
                identities[identity] += 1
            sample = {}
            for name in fields:
                try:
                    value = float(row.get(name, ""))
                    if math.isfinite(value):
                        sample[name] = value
                except (TypeError, ValueError):
                    pass
            samples.append(sample)
    return {"rows": len(samples), "stages": stage_distributions(samples),
            "model_identities":[{"model_variant":key[0], "model_id":key[1],
                                 "artifact_sha256":key[2], "count":count}
                                for key,count in identities.items()]}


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
              "model_variant":args.variant,
              "expected_model_identity":MODEL_IDENTITIES[args.variant],
              "concurrency": args.concurrency, "timeout_s": args.timeout,
              "statuses": dict(statuses), "latency": distribution(latencies, elapsed)}
    if args.mode == "uds":
        identities = Counter(
            (body.get("model_variant"), body.get("model_id"), body.get("artifact_sha256"),
             body.get("feature_count"))
            for status, _, body in results if status == 200 and isinstance(body, dict))
        output["prediction_model_identities"] = [
            {"model_variant":key[0], "model_id":key[1], "artifact_sha256":key[2],
             "feature_count":key[3], "count":count} for key,count in identities.items()]
        expected = MODEL_IDENTITIES[args.variant]
        output["model_identity_mismatches"] = sum(
            count for key,count in identities.items()
            if key != (expected["model_variant"], expected["model_id"],
                       expected["artifact_sha256"], expected["feature_count"]))
        output["response_stages"] = stage_distributions(
            [result[2] for result in results if isinstance(result[2], dict)])
        output["errors"] = [result[2] for result in results if result[0] != 200]
    else:
        output["client_errors"] = [result[2] for result in results if result[2]]
        if args.decision_log:
            time.sleep(1.1)  # allow Nginx's configured access-log flush interval
            gateway = decision_log_stages(args.decision_log, args.experiment_id)
            expected = MODEL_IDENTITIES[args.variant]
            gateway["model_identity_mismatches"] = sum(
                item["count"] for item in gateway["model_identities"]
                if (item["model_variant"], item["model_id"], item["artifact_sha256"])
                != (expected["model_variant"], expected["model_id"],
                    expected["artifact_sha256"]))
            output["gateway_log_stages"] = gateway
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("model", "uds", "http"), required=True)
    parser.add_argument("--bundle", default=os.getenv("C_MODEL_BUNDLE", "/bundle"))
    parser.add_argument("--artifact")
    parser.add_argument("--variant", choices=("CU", "CW"),
                        default=os.getenv("C_MODEL_VARIANT", "CU"))
    parser.add_argument("--threads", type=int, choices=(1, 2), default=None,
                        help="optional in-memory estimator n_jobs override")
    parser.add_argument("--native-threads", type=int, choices=(1, 2), default=None,
                        help="optional temporary threadpoolctl limit")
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
    try:
        result = model_benchmark(args) if args.mode == "model" else service_benchmark(args)
    except Exception as exc:
        result = {"mode":args.mode, "status":"diagnostic_error",
                  "diagnostic_error":{"type":type(exc).__name__, "message":str(exc)}}
    result, non_finite = json_safe_diagnostics(result)
    if non_finite:
        result.setdefault("diagnostic_failures", []).extend(non_finite)
        result["status"] = "diagnostic_failure"
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if args.output:
        Path(args.output).write_text(rendered+"\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()

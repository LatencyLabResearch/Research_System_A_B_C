import csv
import json
from pathlib import Path
from collections import Counter


ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "analysis"

SYSTEMS = ["system-a", "system-b", "system-c"]
EXPERIMENTS = [19, 20, 21]
TRIALS = [1, 2, 3]

PATTERNS = {
    19: "Steady",
    20: "Peak",
    21: "Burst",
}

THRESHOLDS = {
    19: (3000, 0.01),
    20: (4000, 0.05),
    21: (6000, 0.20),
}

performance_rows = []
integrity_rows = []
ml_rows = []


def read_json(path):
    if not path.exists():
        return {}

    data = path.read_bytes()

    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return json.loads(data.decode("utf-16"))

    return json.loads(data.decode("utf-8-sig"))


def metric(summary, name):
    value = summary.get("metrics", {}).get(name, {})
    return value.get("values", value)


def percentage(value):
    if value is None:
        return None

    return float(value) * 100


def divide(numerator, denominator):
    if numerator is None or not denominator:
        return None

    return numerator / denominator


def write_csv(name, rows):
    if not rows:
        return

    path = OUTPUT / name

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {name} ({len(rows)} records)")


def scan_backend_files(folder):

    request_ids = set()
    duplicate_ids = 0
    missing_ids = 0
    total = 0

    status_counts = Counter()
    instance_counts = Counter()

    files = sorted(folder.glob("actual_instance*.csv"))

    for path in files:

        instance_count = 0

        with path.open(
            encoding="utf-8-sig",
            newline="",
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                total += 1
                instance_count += 1

                request_id = row.get("request_id")

                if not request_id:
                    missing_ids += 1

                elif request_id in request_ids:
                    duplicate_ids += 1

                else:
                    request_ids.add(request_id)

                status = row.get("status_code", "unknown")

                status_counts[str(status)] += 1

        instance_counts[path.stem] = instance_count

    return {
        "total": total,
        "duplicates": duplicate_ids,
        "missing_ids": missing_ids,
        "statuses": status_counts,
        "instances": instance_counts,
    }


for system in SYSTEMS:

    for experiment in EXPERIMENTS:

        for trial in TRIALS:

            folder = (
                ROOT
                / system
                / f"exp{experiment}"
                / f"trial_{trial:02d}"
            )

            label = {
                "System": system,
                "Experiment": f"Exp-{experiment}",
                "Pattern": PATTERNS[experiment],
                "Trial": trial,
            }

            print(
                f"Processing {system}, "
                f"Exp-{experiment}, Trial {trial}"
            )

            summary_path = folder / "k6_summary.json"

            if not summary_path.exists():
                raise FileNotFoundError(summary_path)

            summary = read_json(summary_path)

            duration = metric(summary, "http_req_duration")
            requests = metric(summary, "http_reqs")
            failed = metric(summary, "http_req_failed")

            timing = read_json(
                folder / "experiment_timing.json"
            )

            runtime = read_json(
                folder / "runtime_validation.json"
            )

            total_requests = int(requests["count"])

            failure_rate = failed.get(
                "rate", failed.get("value")
            )

            if failure_rate is None:
                raise ValueError(
                    f"Missing HTTP failure rate: {folder}"
                )

            failure_rate = float(failure_rate)

            failed_requests = round(
                total_requests * failure_rate
            )

            successful_requests = (
                total_requests - failed_requests
            )

            p95_limit, error_limit = THRESHOLDS[
                experiment
            ]

            p95 = float(duration["p(95)"])

            latency_pass = p95 < p95_limit
            error_pass = failure_rate < error_limit

            exit_code = timing.get(
                "K6ExitCode",
                runtime.get("K6ExitCode"),
            )

            # -----------------------------------------
            # 1. System performance dataset
            # -----------------------------------------

            performance_rows.append({
                **label,

                "TotalRequests": total_requests,
                "SuccessfulRequests": successful_requests,
                "FailedRequests": failed_requests,

                "Throughput_req_s": requests.get("rate"),

                "AvgLatency_ms": duration.get("avg"),
                "MedianLatency_ms": duration.get("med"),
                "P90Latency_ms": duration.get("p(90)"),
                "P95Latency_ms": p95,
                "MaxLatency_ms": duration.get("max"),
                "MinLatency_ms": duration.get("min"),

                "ErrorRate_pct": failure_rate * 100,

                "P95Threshold_ms": p95_limit,
                "ErrorThreshold_pct": error_limit * 100,

                "LatencyThresholdPassed": latency_pass,
                "ErrorThresholdPassed": error_pass,

                "AllThresholdsPassed": (
                    latency_pass and error_pass
                ),

                "K6ExitCode": exit_code,

                "TimingAvailable": bool(timing),

                "StartTimeUTC": timing.get(
                    "StartTimeUTC"
                ),

                "EndTimeUTC": timing.get(
                    "EndTimeUTC"
                ),

                "TimingBasis": timing.get(
                    "TimingBasis"
                ),

                "Source": str(
                    summary_path.relative_to(ROOT)
                ),
            })

            # -----------------------------------------
            # 2. Backend data integrity
            # -----------------------------------------

            backend = scan_backend_files(folder)

            backend_total = backend["total"]
            statuses = backend["statuses"]
            instance_counts = backend["instances"]

            integrity_rows.append({
                **label,

                "K6Requests": total_requests,
                "BackendRecords": backend_total,

                "RequestDifference": (
                    total_requests - backend_total
                ),

                "BackendRecordRatio_pct": (
                    100 * backend_total / total_requests
                ),

                "DuplicateRequestIDs": (
                    backend["duplicates"]
                ),

                "MissingRequestIDs": (
                    backend["missing_ids"]
                ),

                "BackendHTTP200": statuses.get("200", 0),
                "BackendHTTP201": statuses.get("201", 0),
                "BackendHTTP500": statuses.get("500", 0),
                "BackendHTTP503": statuses.get("503", 0),

                "InstancesServingRequests": sum(
                    count > 0
                    for count in instance_counts.values()
                ),

                "Instance1Requests": instance_counts.get(
                    "actual_instance1", 0
                ),

                "Instance2Requests": instance_counts.get(
                    "actual_instance2", 0
                ),

                "Instance3Requests": instance_counts.get(
                    "actual_instance3", 0
                ),

                "Instance4Requests": instance_counts.get(
                    "actual_instance4", 0
                ),

                "Instance5Requests": instance_counts.get(
                    "actual_instance5", 0
                ),

                "TimestampExcludedRecordsRecovered":
                    runtime.get("TimestampExcludedRecords"),

                "RecoveryMethod":
                    runtime.get("RecoveryMethod"),

                "RecordedDifferenceExplanation":
                    runtime.get(
                        "RemainingDifferenceExplanation"
                    ),

                "TimingAvailable": bool(timing),
            })

            # -----------------------------------------
            # 3. System C ML evaluation dataset
            # -----------------------------------------

            if system != "system-c":
                continue

            accuracy = read_json(
                folder / "accuracy.json"
            )

                        decisions = read_json(
                folder / "decision_analysis.json"
            )

            # Support historical JSON list format.
            if isinstance(decisions, list):

                matching_decisions = [
                    item for item in decisions
                    if isinstance(item, dict)
                    and item.get("experiment_id")
                    == f"Exp-{experiment}"
                ]

                if len(matching_decisions) != 1:
                    raise ValueError(
                        f"Unexpected decision records: {folder}"
                    )

                decisions = matching_decisions[0]

            if not isinstance(decisions, dict):
                raise TypeError(
                    f"Invalid decision report: {folder}"
                )

            if decisions.get("experiment_id") != f"Exp-{experiment}":
                raise ValueError(
                    f"Decision experiment mismatch: {folder}"
                )

            prediction_sources = decisions.get(
                "prediction_sources", {}
            )

            policies = decisions.get("policies", {})
            reasons = decisions.get("reasons", {})

            decision_count = decisions.get(
                "requests",
                runtime.get("DecisionRecords"),
            )

            model_count = prediction_sources.get(
                "model",
                runtime.get(
                    "ValidModelPredictions",
                    accuracy.get(
                        "real_model_prediction_records"
                    ),
                ),
            )

            matched_count = accuracy.get("n")

            availability = divide(
                model_count, decision_count
            )

            matched_actual_ratio = divide(
                matched_count, backend_total
            )

            inference = decisions.get("inference_ms", {})
            rpc = decisions.get("rpc_ms", {})
            gateway = decisions.get("gateway_total_ms", {})

            pre_route = decisions.get(
                "all_requests_pre_route_ms", {}
            )

            decision_difference = (
                total_requests - decision_count
                if decision_count is not None
                else None
            )

            ml_rows.append({
                **label,

                "K6Requests": total_requests,
                "BackendRecords": backend_total,
                "DecisionRecords": decision_count,
                "K6DecisionDifference": decision_difference,

                "ValidModelPredictions": model_count,
                "MatchedPredictions": matched_count,

                "PredictionAvailability_pct":
                    percentage(availability),

                "PredictionMatchingCoverage_pct":
                    percentage(
                        accuracy.get("prediction_coverage")
                    ),

                "MatchedBackendCoverage_pct":
                    percentage(matched_actual_ratio),

                "MAE_ms": accuracy.get("mae"),
                "RMSE_ms": accuracy.get("rmse"),
                "R2": accuracy.get("r2"),

                "Underprediction_pct":
                    percentage(
                        accuracy.get("underprediction_rate")
                    ),

                "Overprediction_pct":
                    percentage(
                        accuracy.get("overprediction_rate")
                    ),

                "UnmatchedPredictions":
                    accuracy.get(
                        "unmatched_prediction_records"
                    ),

                "UnmatchedActualRecords":
                    accuracy.get(
                        "unmatched_actual_records"
                    ),

                "PredictionsAvailableByRoutingTime":
                    runtime.get(
                        "PredictionsAvailableByRoutingTime"
                    ),

                "RoundRobinDecisions":
                    policies.get("round_robin"),

                "LeastInflightDecisions":
                    policies.get("least_inflight"),

                "InferenceOverloaded":
                    reasons.get("inference_overloaded"),

                "InferenceMean_ms":
                    inference.get("mean"),

                "InferenceP95_ms":
                    inference.get("p95"),

                "RPCMean_ms":
                    rpc.get("mean"),

                "RPCP95_ms":
                    rpc.get("p95"),

                "PreRouteMean_ms":
                    pre_route.get("mean"),

                "PreRouteP95_ms":
                    pre_route.get("p95"),

                "GatewayMean_ms":
                    gateway.get("mean"),

                "GatewayP95_ms":
                    gateway.get("p95"),
            })


# -----------------------------------------
# Save consolidated datasets
# -----------------------------------------

OUTPUT.mkdir(exist_ok=True)

write_csv("trial_performance.csv", performance_rows)
write_csv("trial_data_integrity.csv", integrity_rows)
write_csv("trial_ml.csv", ml_rows)

assert len(performance_rows) == 27
assert len(integrity_rows) == 27
assert len(ml_rows) == 9

print("\n========== EXTRACTION COMPLETE ==========")

print("Performance records:", len(performance_rows))
print("Integrity records:", len(integrity_rows))
print("ML evaluation records:", len(ml_rows))

print(
    "Total k6 requests:",
    sum(row["TotalRequests"] for row in performance_rows),
)

print(
    "Total backend records:",
    sum(row["BackendRecords"] for row in integrity_rows),
)

print(
    "Total matched ML predictions:",
    sum(row["MatchedPredictions"] or 0 for row in ml_rows),
)

print("Results directory:", OUTPUT)
import csv
import json
import sys

from collections import Counter
from datetime import datetime
from pathlib import Path


trial_dir = Path(sys.argv[1])
run_id = sys.argv[2]
experiment_id = sys.argv[3]


def parse_time(value):
    return datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )


timing = json.loads(
    (trial_dir / "experiment_timing.json").read_text(
        encoding="utf-8-sig"
    )
)

start = parse_time(timing["StartTimeUTC"])
end = parse_time(timing["EndTimeUTC"])

total_actual = 0

# 1. Extract backend request records

raw_dir = trial_dir / "raw_after_shutdown"

for instance in range(1, 6):

    source = raw_dir / f"request-instance-{instance}.csv"
    destination = trial_dir / f"actual_instance{instance}.csv"

    if not source.exists():
        continue

    count = 0

    with source.open(
        encoding="utf-8-sig", newline=""
    ) as src, destination.open(
        "w", encoding="utf-8", newline=""
    ) as dst:

        reader = csv.DictReader(src)
        writer = csv.DictWriter(
            dst, fieldnames=reader.fieldnames
        )

        writer.writeheader()

        for row in reader:

            if row["experiment_id"] != experiment_id:
                continue

            if row["system_type"] != "system-c":
                continue

            timestamp = parse_time(row["timestamp"])

            if not start <= timestamp <= end:
                continue

            writer.writerow(row)
            count += 1

    if count == 0:
        destination.unlink()
    else:
        total_actual += count

    print(f"Instance {instance}: {count} records")


# 2. Extract experiment-specific routing decisions

decision_count = 0
model_count = 0
before_routing = 0

reason_counts = Counter()
policy_counts = Counter()

source = trial_dir / "raw_decisions.jsonl"
destination = trial_dir / "predictions.jsonl"

with source.open(
    encoding="utf-8-sig"
) as src, destination.open(
    "w", encoding="utf-8"
) as dst:

    for line in src:

        if not line.strip():
            continue

        row = json.loads(line)

        if row.get("run_id") != run_id:
            continue

        if row.get("experiment_id") != experiment_id:
            continue

        dst.write(json.dumps(row) + "\n")

        decision_count += 1

        reason_counts[row.get("reason", "unknown")] += 1
        policy_counts[row.get("policy", "unknown")] += 1

        if row.get("source") == "model":

            model_count += 1

            try:
                prediction_time = float(
                    row["prediction_at_ms"]
                )

                routing_time = float(
                    row["routing_at_ms"]
                )

                if prediction_time <= routing_time:
                    before_routing += 1

            except (KeyError, ValueError, TypeError):
                pass


# 3. Read k6 summary

summary = json.loads(
    (trial_dir / "k6_summary.json").read_text(
        encoding="utf-8-sig"
    )
)

requests = summary["metrics"]["http_reqs"]
requests = requests.get("values", requests)

k6_requests = requests["count"]

availability = (
    100 * model_count / decision_count
    if decision_count
    else 0
)


# 4. Save runtime validation

validation = {
    "System": "System C",
    "Experiment": experiment_id,
    "Trial": 3,
    "RunID": run_id,
    "K6Requests": k6_requests,
    "BackendActualRecords": total_actual,
    "DecisionRecords": decision_count,
    "GatewayBackendDifference": (
        decision_count - total_actual
    ),
    "K6DecisionDifference": (
        k6_requests - decision_count
    ),
    "ValidModelPredictions": model_count,
    "OtherDecisions": decision_count - model_count,
    "PredictionAvailability_pct": availability,
    "PredictionsAvailableByRoutingTime": before_routing,
    "DecisionReasons": dict(reason_counts),
    "RoutingPolicies": dict(policy_counts),
}

(trial_dir / "runtime_validation.json").write_text(
    json.dumps(validation, indent=4),
    encoding="utf-8",
)

print(json.dumps(validation, indent=4))
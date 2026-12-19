
import copy
import json
import math
import time
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import joblib
import numpy as np
import pandas as pd

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ML_ROOT = Path(__file__).resolve().parents[1]

DELIVERY_ROOT = ML_ROOT / "final_ml_delivery"

OUTPUT_ROOT = ML_ROOT / "reports" / "ml" / "runtime"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

BASE_URL = "http://127.0.0.1:8000"

TIMEOUT_SECONDS = 10

RESULTS = []

# ==========================================================
# 2. HTTP HELPER
# ==========================================================

def call_api(endpoint, payload=None):

    data = None

    if payload is not None:

        data = json.dumps(payload).encode("utf-8")

    request = Request(
        BASE_URL + endpoint,
        data=data,
        headers={
            "Content-Type": "application/json"
        },
        method="POST" if data else "GET",
    )

    started = time.perf_counter()

    try:

        with urlopen(
            request,
            timeout=TIMEOUT_SECONDS,
        ) as response:

            status = response.status

            body = json.loads(
                response.read().decode("utf-8")
            )

    except HTTPError as error:

        status = error.code

        body = json.loads(
            error.read().decode("utf-8")
        )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    return status, body, elapsed_ms

# ==========================================================
# 3. TEST RESULT HELPER
# ==========================================================

def record(name, passed, details=None):

    RESULTS.append({

        "test": name,

        "passed": bool(passed),

        "details": details,
    })

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")

# ==========================================================
# 4. LOAD MODEL CONTRACT
# ==========================================================

contract = json.loads(

    (
        DELIVERY_ROOT
        / "runtime"
        / "feature_contract.json"
    ).read_text(encoding="utf-8")
)

features = contract["feature_order"]

# ==========================================================
# 5. GENERATE SYNTHETIC TEST INPUT
# ==========================================================

def create_payload(candidate_count):

    candidates = []

    for index in range(1, candidate_count + 1):

        values = {

            "endpoint_id": "L1",

            "http_method": "GET",

            "complexity_score": 1,

            "db_query_count": 1,

            "payload_size_kb": 0,

            "cpu_utilization_pct": 15 * index,

            "memory_usage_mb": 150 + 20 * index,

            "active_connections": 5 * index,

            "event_loop_lag_ms": 2 * index,

            "rolling_avg_cpu_5s": 12 * index,

            "req_per_sec": 10 * index,

            "instance_count": max(2, candidate_count),

            "rolling_avg_latency_5s": 100 * index,

            "p95_latency_5s": 150 * index,

            "p99_latency_5s": 200 * index,
        }

        candidates.append({

            "instance_id": f"instance-{index}",

            "features": values,
        })

    return {
        "candidates": candidates
    }

# ==========================================================
# 6. VERIFY SERVICE HEALTH
# ==========================================================

status, body, elapsed = call_api("/health")

record(

    "Service health",

    status == 200
    and body.get("model_loaded") is True,

    body,
)

# ==========================================================
# 7. VERIFY MODEL IDENTITY
# ==========================================================

status, body, elapsed = call_api("/model-info")

identity_passed = (

    status == 200

    and body.get("configuration") == "CU"

    and body.get("features") == features

    and body.get("model_sha256")
        == contract["model_sha256"]
)

record(
    "Model identity and feature order",
    identity_passed,
    body,
)

if not identity_passed:

    raise RuntimeError(
        "Incorrect model service identity"
    )

# ==========================================================
# 8. VALID BATCH PREDICTIONS
# ==========================================================

for size in [1, 3, 5]:

    payload = create_payload(size)

    status, body, elapsed = call_api(

        "/predict-routing",

        payload,
    )

    predictions = body.get("predictions", [])

    valid = (

        status == 200

        and len(predictions) == size

        and all(

            math.isfinite(
                item["predicted_latency_ms"]
            )

            and item["predicted_latency_ms"] >= 0

            for item in predictions
        )

        and [

            item["instance_id"]

            for item in predictions

        ] == [

            item["instance_id"]

            for item in payload["candidates"]
        ]
    )

    record(

        f"Valid batch prediction: {size} candidates",

        valid,

        {
            "http_status": status,
            "api_round_trip_ms": elapsed,
            "response": body,
        },
    )

    if valid:

        best = min(

            predictions,

            key=lambda item: (
                item["predicted_latency_ms"]
            ),
        )

        record(

            f"Correct recommendation: {size} candidates",

            body["recommended_instance_id"]
            == best["instance_id"],
        )

# ==========================================================
# 9. INVALID INPUT TESTS
# ==========================================================

invalid_cases = []

# Missing feature

payload = create_payload(3)

del payload["candidates"][0]["features"][
    "cpu_utilization_pct"
]

invalid_cases.append(
    ("Missing required feature", payload)
)

# Unexpected feature

payload = create_payload(3)

payload["candidates"][0]["features"][
    "response_time_ms"
] = 100

invalid_cases.append(
    ("Unexpected target feature", payload)
)

# Invalid CPU

payload = create_payload(3)

payload["candidates"][0]["features"][
    "cpu_utilization_pct"
] = 150

invalid_cases.append(
    ("Invalid CPU utilization", payload)
)

# Duplicate instance ID

payload = create_payload(3)

payload["candidates"][1]["instance_id"] = (
    payload["candidates"][0]["instance_id"]
)

invalid_cases.append(
    ("Duplicate instance identifier", payload)
)

# Inconsistent request metadata

payload = create_payload(3)

payload["candidates"][1]["features"][
    "http_method"
] = "POST"

invalid_cases.append(
    ("Inconsistent request features", payload)
)

# Invalid percentile ordering

payload = create_payload(3)

payload["candidates"][0]["features"][
    "p95_latency_5s"
] = 900

invalid_cases.append(
    ("Invalid percentile ordering", payload)
)

# Empty candidate list

invalid_cases.append(

    (
        "Empty candidate list",
        {"candidates": []},
    )
)

# Too many candidates

invalid_cases.append(

    (
        "Excessive candidate count",
        create_payload(6),
    )
)

for name, payload in invalid_cases:

    status, body, elapsed = call_api(

        "/predict-routing",

        payload,
    )

    record(

        name,

        status == 422,

        {
            "http_status": status,
            "response": body,
        },
    )

# ==========================================================
# 10. DIRECT MODEL VS API CONSISTENCY
# ==========================================================

model_path = (

    DELIVERY_ROOT

    / contract["model_relative_path"]
)

pipeline = joblib.load(model_path)

payload = create_payload(3)

frame = pd.DataFrame(

    [

        candidate["features"]

        for candidate in payload["candidates"]
    ],

    columns=features,
)

# Match the API's numerical conversion.

for item in contract["features"]:

    if item["data_type"] == "number":

        frame[item["feature_name"]] = (

            frame[item["feature_name"]]
            .astype(float)
        )

direct_raw = np.asarray(

    pipeline.predict(frame),

    dtype=float,
)

if not np.isfinite(direct_raw).all():

    raise RuntimeError(
        "Non-finite direct model prediction"
    )

direct_predictions = np.maximum(
    direct_raw,
    0.0,
)

status, body, elapsed = call_api(

    "/predict-routing",

    payload,
)

api_predictions = np.asarray(

    [

        item["predicted_latency_ms"]

        for item in body.get("predictions", [])
    ],

    dtype=float,
)

consistent = (

    status == 200

    and api_predictions.shape
        == direct_predictions.shape

    and np.allclose(

        direct_predictions,

        api_predictions,

        rtol=1e-6,

        atol=1e-4,
    )
)

record(

    "Direct model vs API prediction consistency",

    consistent,

    {

        "direct_predictions":
            direct_predictions.tolist(),

        "api_predictions":
            api_predictions.tolist(),
    },
)

# ==========================================================
# 11. SAVE RESULTS
# ==========================================================

passed = sum(

    result["passed"]

    for result in RESULTS
)

summary = {

    "configuration": "CU",

    "total_tests": len(RESULTS),

    "passed_tests": passed,

    "failed_tests": len(RESULTS) - passed,

    "all_tests_passed":
        passed == len(RESULTS),

    "synthetic_inputs_used": True,

    "runtime_feature_availability_verified":
        False,

    "deployment_validated": False,

    "new_models_trained": 0,
}

(
    OUTPUT_ROOT
    / "prediction_service_test_results.json"
).write_text(

    json.dumps(RESULTS, indent=4),

    encoding="utf-8",
)

(
    OUTPUT_ROOT
    / "prediction_service_test_summary.json"
).write_text(

    json.dumps(summary, indent=4),

    encoding="utf-8",
)

print()
print("=" * 60)
print("PREDICTION SERVICE TEST SUMMARY")
print("=" * 60)

print(json.dumps(summary, indent=4))

if not summary["all_tests_passed"]:

    raise SystemExit(1)
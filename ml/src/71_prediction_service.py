
import hashlib
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException

from pydantic import BaseModel, ConfigDict


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ML_ROOT = Path(__file__).resolve().parents[1]

DELIVERY_ROOT = ML_ROOT / "final_ml_delivery"

CONTRACT_PATH = (
    DELIVERY_ROOT
    / "runtime"
    / "feature_contract.json"
)

MAX_CANDIDATES = 5


# ==========================================================
# 2. LOAD FEATURE CONTRACT
# ==========================================================

contract = json.loads(
    CONTRACT_PATH.read_text(encoding="utf-8")
)

FEATURES = contract["feature_order"]

FEATURE_TYPES = {

    item["feature_name"]: item["data_type"]

    for item in contract["features"]
}

SHARED_FEATURES = [

    item["feature_name"]

    for item in contract["features"]

    if item["scope"] in {"request", "system"}
]

MODEL_PATH = (
    DELIVERY_ROOT
    / contract["model_relative_path"]
)


# ==========================================================
# 3. VERIFY AND LOAD MODEL ONCE
# ==========================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


if sha256_file(MODEL_PATH) != contract["model_sha256"]:

    raise RuntimeError("Model checksum mismatch")


pipeline = joblib.load(MODEL_PATH)

if list(pipeline.feature_names_in_) != FEATURES:

    raise RuntimeError("Feature order mismatch")


# ==========================================================
# 4. CREATE API
# ==========================================================

app = FastAPI(

    title="System C Latency Prediction Service",

    version="1.0.0",
)


# ==========================================================
# 5. REQUEST SCHEMA
# ==========================================================

class CandidateInstance(BaseModel):

    model_config = ConfigDict(extra="forbid")

    instance_id: str

    features: dict[str, object]


class RoutingRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    candidates: list[CandidateInstance]


# ==========================================================
# 6. FEATURE VALIDATION
# ==========================================================

def validate_features(values):

    expected = set(FEATURES)

    received = set(values)

    missing = expected - received

    unexpected = received - expected

    if missing:

        raise ValueError(
            f"Missing features: {sorted(missing)}"
        )

    if unexpected:

        raise ValueError(
            f"Unexpected features: {sorted(unexpected)}"
        )

    validated = {}

    for feature in FEATURES:

        value = values[feature]

        expected_type = FEATURE_TYPES[feature]

        if expected_type == "string":

            if not isinstance(value, str):

                raise ValueError(
                    f"{feature} must be a string"
                )

            if not value.strip():

                raise ValueError(
                    f"{feature} cannot be empty"
                )

        else:

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):

                raise ValueError(
                    f"{feature} must be numeric"
                )

            value = float(value)

            if not math.isfinite(value):

                raise ValueError(
                    f"{feature} must be finite"
                )

            if value < 0:

                raise ValueError(
                    f"{feature} cannot be negative"
                )

        validated[feature] = value

    if not 0 <= validated["cpu_utilization_pct"] <= 100:

        raise ValueError("Invalid CPU utilization")

    if not 0 <= validated["rolling_avg_cpu_5s"] <= 100:

        raise ValueError("Invalid rolling CPU utilization")

    instance_count = validated["instance_count"]

    if (
        not instance_count.is_integer()
        or not 1 <= instance_count <= MAX_CANDIDATES
    ):

        raise ValueError("Invalid instance count")

    if not validated["active_connections"].is_integer():

        raise ValueError("Invalid active connection count")

    if not validated["db_query_count"].is_integer():

        raise ValueError("Invalid database query count")

    if (
        validated["p95_latency_5s"]
        > validated["p99_latency_5s"]
    ):

        raise ValueError("Invalid latency percentiles")

    return validated


# ==========================================================
# 7. HEALTH ENDPOINT
# ==========================================================

@app.get("/health")
def health():

    return {

        "status": "ok",

        "model_loaded": True,

        "configuration": contract["configuration"],

        "selection_status":
            contract["selection_status"],

        "deployment_validated": False,
    }


# ==========================================================
# 8. MODEL INFORMATION ENDPOINT
# ==========================================================

@app.get("/model-info")
def model_info():

    return {

        "configuration":
            contract["configuration"],

        "model_name":
            contract["model_name"],

        "model_sha256":
            contract["model_sha256"],

        "feature_count":
            len(FEATURES),

        "features":
            FEATURES,

        "selection_status":
            contract["selection_status"],

        "runtime_feature_availability_verified":
            contract[
                "runtime_feature_availability_verified"
            ],

        "deployment_validated": False,
    }


# ==========================================================
# 9. ROUTING PREDICTION ENDPOINT
# ==========================================================

@app.post("/predict-routing")
def predict_routing(request: RoutingRequest):

    started = time.perf_counter_ns()

    candidates = request.candidates

    if not 1 <= len(candidates) <= MAX_CANDIDATES:

        raise HTTPException(
            status_code=422,
            detail="Invalid candidate count",
        )

    instance_ids = [

        candidate.instance_id

        for candidate in candidates
    ]

    if any(
        not value.strip()
        for value in instance_ids
    ):

        raise HTTPException(
            status_code=422,
            detail="Empty instance identifier",
        )

    if len(instance_ids) != len(set(instance_ids)):

        raise HTTPException(
            status_code=422,
            detail="Duplicate instance identifiers",
        )

    try:

        rows = [

            validate_features(candidate.features)

            for candidate in candidates
        ]

        reference = rows[0]

        for row in rows[1:]:

            for feature in SHARED_FEATURES:

                if row[feature] != reference[feature]:

                    raise ValueError(
                        f"Inconsistent shared feature: {feature}"
                    )

        if len(rows) > reference["instance_count"]:

            raise ValueError(
                "Candidate count exceeds active instance count"
            )

        frame = pd.DataFrame(
            rows,
            columns=FEATURES,
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        )

    try:

        prediction_started = time.perf_counter_ns()

        raw_predictions = np.asarray(

            pipeline.predict(frame),

            dtype=float,
        )

        prediction_ms = (

            time.perf_counter_ns()
            - prediction_started

        ) / 1e6

        if len(raw_predictions) != len(candidates):

            raise RuntimeError(
                "Unexpected prediction count"
            )

        if not np.isfinite(raw_predictions).all():

            raise RuntimeError(
                "Non-finite predictions"
            )

        predictions = np.maximum(
            raw_predictions,
            0.0,
        )

    except Exception:

        raise HTTPException(
            status_code=503,
            detail="Model prediction unavailable",
        )

    results = []

    for candidate, prediction in zip(
        candidates,
        predictions,
    ):

        results.append({

            "instance_id":
                candidate.instance_id,

            "predicted_latency_ms":
                float(prediction),
        })

    best = min(

        results,

        key=lambda item: (
            item["predicted_latency_ms"]
        ),
    )

    processing_ms = (

        time.perf_counter_ns()
        - started

    ) / 1e6

    return {

        "configuration":
            contract["configuration"],

        "selection_status":
            contract["selection_status"],

        "predictions":
            results,

        "recommended_instance_id":
            best["instance_id"],

        "predicted_latency_ms":
            best["predicted_latency_ms"],

        "prediction_time_ms":
            prediction_ms,

        "service_processing_time_ms":
            processing_ms,

        "deployment_validated":
            False,
    }

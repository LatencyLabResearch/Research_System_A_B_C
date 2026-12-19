
import hashlib
import json
from pathlib import Path

import joblib


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ML_ROOT = Path(__file__).resolve().parents[1]

DELIVERY_ROOT = ML_ROOT / "final_ml_delivery"

OUTPUT_ROOT = DELIVERY_ROOT / "runtime"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

CONFIGURATION = "CU"


# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def save_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(chunk)

    return digest.hexdigest()


# ==========================================================
# 3. DEFINE RUNTIME FEATURE SOURCES
# ==========================================================

FEATURE_DEFINITIONS = {

    "endpoint_id": (
        "request",
        "string",
        "Canonical endpoint mapping",
        "Verify exact training category values",
    ),

    "http_method": (
        "request",
        "string",
        "Incoming HTTP method",
        "Verify method encoding",
    ),

    "complexity_score": (
        "request",
        "number",
        "Static endpoint configuration",
        "Match original endpoint complexity mapping",
    ),

    "db_query_count": (
        "request",
        "number",
        "Expected database query count",
        "Verify count is known before execution",
    ),

    "payload_size_kb": (
        "request",
        "number",
        "Incoming request size",
        "Match original payload calculation",
    ),

    "cpu_utilization_pct": (
        "instance",
        "number",
        "Cached instance CPU measurement",
        "Match CPU normalization and freshness",
    ),

    "memory_usage_mb": (
        "instance",
        "number",
        "Cached instance memory measurement",
        "Match original memory units",
    ),

    "active_connections": (
        "instance",
        "number",
        "Cached active connection count",
        "Verify current request inclusion semantics",
    ),

    "event_loop_lag_ms": (
        "instance",
        "number",
        "Cached event loop lag",
        "Match original measurement method",
    ),

    "rolling_avg_cpu_5s": (
        "instance",
        "number",
        "Five-second CPU history",
        "Verify window calculation",
    ),

    "req_per_sec": (
        "instance",
        "number",
        "Recent request arrival rate",
        "Verify five-second window and current request",
    ),

    "instance_count": (
        "system",
        "number",
        "Active instance registry",
        "Match original active instance definition",
    ),

    "rolling_avg_latency_5s": (
        "instance",
        "number",
        "Previously completed request latency history",
        "Verify five-second window and freshness",
    ),

    "p95_latency_5s": (
        "instance",
        "number",
        "Historical latency percentile",
        "Match original percentile calculation",
    ),

    "p99_latency_5s": (
        "instance",
        "number",
        "Historical latency percentile",
        "Match original percentile calculation",
    ),
}


# ==========================================================
# 4. LOAD FINAL MODEL REGISTRY
# ==========================================================

print("=" * 70)
print("RUNTIME FEATURE CONTRACT VERIFICATION")
print("=" * 70)

delivery = read_json(
    DELIVERY_ROOT / "delivery_summary.json"
)

require(
    delivery["offline_ml_delivery_completed"]
    is True,
    "Offline ML delivery is incomplete",
)

registry = read_json(
    DELIVERY_ROOT / "model_registry.json"
)

matches = [

    item

    for item in registry

    if item["configuration"] == CONFIGURATION
]

require(
    len(matches) == 1,
    "Expected exactly one CU model",
)

candidate = matches[0]

model_path = (
    DELIVERY_ROOT
    / candidate["model_relative_path"]
)

metadata_path = (
    DELIVERY_ROOT
    / candidate["metadata_relative_path"]
)

require(
    model_path.is_file(),
    "Model file missing",
)

require(
    metadata_path.is_file(),
    "Model metadata missing",
)


# ==========================================================
# 5. VERIFY MODEL IDENTITY
# ==========================================================

actual_hash = sha256_file(model_path)

require(
    actual_hash == candidate["model_sha256"],
    "Model checksum mismatch",
)

metadata = read_json(metadata_path)

require(
    metadata["model_sha256"] == actual_hash,
    "Metadata checksum mismatch",
)

require(
    metadata["configuration"] == CONFIGURATION,
    "Configuration mismatch",
)

require(
    metadata["identity"]["selection_sha256"]
    == delivery["selection_sha256"],
    "Frozen selection mismatch",
)

features = candidate["features"]

require(
    features == metadata["features"],
    "Registry and metadata feature mismatch",
)

require(
    len(features) == 15,
    "Unexpected feature count",
)

require(
    len(set(features)) == len(features),
    "Duplicate features",
)

require(
    set(features) == set(FEATURE_DEFINITIONS),
    "Runtime feature definitions incomplete",
)


# ==========================================================
# 6. LOAD AND VERIFY MODEL
# ==========================================================

pipeline = joblib.load(model_path)

require(
    list(pipeline.feature_names_in_) == features,
    "Model feature order mismatch",
)

estimator = pipeline.steps[-1][1]

require(
    estimator.__class__.__name__
    == "XGBRegressor",
    "Expected XGBoost model",
)

print("Model checksum: VERIFIED")
print("Model feature order: VERIFIED")
print("Estimator: VERIFIED")


# ==========================================================
# 7. GENERATE FEATURE CONTRACT
# ==========================================================

feature_contract = []

for feature in features:

    scope, dtype, source, verification = (
        FEATURE_DEFINITIONS[feature]
    )

    record = {

        "feature_name": feature,

        "scope": scope,

        "data_type": dtype,

        "required": True,

        "proposed_source": source,

        "verification_required": verification,

        "runtime_verified": False,
    }

    feature_contract.append(record)

    print(
        feature,
        "|",
        scope,
        "|",
        "PENDING RUNTIME VERIFICATION",
    )

contract = {

    "contract_version": 1,

    "configuration": CONFIGURATION,

    "model_name": metadata["model_name"],

    "model_sha256": actual_hash,

    "model_relative_path":
        candidate["model_relative_path"],

    "feature_order": features,

    "feature_count": len(features),

    "features": feature_contract,

    "selection_status":
        candidate["selection_status"],

    "runtime_feature_availability_verified":
        False,

    "deployment_validated": False,
}

save_json(
    OUTPUT_ROOT / "feature_contract.json",
    contract,
)


# ==========================================================
# 8. GENERATE AUDIT REPORT
# ==========================================================

summary = {

    "configuration": CONFIGURATION,

    "model_checksum_verified": True,

    "model_load_verified": True,

    "feature_order_verified": True,

    "estimator_verified": True,

    "feature_contract_created": True,

    "required_features": len(features),

    "runtime_features_verified": 0,

    "runtime_features_pending": len(features),

    "runtime_feature_availability_verified":
        False,

    "deployment_validated": False,

    "new_models_trained": 0,
}

save_json(
    OUTPUT_ROOT / "runtime_audit_summary.json",
    summary,
)

print()
print("=" * 70)
print("RUNTIME FEATURE CONTRACT CREATED")
print("=" * 70)

print("Required features:", len(features))
print("Runtime features pending:", len(features))
print("Output:", OUTPUT_ROOT)

print(
    "Actual pre-routing feature verification "
    "must be completed in System C."
)

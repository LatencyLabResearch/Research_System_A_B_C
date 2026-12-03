from pathlib import Path


# ==================================================
# PROJECT PATHS
# ==================================================

ML_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = ML_ROOT / "data"

SILVER_ROOT = (
    DATA_ROOT / "silver" / "clean_requests"
)

GOLD_ROOT = (
    DATA_ROOT
    / "gold"
    / "request_level_latency_prediction"
)

SPLIT_ROOT = (
    DATA_ROOT
    / "ml_splits"
    / "request_level"
)

REPORT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level"
)

MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level"
)


# ==================================================
# SYSTEMS AND METHODS
# ==================================================

SYSTEMS = [
    "system_a",
    "system_b",
]

SYSTEM_SOURCE_VALUES = {
     "system_a": "A",
     "system_b": "B",
 }

METHODS = [
    "within_experiment",
    "unseen_experiments",
]

TARGET_COLUMN = "response_time_ms"

RANDOM_STATE = 42

BATCH_SIZE = 50_000

# ==================================================
# FEATURE SETS
# ==================================================

REQUEST_FEATURES = [
    "http_method",
    "endpoint_id",
    "complexity_score",
    "db_query_count",
    "payload_size_kb",
    "instance_count",
]

TELEMETRY_FEATURES = [
    "cpu_utilization_pct",
    "memory_usage_mb",
    "active_connections",
    "event_loop_lag_ms",
    "rolling_avg_cpu_5s",
    "rolling_avg_latency_5s",
    "p95_latency_5s",
    "p99_latency_5s",
    "req_per_sec",
]

WORKLOAD_FEATURES = [
    "concurrent_users",
    "traffic_pattern",
    "workload_type",
]

FEATURE_SETS = {
    "F1": REQUEST_FEATURES,
    "F2": REQUEST_FEATURES + TELEMETRY_FEATURES,
    "F3": (
        REQUEST_FEATURES
        + TELEMETRY_FEATURES
        + WORKLOAD_FEATURES
    ),
}

CATEGORICAL_FEATURES = [
    "http_method",
    "endpoint_id",
    "traffic_pattern",
    "workload_type",
]

ALL_FEATURES = FEATURE_SETS["F3"]

METADATA_COLUMNS = [
    "request_id",
    "event_time",
    "instance_id",
    "source_system",
    "source_experiment",
    "status_code",
]


# ==================================================
# METHOD A
# ==================================================

TRAIN_RATIO = 0.55
VALIDATION_RATIO = 0.25
TEST_RATIO = 0.20


# ==================================================
# METHOD B
# ==================================================

TRAIN_EXPERIMENTS = {
    "exp1", "exp2", "exp4", "exp5",
    "exp7", "exp8", "exp10", "exp11",
    "exp13", "exp14", "exp16", "exp17",
    "exp19", "exp20", "exp21", "exp22",
}

VALIDATION_EXPERIMENTS = {
    "exp3", "exp9", "exp15",
}

TEST_EXPERIMENTS = {
    "exp6", "exp12", "exp18", "exp23",
}


# ==================================================
# MEMORY MANAGEMENT
# ==================================================

MAX_TRAIN_ROWS = 100_000

MAX_VALIDATION_ROWS = 30_000

MAX_TEST_ROWS = 50_000


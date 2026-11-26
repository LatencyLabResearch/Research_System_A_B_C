
from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

ML_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = ML_ROOT / "data"

SPLIT_ROOT = DATA_ROOT / "ml_splits"

MODEL_ROOT = ML_ROOT / "models"

REPORT_ROOT = ML_ROOT / "reports" / "ml"


# ============================================================
# TARGET
# ============================================================

TARGET_COLUMN = "future_avg_latency_ms"


# ============================================================
# INITIAL GOLD FEATURE SET
# ============================================================

FEATURE_COLUMNS = [
    "request_count",
    "avg_latency_ms",
    "max_latency_ms",
    "p95_latency_ms",
    "avg_cpu_pct",
    "avg_memory_mb",
    "avg_connections",
    "avg_req_per_sec",
    "error_rate",
    "latency_lag_1",
    "latency_lag_2",
    "cpu_lag_1",
]


# ============================================================
# SYSTEM CONFIGURATION
# ============================================================

SYSTEMS = {
    "system_a": "system_a",
    "system_b": "System_b",
}


# ============================================================
# EVALUATION METHODS
# ============================================================

METHODS = [
    "within_experiment",
    "unseen_experiments",
]


# ============================================================
# REPRODUCIBILITY
# ============================================================

RANDOM_STATE = 42

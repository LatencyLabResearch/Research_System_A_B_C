# request_ml_training_config.py

from request_ml_config import (
    ML_ROOT,
    SPLIT_ROOT,
    TARGET_COLUMN,
    RANDOM_STATE,
    BATCH_SIZE,
)

# ==========================================
# 1. System configurations
# ==========================================

SYSTEMS = [
    "system_a",
    "system_b",
    "combined_ab",
]

METHODS = [
    "within_experiment",
    "unseen_experiments",
]

SOURCE_SYSTEMS = {
    "system_a": ["system_a"],
    "system_b": ["system_b"],
    "combined_ab": ["system_a", "system_b"],
}

# ==========================================
# 2. Output locations
# ==========================================

MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level_progressive"
)

REPORT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_progressive"
)

SAMPLE_ROOT = (
    ML_ROOT
    / "data"
    / "training_manifests"
)

FINAL_MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level_progressive_final"
)

# ==========================================
# 3. Request context features
# ==========================================

REQUEST_FEATURES = [
    "endpoint_id",
    "http_method",
    "complexity_score",
    "db_query_count",
    "payload_size_kb",
]

# ==========================================
# 4. Dynamic system-state features
# ==========================================

SYSTEM_STATE_FEATURES = [
    "cpu_utilization_pct",
    "memory_usage_mb",
    "active_connections",
    "event_loop_lag_ms",
    "rolling_avg_cpu_5s",
    "req_per_sec",
]

# ==========================================
# 5. Historical performance features
# ==========================================

HISTORICAL_FEATURES = [
    "rolling_avg_latency_5s",
    "p95_latency_5s",
    "p99_latency_5s",
]

# ==========================================
# 6. Experimental workload features
# ==========================================

WORKLOAD_FEATURES = [
    "traffic_pattern",
    "workload_type",
]

EXCLUDED_FEATURES = [
    "concurrent_users",
]

CAPACITY_FEATURES = [
    "instance_count",
]

# ==========================================
# 7. All training features
# ==========================================

TRAINING_FEATURES = list(
    dict.fromkeys(
        REQUEST_FEATURES
        + SYSTEM_STATE_FEATURES
        + HISTORICAL_FEATURES
        + WORKLOAD_FEATURES
        + CAPACITY_FEATURES
    )
)

CATEGORICAL_FEATURES = [
    "endpoint_id",
    "http_method",
    "traffic_pattern",
    "workload_type",
]

# ==========================================
# 8. Feature family definitions
# ==========================================

def get_feature_sets(system):

    if system not in SYSTEMS:
        raise ValueError(
            f"Unknown system: {system}"
        )

    request_features = REQUEST_FEATURES.copy()

    state_features = SYSTEM_STATE_FEATURES.copy()

    if system in [
        "system_b",
        "combined_ab",
    ]:
        state_features += CAPACITY_FEATURES

    f1 = request_features

    f2 = f1 + state_features

    f3 = f2 + HISTORICAL_FEATURES

    f4 = f3 + WORKLOAD_FEATURES

    return {
        "F1_v2": f1,
        "F2_v2": f2,
        "F3_v2": f3,
        "F4_v2": f4,
    }

# ==========================================
# 9. Progressive training sizes
# ==========================================

SAMPLE_SIZES = [
    50_000,
    100_000,
    200_000,
    400_000,
    800_000,
]

INCLUDE_FULL_DATA = True

SAMPLING_SEED = RANDOM_STATE

# ==========================================
# 10. Algorithms
# ==========================================

MODEL_NAMES = [
    "dummy",
    "linear_regression",
    "random_forest",
    "xgboost",
]

DEPLOYMENT_CANDIDATE_SETS = [
    "F2_v2",
    "F3_v2",
]

# ==========================================
# 11. Ablation configuration
# ==========================================

ABLATION_SIZES = [
    100_000,
    400_000,
    "full",
]

# ==========================================
# 12. Hyperparameter tuning
# ==========================================

TUNING_TRIALS = 8

# ==========================================
# 13. Inference benchmarking
# ==========================================

INFERENCE_WARMUP = 30

INFERENCE_REPEATS = 300

CANDIDATE_INSTANCE_COUNTS = [
    1, 2, 3, 4, 5
]

# ==========================================
# 14. Training level generator
# ==========================================

def get_training_sizes(total_rows):

    sizes = [
        size
        for size in SAMPLE_SIZES
        if size < total_rows
    ]

    if INCLUDE_FULL_DATA:
        sizes.append(total_rows)

    return sorted(set(sizes))

# old request_ml_training_config.py

# from request_ml_config_v2 import (
#     ML_ROOT,
#     SPLIT_ROOT,
#     MODEL_ROOT,
#     REPORT_ROOT,
#     FINAL_MODEL_ROOT,
#     SYSTEMS,
#     METHODS,
#     TARGET_COLUMN,
#     RANDOM_STATE,
#     BATCH_SIZE,
#     CATEGORICAL_FEATURES,
#     TRAINING_FEATURES,
#     MAX_TRAIN_ROWS,
#     MAX_VALIDATION_ROWS,
#     SAMPLE_SIZES,
#     get_feature_sets,
# )

# from request_feature_audit import (
#     assert_offline_features,
# )

# COMBINED_SYSTEM = "combined_ab"

# TRAINING_SYSTEMS = [
#     *SYSTEMS,
#     COMBINED_SYSTEM,
# ]

# ALGORITHMS = [
#     "dummy",
#     "linear_regression",
#     "random_forest",
#     "xgboost",
# ]

# ROUTING_FEATURE_SETS = [
#     "F2_v2",
#     "F3_v2",
# ]

# TUNING_ALGORITHMS = [
#     "random_forest",
#     "xgboost",
# ]

# TUNING_TRIALS = 8

# INFERENCE_WARMUP = 30
# INFERENCE_REPEATS = 300

# def get_training_feature_sets(system):

#     if system not in TRAINING_SYSTEMS:
#         raise ValueError(
#             f"Unknown system: {system}"
#         )

#     # System B feature families contain
#     # the dynamic instance_count feature.
#     # Use the same schema for combined A+B.

#     if system == COMBINED_SYSTEM:
#         feature_sets = get_feature_sets(
#             "system_b"
#         )
#     else:
#         feature_sets = get_feature_sets(
#             system
#         )

#     for name, features in feature_sets.items():

#         assert_offline_features(
#             features,
#             allow_experimental=(
#                 name == "F4_v2"
#             ),
#         )

#     return feature_sets
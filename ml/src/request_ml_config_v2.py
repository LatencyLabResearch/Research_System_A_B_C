from pathlib import Path

from request_ml_config import (
    ML_ROOT,
    DATA_ROOT,
    SPLIT_ROOT,
    SYSTEMS,
    METHODS,
    TARGET_COLUMN,
    RANDOM_STATE,
    BATCH_SIZE,
    CATEGORICAL_FEATURES,
)

from request_feature_audit import (
    FEATURE_AUDIT,
    assert_offline_features,
)

# ==================================================
# PHASE 1 PATHS
# ==================================================

PHASE1_MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level"
)

PHASE1_REPORT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level"
)

# ==================================================
# PHASE 2 PATHS
# ==================================================

MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level_phase2"
)

REPORT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_phase2"
)

FINAL_MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level_final"
)

# ==================================================
# REQUEST CONTEXT FEATURES
# ==================================================

REQUEST_FEATURES = [
    "endpoint_id",
    "http_method",
    "complexity_score",
    "db_query_count",
    "payload_size_kb",
]


# ==================================================
# DYNAMIC SYSTEM STATE FEATURES
# ==================================================

SYSTEM_STATE_FEATURES = [
    "cpu_utilization_pct",
    "memory_usage_mb",
    "active_connections",
    "event_loop_lag_ms",
    "rolling_avg_cpu_5s",
    "req_per_sec",
]


# ==================================================
# HISTORICAL PERFORMANCE FEATURES
# ==================================================

HISTORICAL_FEATURES = [
    "rolling_avg_latency_5s",
    "p95_latency_5s",
    "p99_latency_5s",
]


# ==================================================
# SYSTEM CAPACITY FEATURES
# ==================================================

CAPACITY_FEATURES = [
    "instance_count",
]


# ==================================================
# EXPERIMENTAL WORKLOAD FEATURES
# ==================================================

WORKLOAD_FEATURES = [
    "traffic_pattern",
    "workload_type",
]


# ==================================================
# EXCLUDED FEATURES
# ==================================================

EXCLUDED_FEATURES = [
    "concurrent_users",
]


# ==================================================
# ORIGINAL FEATURE INVENTORY
# ==================================================

ALL_FEATURES = list(dict.fromkeys(

    REQUEST_FEATURES

    + SYSTEM_STATE_FEATURES

    + HISTORICAL_FEATURES

    + CAPACITY_FEATURES

    + WORKLOAD_FEATURES

    + EXCLUDED_FEATURES

))


# ==================================================
# REVISED OFFLINE TRAINING INVENTORY
# ==================================================

TRAINING_FEATURES = [

    feature

    for feature in ALL_FEATURES

    if feature not in EXCLUDED_FEATURES

]


# ==================================================
# FEATURE INVENTORY VALIDATION
# ==================================================

if set(ALL_FEATURES) != set(FEATURE_AUDIT):

    raise ValueError(

        "Feature inventory and availability "
        "audit do not match."

    )


audit_excluded = {

    feature

    for feature, information
    in FEATURE_AUDIT.items()

    if information["status"] == "excluded"

}


if set(EXCLUDED_FEATURES) != audit_excluded:

    raise ValueError(

        "Excluded features do not match "
        "the availability audit."

    )


assert_offline_features(

    TRAINING_FEATURES,

    allow_experimental=True,

)


# ==================================================
# FEATURE SET GENERATION
# ==================================================

def get_feature_sets(system):

    if system not in SYSTEMS:

        raise ValueError(
            f"Unknown system: {system}"
        )


    request_features = REQUEST_FEATURES.copy()

    state_features = SYSTEM_STATE_FEATURES.copy()


    # System A has a fixed instance count.
    # System B has a dynamic instance count.

    if system == "system_b":

        state_features += CAPACITY_FEATURES


    # Request-only baseline.

    f1 = request_features


    # Request context and current system state.

    f2 = (

        f1

        + state_features

    )


    # Add historical performance.

    f3 = (

        f2

        + HISTORICAL_FEATURES

    )


    # Add experimental workload labels.

    f4 = (

        f3

        + WORKLOAD_FEATURES

    )


    feature_sets = {

        "F1_v2": f1,

        "F2_v2": f2,

        "F3_v2": f3,

        "F4_v2": f4,

    }


    # Prevent excluded features and accidental
    # experimental labels from entering models.

    for name, features in feature_sets.items():

        assert_offline_features(

            features,

            allow_experimental=(
                name == "F4_v2"
            ),

        )


    return feature_sets


# ==================================================
# ROUTING INVESTIGATION CANDIDATES
# ==================================================

DEPLOYMENT_CANDIDATE_SETS = [
    "F2_v2",
    "F3_v2",
]

# These are offline investigation candidates.
# They are not approved deployment models.


# ==================================================
# INITIAL PHASE 2 TRAINING SIZE
# ==================================================

MAX_TRAIN_ROWS = 100_000

MAX_VALIDATION_ROWS = 30_000

IMPORTANCE_ROWS = 10_000


# ==================================================
# SAMPLE SIZE EXPERIMENTS
# ==================================================

SAMPLE_SIZES = [
    50_000,
    100_000,
    200_000,
    400_000,
]


# ==================================================
# HYPERPARAMETER TUNING
# ==================================================

TUNING_TRIALS = 8

TUNING_MODELS = [
    "random_forest",
    "xgboost",
]


# ==================================================
# INFERENCE BENCHMARK
# ==================================================

INFERENCE_WARMUP = 30

INFERENCE_REPEATS = 300

CANDIDATE_INSTANCE_COUNTS = [
    1,
    2,
    3,
    4,
    5,
]


# # Reuse the original project configuration.
# from request_ml_config import (
#     ML_ROOT,
#     DATA_ROOT,
#     SPLIT_ROOT,
#     SYSTEMS,
#     METHODS,
#     TARGET_COLUMN,
#     RANDOM_STATE,
#     BATCH_SIZE,
#     CATEGORICAL_FEATURES,
# )


# # ==================================================
# # PHASE 1 PATHS
# # ==================================================

# PHASE1_MODEL_ROOT = (
#     ML_ROOT
#     / "models"
#     / "request_level"
# )

# PHASE1_REPORT_ROOT = (
#     ML_ROOT
#     / "reports"
#     / "ml"
#     / "request_level"
# )


# # ==================================================
# # PHASE 2 PATHS
# # ==================================================

# MODEL_ROOT = (
#     ML_ROOT
#     / "models"
#     / "request_level_phase2"
# )

# REPORT_ROOT = (
#     ML_ROOT
#     / "reports"
#     / "ml"
#     / "request_level_phase2"
# )

# FINAL_MODEL_ROOT = (
#     ML_ROOT
#     / "models"
#     / "request_level_final"
# )


# # ==================================================
# # REQUEST CONTEXT FEATURES
# # ==================================================

# REQUEST_FEATURES = [
#     "endpoint_id",
#     "http_method",
#     "complexity_score",
#     "db_query_count",
#     "payload_size_kb",
# ]


# # ==================================================
# # DYNAMIC SYSTEM STATE FEATURES
# # ==================================================

# SYSTEM_STATE_FEATURES = [
#     "cpu_utilization_pct",
#     "memory_usage_mb",
#     "active_connections",
#     "event_loop_lag_ms",
#     "rolling_avg_cpu_5s",
#     "req_per_sec",
# ]


# # ==================================================
# # HISTORICAL PERFORMANCE FEATURES
# # ==================================================

# HISTORICAL_FEATURES = [
#     "rolling_avg_latency_5s",
#     "p95_latency_5s",
#     "p99_latency_5s",
# ]


# # ==================================================
# # EXPERIMENTAL WORKLOAD FEATURES
# # ==================================================

# WORKLOAD_FEATURES = [
#     "concurrent_users",
#     "traffic_pattern",
#     "workload_type",
# ]


# # ==================================================
# # ALL POSSIBLE FEATURES
# # ==================================================

# ALL_FEATURES = list(dict.fromkeys(
#     REQUEST_FEATURES
#     + SYSTEM_STATE_FEATURES
#     + HISTORICAL_FEATURES
#     + WORKLOAD_FEATURES
#     + ["instance_count"]
# ))


# # ==================================================
# # FEATURE SET GENERATION
# # ==================================================

# def get_feature_sets(system):

#     if system not in SYSTEMS:
#         raise ValueError(
#             f"Unknown system: {system}"
#         )

#     request_features = REQUEST_FEATURES.copy()

#     state_features = (
#         SYSTEM_STATE_FEATURES.copy()
#     )

#     # System B has a dynamic instance count.
#     if system == "system_b":
#         state_features.append(
#             "instance_count"
#         )

#     f1 = request_features

#     f2 = (
#         f1
#         + state_features
#     )

#     f3 = (
#         f2
#         + HISTORICAL_FEATURES
#     )

#     f4 = (
#         f3
#         + WORKLOAD_FEATURES
#     )

#     return {
#         "F1_v2": f1,
#         "F2_v2": f2,
#         "F3_v2": f3,
#         "F4_v2": f4,
#     }


# # ==================================================
# # FEATURE SETS ELIGIBLE FOR ROUTING INVESTIGATION
# # ==================================================

# DEPLOYMENT_CANDIDATE_SETS = [
#     "F2_v2",
#     "F3_v2",
# ]

# # F1 is a request-only baseline.
# # F4 includes experimental workload information.


# # ==================================================
# # INITIAL PHASE 2 TRAINING SIZE
# # ==================================================

# MAX_TRAIN_ROWS = 100_000

# MAX_VALIDATION_ROWS = 30_000

# IMPORTANCE_ROWS = 10_000


# # ==================================================
# # SAMPLE SIZE EXPERIMENTS
# # ==================================================

# SAMPLE_SIZES = [
#     50_000,
#     100_000,
#     200_000,
#     400_000,
# ]


# # ==================================================
# # HYPERPARAMETER TUNING
# # ==================================================

# TUNING_TRIALS = 8

# TUNING_MODELS = [
#     "random_forest",
#     "xgboost",
# ]


# # ==================================================
# # INFERENCE BENCHMARK
# # ==================================================

# INFERENCE_WARMUP = 30

# INFERENCE_REPEATS = 300

# CANDIDATE_INSTANCE_COUNTS = [
#     1,
#     2,
#     3,
#     4,
#     5,
# ]
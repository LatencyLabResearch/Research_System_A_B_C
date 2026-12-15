
import argparse
import ast
import gc
import hashlib
import json
import math
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.exceptions import (
    InconsistentVersionWarning,
)

from sklearn.utils.validation import (
    check_is_fitted,
)

from request_ml_training_config import (
    TARGET_COLUMN,
    SAMPLING_SEED,
    get_feature_sets,
)

from request_training_data_loader import (
    count_rows,
)

from request_ml_utils_v2 import (
    evaluate_full_split,
)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ML_ROOT = Path(__file__).resolve().parents[1]

OPT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_optimization"
)

SELECTION_ROOT = (
    OPT_ROOT / "tuning_selection"
)

OUTPUT_ROOT = (
    OPT_ROOT / "pre_tuning_verification"
)

SELECTED_PATH = (
    SELECTION_ROOT
    / "selected_tuning_candidates.csv"
)

POOL_PATH = (
    SELECTION_ROOT
    / "global_candidate_pool.csv"
)

SUMMARY_PATH = (
    SELECTION_ROOT
    / "tuning_selection_summary.json"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SYSTEMS = [
    "system_a",
    "system_b",
    "combined_ab",
]

METHODS = [
    "within_experiment",
    "unseen_experiments",
]

ALGORITHMS = [
    "random_forest",
    "xgboost",
]

FAMILIES = [
    "F2_v2",
    "F3_v2",
]

EXPECTED_TRAIN = {
    "AW": 652252,
    "AU": 935688,
    "BW": 640396,
    "BU": 1001609,
    "CW": 1292648,
    "CU": 1937297,
}

EXPECTED_VALIDATION = {
    "AW": 330399,
    "AU": 161744,
    "BW": 374876,
    "BU": 183629,
    "CW": 705275,
    "CU": 345373,
}

EXPECTED_CANDIDATES = 12

VERIFICATION_VERSION = 1

# Numerical tolerances for reproducing
# previously saved validation metrics.

ERROR_ABSOLUTE_TOLERANCE = 0.0001

R2_ABSOLUTE_TOLERANCE = 0.00000001

RELATIVE_TOLERANCE = 0.00000001

# Proposed research screening thresholds.
#
# These compare combined models against
# corresponding separate models.

MAX_SUBGROUP_MAE_INCREASE_PCT = 1.0

MAX_SUBGROUP_RMSE_INCREASE_PCT = 3.0

MAX_SUBGROUP_HIGH_MAE_INCREASE_PCT = 3.0

METRIC_COLUMNS = [
    "mae",
    "rmse",
    "r2",
    "high_latency_mae",
]

GROUP_COLUMNS = [
    "system",
    "method",
    "model_name",
]

IDENTITY_COLUMNS = [
    "system",
    "method",
    "feature_set",
    "model_name",
    "variant",
    "training_rows",
]


# ============================================================
# 3. COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description=(
        "Verify selected tuning candidates "
        "using full validation data."
    )
)

parser.add_argument(
    "--system",
    choices=SYSTEMS,
)

parser.add_argument(
    "--method",
    choices=METHODS,
)

parser.add_argument(
    "--model",
    choices=ALGORITHMS,
)

args = parser.parse_args()


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def configuration(system, method):

    return {
        "system_a": "A",
        "system_b": "B",
        "combined_ab": "C",
    }[system] + {
        "within_experiment": "W",
        "unseen_experiments": "U",
    }[method]


def as_bool(value):

    text = str(value).strip().lower()

    require(
        text in {"true", "false"},
        f"Invalid Boolean: {value!r}",
    )

    return text == "true"


def parse_features(value):

    if isinstance(value, str):

        try:

            value = json.loads(value)

        except json.JSONDecodeError:

            value = ast.literal_eval(value)

    require(
        isinstance(value, list),
        "Features must be a list",
    )

    require(
        len(value) > 0,
        "Empty feature list",
    )

    require(
        all(
            isinstance(feature, str)
            and bool(feature.strip())

            for feature in value
        ),
        "Invalid feature names",
    )

    require(
        len(value) == len(set(value)),
        "Duplicate features",
    )

    return value


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def read_json(path):

    require(
        path.is_file(),
        f"Missing JSON file: {path}",
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def resolve_model_path(value):

    path = Path(
        str(value).replace("\\", "/")
    )

    require(
        not path.is_absolute(),
        f"Expected relative path: {value}",
    )

    resolved = (
        ML_ROOT / path
    ).resolve()

    require(
        resolved.is_relative_to(ML_ROOT),
        f"Path outside ML root: {value}",
    )

    return resolved


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(key): json_safe(item)

            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(item)

            for item in value
        ]

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, float):

        if not math.isfinite(value):

            return None

    if isinstance(value, Path):

        return value.as_posix()

    return value


def write_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            json_safe(data),
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def write_csv(path, frame):

    temporary = path.with_suffix(".csv.tmp")

    frame.to_csv(
        temporary,
        index=False,
    )

    temporary.replace(path)


def metric_matches(metric, expected, actual):

    expected = float(expected)

    actual = float(actual)

    if not (
        math.isfinite(expected)
        and math.isfinite(actual)
    ):

        return False

    absolute_tolerance = (
        R2_ABSOLUTE_TOLERANCE

        if metric == "r2"

        else ERROR_ABSOLUTE_TOLERANCE
    )

    return math.isclose(
        expected,
        actual,
        rel_tol=RELATIVE_TOLERANCE,
        abs_tol=absolute_tolerance,
    )


def percentage_change(actual, reference):

    actual = float(actual)

    reference = float(reference)

    if reference == 0:

        return (
            0.0
            if actual == 0
            else None
        )

    return (
        (actual - reference)
        / reference
        * 100
    )


def candidate_label(row):

    return (
        f"{row['configuration']} | "
        f"{row['feature_set']} | "
        f"{row['model_name']} | "
        f"{row['variant']} | "
        f"{row['training_rows']}"
    )


# ============================================================
# 5. VERIFY FILE 63 OUTPUT
# ============================================================

print("=" * 75)

print("PRE-TUNING MODEL VERIFICATION")

print("=" * 75)

summary = read_json(
    SUMMARY_PATH
)

require(
    summary["selection_version"] == 2,
    "Unexpected selection version",
)

require(
    summary["unique_candidate_count"] == 228,
    "Expected 228 unique candidates",
)

require(
    summary["selected_tuning_candidates"] == 12,
    "Expected 12 selected candidates",
)

require(
    summary["selected_random_forest"] == 6,
    "Expected 6 Random Forest candidates",
)

require(
    summary["selected_xgboost"] == 6,
    "Expected 6 XGBoost candidates",
)

require(
    summary["test_data_used"] is False,
    "Unexpected test-data usage",
)

require(
    summary["selected_model_checksums_generated"]
    is True,
    "Model checksums are missing",
)

require(
    SAMPLING_SEED == 42,
    "Unexpected sampling seed",
)


# Verify that the reports used by File 63
# have not changed since candidate selection.

for relative_path, expected_checksum in (
    summary["input_signature"].items()
):

    path = resolve_model_path(
        relative_path
    )

    require(
        path.is_file(),
        f"Missing original input: {path}",
    )

    require(
        sha256_file(path) == expected_checksum,
        f"Original report changed: {path}",
    )

print("Original File 63 input reports verified.")


# ============================================================
# 6. LOAD SELECTED CANDIDATES
# ============================================================

selected = pd.read_csv(
    SELECTED_PATH
)

pool = pd.read_csv(
    POOL_PATH
)

require(
    len(selected) == EXPECTED_CANDIDATES,
    "Incorrect selected candidate count",
)

require(
    len(pool) == 228,
    "Incorrect global candidate pool count",
)

require(
    not selected.duplicated(
        GROUP_COLUMNS
    ).any(),
    "Duplicate selected tuning groups",
)

require(
    not pool.duplicated(
        IDENTITY_COLUMNS
    ).any(),
    "Duplicate global candidate identities",
)

expected_groups = {
    (system, method, algorithm)

    for system in SYSTEMS

    for method in METHODS

    for algorithm in ALGORITHMS
}

actual_groups = set(
    selected[GROUP_COLUMNS].itertuples(
        index=False,
        name=None,
    )
)

require(
    actual_groups == expected_groups,
    "Selected tuning groups are incomplete",
)


# Verify that every selected candidate
# exists in the original candidate pool.

for row in selected.to_dict("records"):

    matching = pool.copy()

    for column in IDENTITY_COLUMNS:

        matching = matching.loc[
            matching[column].eq(
                row[column]
            )
        ]

    require(
        len(matching) == 1,
        "Selected candidate missing from pool: "
        + candidate_label(row),
    )

    original = matching.iloc[0]

    require(
        parse_features(original["features"])
        == parse_features(row["features"]),
        "Selected candidate features changed",
    )

    require(
        resolve_model_path(
            original["model_relative_path"]
        )
        == resolve_model_path(
            row["model_relative_path"]
        ),
        "Selected model path changed",
    )

    for metric in METRIC_COLUMNS:

        require(
            metric_matches(
                metric,
                original[metric],
                row[metric],
            ),
            f"Selected metric changed: {metric}",
        )


INPUT_SIGNATURE = {
    "selected_candidates_sha256": (
        sha256_file(SELECTED_PATH)
    ),

    "candidate_pool_sha256": (
        sha256_file(POOL_PATH)
    ),

    "selection_summary_sha256": (
        sha256_file(SUMMARY_PATH)
    ),
}

print("All 12 selected candidate identities verified.")


# ============================================================
# 7. VERIFY DATASET COUNTS
# ============================================================

print("\nVerifying training and validation counts...")

for system in SYSTEMS:

    for method in METHODS:

        config = configuration(
            system,
            method,
        )

        train_rows = count_rows(
            system,
            method,
            "train",
        )

        validation_rows = count_rows(
            system,
            method,
            "validation",
        )

        require(
            train_rows == EXPECTED_TRAIN[config],
            f"Training count mismatch: {config}",
        )

        require(
            validation_rows
            == EXPECTED_VALIDATION[config],
            f"Validation count mismatch: {config}",
        )

        print(
            config,
            "| Train:",
            train_rows,
            "| Validation:",
            validation_rows,
        )


# ============================================================
# 8. FEATURE VERIFICATION
# ============================================================

def verify_features(row, features):

    system = row["system"]

    method = row["method"]

    family = row["feature_set"]

    require(
        family in FAMILIES,
        "Unsupported feature family",
    )

    base_features = list(
        get_feature_sets(system)[family]
    )

    require(
        set(features).issubset(base_features),
        "Unexpected feature detected",
    )

    require(
        features == [
            feature

            for feature in base_features

            if feature in features
        ],
        "Incorrect feature order",
    )

    require(
        len(features)
        == int(row["feature_count"]),
        "Feature count mismatch",
    )

    require(
        TARGET_COLUMN not in features,
        "Target leakage detected",
    )

    require(
        "active_connections" in features,
        "Protected connection feature missing",
    )

    require(
        bool(
            set(features)
            & {
                "cpu_utilization_pct",
                "rolling_avg_cpu_5s",
            }
        ),
        "All CPU features removed",
    )

    if (
        family == "F3_v2"
        and method == "unseen_experiments"
    ):

        require(
            bool(
                set(features)
                & {
                    "rolling_avg_latency_5s",
                    "p95_latency_5s",
                    "p99_latency_5s",
                }
            ),
            "Historical latency features missing",
        )

    forbidden_features = {
        TARGET_COLUMN,
        "request_id",
        "status_code",
        "estimated_completion_time",
        "is_successful",
        "source_experiment",
        "concurrent_users",
        "traffic_pattern",
        "workload_type",
    }

    require(
        not (
            set(features)
            & forbidden_features
        ),
        "Forbidden or unapproved feature detected",
    )


# ============================================================
# 9. VALIDATION METRIC VERIFICATION
# ============================================================

def validate_metrics(metrics, expected_rows):

    require(
        int(metrics["evaluation_rows"])
        == expected_rows,
        "Incorrect validation row count",
    )

    for metric in METRIC_COLUMNS:

        value = float(
            metrics[metric]
        )

        require(
            math.isfinite(value),
            f"Non-finite metric: {metric}",
        )

        if metric != "r2":

            require(
                value >= 0,
                f"Negative error metric: {metric}",
            )

    require(
        float(metrics["r2"]) <= 1.00000001,
        "Invalid R2 value",
    )

    if "underprediction_rate" in metrics:

        require(
            math.isfinite(
                float(metrics["underprediction_rate"])
            ),
            "Invalid underprediction rate",
        )


def verify_reproduced_metrics(
    expected,
    actual,
):

    comparisons = {}

    for metric in METRIC_COLUMNS:

        expected_value = float(
            expected[metric]
        )

        actual_value = float(
            actual[metric]
        )

        passed = metric_matches(
            metric,
            expected_value,
            actual_value,
        )

        comparisons[metric] = {
            "expected": expected_value,

            "actual": actual_value,

            "difference": (
                actual_value
                - expected_value
            ),

            "absolute_difference": abs(
                actual_value
                - expected_value
            ),

            "verified": passed,
        }

        require(
            passed,
            f"Metric reproduction failed: {metric}; "
            f"expected={expected_value}; "
            f"actual={actual_value}",
        )

    return comparisons


# ============================================================
# 10. VERIFY COMBINED MODEL SUBGROUPS
# ============================================================

def evaluate_combined_subgroups(
    pipeline,
    row,
    features,
    overall,
):

    method = row["method"]

    subgroup_results = {}

    for evaluation_system in [
        "system_a",
        "system_b",
    ]:

        config = configuration(
            evaluation_system,
            method,
        )

        print(
            "Evaluating subgroup:",
            evaluation_system,
        )

        metrics = evaluate_full_split(
            pipeline,
            evaluation_system,
            method,
            "validation",
            features,
        )

        validate_metrics(
            metrics,
            EXPECTED_VALIDATION[config],
        )

        subgroup_results[
            evaluation_system
        ] = metrics

        # Reproduce saved subgroup metrics
        # if File 63 contains them.

        for metric in [
            "mae",
            "rmse",
            "high_latency_mae",
        ]:

            key = (
                f"{evaluation_system}_{metric}"
            )

            saved = row.get(key)

            if (
                saved is not None
                and pd.notna(saved)
            ):

                require(
                    metric_matches(
                        metric,
                        saved,
                        metrics[metric],
                    ),
                    f"Subgroup metric mismatch: {key}",
                )

    a = subgroup_results[
        "system_a"
    ]

    b = subgroup_results[
        "system_b"
    ]

    n_a = int(
        a["evaluation_rows"]
    )

    n_b = int(
        b["evaluation_rows"]
    )

    total = n_a + n_b

    require(
        total
        == int(overall["evaluation_rows"]),
        "Combined subgroup row coverage mismatch",
    )

    weighted_mae = (
        a["mae"] * n_a
        + b["mae"] * n_b
    ) / total

    weighted_rmse = math.sqrt(
        (
            a["rmse"] ** 2 * n_a
            + b["rmse"] ** 2 * n_b
        ) / total
    )

    require(
        math.isclose(
            weighted_mae,
            overall["mae"],
            rel_tol=1e-6,
            abs_tol=1e-5,
        ),
        "Combined weighted MAE mismatch",
    )

    require(
        math.isclose(
            weighted_rmse,
            overall["rmse"],
            rel_tol=1e-6,
            abs_tol=1e-5,
        ),
        "Combined weighted RMSE mismatch",
    )

    return {
        "system_a": a,

        "system_b": b,

        "weighted_mae": weighted_mae,

        "weighted_rmse": weighted_rmse,

        "combined_row_coverage_verified": True,

        "weighted_mae_verified": True,

        "weighted_rmse_verified": True,
    }


# ============================================================
# 11. VERIFY A SINGLE MODEL
# ============================================================

def verify_candidate(row):

    label = candidate_label(
        row
    )

    print("\n" + "=" * 75)

    print("VERIFYING:", label)

    print("=" * 75)

    system = row["system"]

    method = row["method"]

    config = configuration(
        system,
        method,
    )

    features = parse_features(
        row["features"]
    )

    verify_features(
        row,
        features,
    )

    require(
        not as_bool(row["test_data_used"]),
        "Unexpected test-data usage",
    )

    require(
        row["validation_mode"] == "full",
        "Unexpected validation mode",
    )

    require(
        int(row["sampling_seed"])
        == SAMPLING_SEED,
        "Sampling seed mismatch",
    )

    model_path = resolve_model_path(
        row["model_relative_path"]
    )

    require(
        model_path.is_file(),
        f"Missing model: {model_path}",
    )

    require(
        model_path.stat().st_size > 0,
        f"Empty model: {model_path}",
    )

    checksum = sha256_file(
        model_path
    )

    require(
        checksum == row["model_sha256"],
        "Selected model checksum mismatch",
    )

    print("Model checksum verified.")

    metadata_path = (
        model_path.parent
        / "metadata.json"
    )

    metadata = read_json(
        metadata_path
    )

    metadata_checksum = sha256_file(
        metadata_path
    )

    if metadata.get("model_sha256"):

        require(
            metadata["model_sha256"]
            == checksum,
            "Original model checksum mismatch",
        )

    for column in [
        "system",
        "method",
        "feature_set",
        "model_name",
    ]:

        require(
            metadata[column] == row[column],
            f"Metadata identity mismatch: {column}",
        )

    require(
        parse_features(metadata["features"])
        == features,
        "Metadata feature mismatch",
    )

    require(
        int(metadata["training_rows"])
        == int(row["training_rows"]),
        "Metadata training count mismatch",
    )

    require(
        int(metadata["sampling_seed"])
        == SAMPLING_SEED,
        "Metadata sampling seed mismatch",
    )

    require(
        metadata["validation_mode"] == "full",
        "Metadata validation mode mismatch",
    )

    require(
        metadata.get("test_data_used", False)
        is False,
        "Metadata indicates test-data usage",
    )

    if "variant" in metadata:

        require(
            metadata["variant"] == row["variant"],
            "Metadata variant mismatch",
        )

    if "joint_variant" in metadata:

        require(
            metadata["joint_variant"]
            == row["variant"],
            "Metadata joint variant mismatch",
        )

    for metric in METRIC_COLUMNS:

        require(
            metric_matches(
                metric,
                row[metric],
                metadata[metric],
            ),
            f"Metadata metric mismatch: {metric}",
        )

    training_rows = int(
        row["training_rows"]
    )

    require(
        0 < training_rows
        <= EXPECTED_TRAIN[config],
        "Invalid selected training size",
    )

    if str(row["training_mode"]) == "full":

        require(
            training_rows
            == EXPECTED_TRAIN[config],
            "Full training count mismatch",
        )

    else:

        require(
            int(row["training_mode"])
            == training_rows,
            "Sample training count mismatch",
        )

    print("Model metadata verified.")

    pipeline = None

    try:

        # Load only your own verified model artifacts.

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                InconsistentVersionWarning,
            )

            pipeline = joblib.load(
                model_path
            )

        require(
            hasattr(pipeline, "predict"),
            "Model has no predict method",
        )

        require(
            hasattr(pipeline, "steps"),
            "Expected a fitted sklearn pipeline",
        )

        check_is_fitted(
            pipeline
        )

        print("Model loaded successfully.")

        # Verify the actual pipeline input schema.

        require(
            hasattr(
                pipeline,
                "feature_names_in_",
            ),
            "Pipeline feature schema unavailable",
        )

        pipeline_features = list(
            pipeline.feature_names_in_
        )

        require(
            pipeline_features == features,
            "Actual pipeline feature order mismatch",
        )

        print("Actual pipeline feature order verified.")

        estimator = (
            pipeline.steps[-1][1]
        )

        estimator_class = (
            estimator.__class__.__name__
        )

        expected_class = {
            "random_forest": (
                "RandomForestRegressor"
            ),

            "xgboost": (
                "XGBRegressor"
            ),
        }[row["model_name"]]

        require(
            estimator_class == expected_class,
            "Actual estimator type mismatch",
        )

        parameters = estimator.get_params(
            deep=False
        )

        if "random_state" in parameters:

            require(
                parameters["random_state"]
                == SAMPLING_SEED,
                "Estimator random state mismatch",
            )

        print("Estimator verified:", estimator_class)

        # Evaluate using full validation data.

        print("Executing full validation evaluation...")

        metrics = evaluate_full_split(
            pipeline,
            system,
            method,
            "validation",
            features,
        )

        validate_metrics(
            metrics,
            EXPECTED_VALIDATION[config],
        )

        comparisons = (
            verify_reproduced_metrics(
                row,
                metrics,
            )
        )

        print("Validation metrics reproduced.")

        print(
            "MAE:",
            round(metrics["mae"], 6),
        )

        print(
            "RMSE:",
            round(metrics["rmse"], 6),
        )

        print(
            "R2:",
            round(metrics["r2"], 8),
        )

        subgroup_results = None

        if system == "combined_ab":

            subgroup_results = (
                evaluate_combined_subgroups(
                    pipeline,
                    row,
                    features,
                    metrics,
                )
            )

            print(
                "System A subgroup MAE:",
                subgroup_results[
                    "system_a"
                ]["mae"],
            )

            print(
                "System B subgroup MAE:",
                subgroup_results[
                    "system_b"
                ]["mae"],
            )

            print("Combined subgroup checks passed.")

        result = {
            "verification_version": (
                VERIFICATION_VERSION
            ),

            "input_signature": INPUT_SIGNATURE,

            "system": system,

            "method": method,

            "configuration": config,

            "feature_set": row["feature_set"],

            "model_name": row["model_name"],

            "variant": row["variant"],

            "features": features,

            "feature_count": len(features),

            "training_rows": training_rows,

            "training_mode": row["training_mode"],

            "sampling_seed": SAMPLING_SEED,

            "source_stage": row["source_stage"],

            "model_relative_path": (
                row["model_relative_path"]
            ),

            "model_sha256": checksum,

            "metadata_sha256": metadata_checksum,

            "estimator_class": estimator_class,

            "hyperparameters": parameters,

            "validation_mode": "full",

            "metrics": metrics,

            "metric_comparisons": comparisons,

            "subgroup_results": subgroup_results,

            "model_checksum_verified": True,

            "model_load_verified": True,

            "feature_order_verified": True,

            "estimator_verified": True,

            "validation_metrics_verified": True,

            "technical_verification_passed": True,

            "runtime_feature_availability_verified": False,

            "test_data_used": False,

            "new_model_trained": False,

            "deployment_validated": False,
        }

        print("TECHNICAL VERIFICATION PASSED")

        return result

    finally:

        if pipeline is not None:

            del pipeline

        gc.collect()


# ============================================================
# 12. INDIVIDUAL VERIFICATION REPORT PATH
# ============================================================

def verification_path(row):

    return (
        OUTPUT_ROOT
        / "individual"
        / row["system"]
        / row["method"]
        / row["model_name"]
        / "verification.json"
    )


# ============================================================
# 13. EXECUTE REQUESTED VERIFICATIONS
# ============================================================

requested = selected.copy()

if args.system:

    requested = requested.loc[
        requested["system"].eq(
            args.system
        )
    ]

if args.method:

    requested = requested.loc[
        requested["method"].eq(
            args.method
        )
    ]

if args.model:

    requested = requested.loc[
        requested["model_name"].eq(
            args.model
        )
    ]

require(
    not requested.empty,
    "No matching candidates",
)

print("\nRequested candidates:", len(requested))

failures = []

for index, row in enumerate(
    requested.to_dict("records"),
    start=1,
):

    print(
        f"\nCandidate {index}/{len(requested)}"
    )

    output_path = verification_path(
        row
    )

    # Remove an old verification for this
    # candidate before performing a new one.

    if output_path.exists():

        output_path.unlink()

    try:

        result = verify_candidate(
            row
        )

        write_json(
            output_path,
            result,
        )

    except Exception as error:

        failure = {
            "system": row["system"],

            "method": row["method"],

            "configuration": row["configuration"],

            "model_name": row["model_name"],

            "variant": row["variant"],

            "error_type": type(error).__name__,

            "error": str(error),
        }

        failures.append(
            failure
        )

        print(
            "\nVERIFICATION FAILED:",
            error,
        )

        gc.collect()


# ============================================================
# 14. COLLECT VERIFIED RESULTS
# ============================================================

verified = []

missing = []

for row in selected.to_dict("records"):

    path = verification_path(
        row
    )

    if not path.is_file():

        missing.append(
            candidate_label(row)
        )

        continue

    result = read_json(
        path
    )

    valid = (
        result.get(
            "verification_version"
        ) == VERIFICATION_VERSION

        and result.get(
            "input_signature"
        ) == INPUT_SIGNATURE

        and result.get(
            "model_sha256"
        ) == row["model_sha256"]

        and result.get(
            "technical_verification_passed"
        ) is True

        and result.get(
            "test_data_used"
        ) is False
    )

    if valid:

        model_path = resolve_model_path(
            row["model_relative_path"]
        )

        metadata_path = (
            model_path.parent
            / "metadata.json"
        )

        valid = (
            model_path.is_file()

            and metadata_path.is_file()

            and sha256_file(model_path)
            == result["model_sha256"]

            and sha256_file(metadata_path)
            == result["metadata_sha256"]
        )

    if not valid:

        missing.append(
            candidate_label(row)
        )

        continue

    verified.append(
        result
    )


# ============================================================
# 15. BUILD TECHNICAL VERIFICATION REPORT
# ============================================================

verification_records = []

subgroup_records = []

for result in verified:

    metrics = result["metrics"]

    record = {
        "system": result["system"],

        "method": result["method"],

        "configuration": result["configuration"],

        "feature_set": result["feature_set"],

        "model_name": result["model_name"],

        "variant": result["variant"],

        "feature_count": result["feature_count"],

        "features": json.dumps(
            result["features"]
        ),

        "training_rows": result["training_rows"],

        "training_mode": result["training_mode"],

        "source_stage": result["source_stage"],

        "model_relative_path": (
            result["model_relative_path"]
        ),

        "model_sha256": result["model_sha256"],

        "metadata_sha256": (
            result["metadata_sha256"]
        ),

        "hyperparameters": json.dumps(
            result["hyperparameters"]
        ),

        "evaluation_rows": (
            metrics["evaluation_rows"]
        ),

        "mae": metrics["mae"],

        "rmse": metrics["rmse"],

        "r2": metrics["r2"],

        "high_latency_mae": (
            metrics["high_latency_mae"]
        ),

        "mae_difference": (
            result["metric_comparisons"]
            ["mae"]["difference"]
        ),

        "rmse_difference": (
            result["metric_comparisons"]
            ["rmse"]["difference"]
        ),

        "r2_difference": (
            result["metric_comparisons"]
            ["r2"]["difference"]
        ),

        "technical_verification_passed": True,

        "test_data_used": False,
    }

    verification_records.append(
        record
    )

    if result["subgroup_results"]:

        for evaluation_system in [
            "system_a",
            "system_b",
        ]:

            subgroup = (
                result["subgroup_results"]
                [evaluation_system]
            )

            subgroup_records.append({
                "configuration": (
                    result["configuration"]
                ),

                "method": result["method"],

                "model_name": result["model_name"],

                "feature_set": result["feature_set"],

                "variant": result["variant"],

                "training_rows": (
                    result["training_rows"]
                ),

                "evaluation_system": (
                    evaluation_system
                ),

                "evaluation_rows": (
                    subgroup["evaluation_rows"]
                ),

                "mae": subgroup["mae"],

                "rmse": subgroup["rmse"],

                "r2": subgroup["r2"],

                "high_latency_mae": (
                    subgroup["high_latency_mae"]
                ),

                "weighted_mae_verified": True,

                "weighted_rmse_verified": True,

                "combined_row_coverage_verified": True,
            })


verification_frame = pd.DataFrame(
    verification_records
)

subgroup_frame = pd.DataFrame(
    subgroup_records
)

write_csv(
    OUTPUT_ROOT
    / "verification_results.csv",
    verification_frame,
)

write_csv(
    OUTPUT_ROOT
    / "combined_subgroup_results.csv",
    subgroup_frame,
)


# ============================================================
# 16. COMPARE COMBINED AND SEPARATE MODELS
# ============================================================

verified_lookup = {
    (
        result["system"],
        result["method"],
        result["model_name"],
    ): result

    for result in verified
}

comparison_records = []

for result in verified:

    if result["system"] != "combined_ab":

        continue

    for evaluation_system in [
        "system_a",
        "system_b",
    ]:

        key = (
            evaluation_system,
            result["method"],
            result["model_name"],
        )

        separate = verified_lookup.get(
            key
        )

        if separate is None:

            continue

        combined_metrics = (
            result["subgroup_results"]
            [evaluation_system]
        )

        separate_metrics = (
            separate["metrics"]
        )

        require(
            combined_metrics["evaluation_rows"]
            == separate_metrics["evaluation_rows"],
            "Combined/separate row count mismatch",
        )

        mae_change = percentage_change(
            combined_metrics["mae"],
            separate_metrics["mae"],
        )

        rmse_change = percentage_change(
            combined_metrics["rmse"],
            separate_metrics["rmse"],
        )

        high_change = percentage_change(
            combined_metrics["high_latency_mae"],
            separate_metrics["high_latency_mae"],
        )

        reasons = []

        if (
            mae_change is None

            or mae_change
            > MAX_SUBGROUP_MAE_INCREASE_PCT
        ):

            reasons.append(
                "MAE deterioration exceeds limit"
            )

        if (
            rmse_change is None

            or rmse_change
            > MAX_SUBGROUP_RMSE_INCREASE_PCT
        ):

            reasons.append(
                "RMSE deterioration exceeds limit"
            )

        if (
            high_change is None

            or high_change
            > MAX_SUBGROUP_HIGH_MAE_INCREASE_PCT
        ):

            reasons.append(
                "High-latency MAE exceeds limit"
            )

        comparison_records.append({
            "configuration": result["configuration"],

            "method": result["method"],

            "model_name": result["model_name"],

            "evaluation_system": evaluation_system,

            "evaluation_rows": (
                combined_metrics["evaluation_rows"]
            ),

            "separate_feature_set": (
                separate["feature_set"]
            ),

            "separate_variant": (
                separate["variant"]
            ),

            "separate_training_rows": (
                separate["training_rows"]
            ),

            "combined_feature_set": (
                result["feature_set"]
            ),

            "combined_variant": (
                result["variant"]
            ),

            "combined_training_rows": (
                result["training_rows"]
            ),

            "separate_mae": separate_metrics["mae"],

            "combined_mae": combined_metrics["mae"],

            "mae_change_pct": mae_change,

            "separate_rmse": separate_metrics["rmse"],

            "combined_rmse": combined_metrics["rmse"],

            "rmse_change_pct": rmse_change,

            "separate_high_latency_mae": (
                separate_metrics["high_latency_mae"]
            ),

            "combined_high_latency_mae": (
                combined_metrics["high_latency_mae"]
            ),

            "high_latency_mae_change_pct": (
                high_change
            ),

            "combined_r2": combined_metrics["r2"],

            "separate_r2": separate_metrics["r2"],

            "subgroup_screening_passed": (
                len(reasons) == 0
            ),

            "screening_reasons": (
                "; ".join(reasons)
            ),

            "comparison_type": (
                "selected_combined_vs_selected_separate"
            ),
        })

comparison_frame = pd.DataFrame(
    comparison_records
)

write_csv(
    OUTPUT_ROOT
    / "combined_vs_separate_comparison.csv",
    comparison_frame,
)


# ============================================================
# 17. GENERATE PROVISIONAL TUNING READINESS
# ============================================================

readiness_records = []

for result in verified:

    record = {
        "system": result["system"],

        "method": result["method"],

        "configuration": result["configuration"],

        "model_name": result["model_name"],

        "feature_set": result["feature_set"],

        "variant": result["variant"],

        "features": json.dumps(
            result["features"]
        ),

        "feature_count": result["feature_count"],

        "training_rows": result["training_rows"],

        "training_mode": result["training_mode"],

        "model_relative_path": (
            result["model_relative_path"]
        ),

        "model_sha256": result["model_sha256"],

        "mae": result["metrics"]["mae"],

        "rmse": result["metrics"]["rmse"],

        "r2": result["metrics"]["r2"],

        "high_latency_mae": (
            result["metrics"]["high_latency_mae"]
        ),

        "technical_verification_passed": True,
    }

    if result["system"] != "combined_ab":

        record["subgroup_screening_status"] = (
            "not_applicable"
        )

        record["tuning_status"] = (
            "technically_ready"
        )

    else:

        matching = [
            item

            for item in comparison_records

            if item["configuration"]
            == result["configuration"]

            and item["model_name"]
            == result["model_name"]
        ]

        if len(matching) != 2:

            record["subgroup_screening_status"] = (
                "pending"
            )

            record["tuning_status"] = (
                "pending_subgroup_comparison"
            )

        elif all(
            item["subgroup_screening_passed"]

            for item in matching
        ):

            record["subgroup_screening_status"] = (
                "passed"
            )

            record["tuning_status"] = (
                "technically_ready"
            )

        else:

            record["subgroup_screening_status"] = (
                "review_required"
            )

            record["tuning_status"] = (
                "review_before_tuning"
            )

    # Runtime availability must be established
    # separately during System C development.

    record["deployment_validated"] = False

    readiness_records.append(
        record
    )

readiness_frame = pd.DataFrame(
    readiness_records
)

write_csv(
    OUTPUT_ROOT
    / "tuning_readiness.csv",
    readiness_frame,
)


# ============================================================
# 18. GENERATE VERIFICATION SUMMARY
# ============================================================

all_verified = (
    len(verified) == EXPECTED_CANDIDATES
    and not missing
    and not failures
)

combined_verified = sum(
    result["system"] == "combined_ab"

    for result in verified
)

screening_passed = sum(
    row["subgroup_screening_passed"]

    for row in comparison_records
)

ready_count = sum(
    row["tuning_status"]
    == "technically_ready"

    for row in readiness_records
)

review_count = sum(
    row["tuning_status"]
    == "review_before_tuning"

    for row in readiness_records
)

final_summary = {
    "verification_version": (
        VERIFICATION_VERSION
    ),

    "expected_candidates": (
        EXPECTED_CANDIDATES
    ),

    "requested_candidates": len(requested),

    "technically_verified_candidates": (
        len(verified)
    ),

    "missing_or_unverified_candidates": (
        len(missing)
    ),

    "missing_candidates": missing,

    "current_run_failures": failures,

    "all_technical_verifications_complete": (
        all_verified
    ),

    "expected_combined_candidates": 4,

    "verified_combined_candidates": (
        combined_verified
    ),

    "expected_combined_subgroup_evaluations": 8,

    "completed_combined_subgroup_evaluations": (
        len(subgroup_records)
    ),

    "expected_combined_vs_separate_comparisons": 8,

    "completed_combined_vs_separate_comparisons": (
        len(comparison_records)
    ),

    "subgroup_comparisons_passed": (
        screening_passed
    ),

    "subgroup_comparisons_review_required": (
        len(comparison_records)
        - screening_passed
    ),

    "technically_ready_candidates": (
        ready_count
    ),

    "candidates_requiring_subgroup_review": (
        review_count
    ),

    "screening_thresholds_pct": {
        "mae": (
            MAX_SUBGROUP_MAE_INCREASE_PCT
        ),

        "rmse": (
            MAX_SUBGROUP_RMSE_INCREASE_PCT
        ),

        "high_latency_mae": (
            MAX_SUBGROUP_HIGH_MAE_INCREASE_PCT
        ),
    },

    "metric_tolerances": {
        "error_absolute_tolerance": (
            ERROR_ABSOLUTE_TOLERANCE
        ),

        "r2_absolute_tolerance": (
            R2_ABSOLUTE_TOLERANCE
        ),

        "relative_tolerance": (
            RELATIVE_TOLERANCE
        ),
    },

    "validation_mode": "full",

    "new_models_trained": 0,

    "test_data_used": False,

    "runtime_feature_availability_verified": False,

    "hyperparameter_tuning_completed": False,

    "final_features_selected": False,

    "deployment_validated": False,

    "input_signature": INPUT_SIGNATURE,
}

write_json(
    OUTPUT_ROOT
    / "pre_tuning_verification_summary.json",
    final_summary,
)


# ============================================================
# 19. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 75)

print("PRE-TUNING VERIFICATION SUMMARY")

print("=" * 75)

print(
    json.dumps(
        json_safe(final_summary),
        indent=4,
    )
)

if not verification_frame.empty:

    print("\nTECHNICAL VERIFICATION RESULTS\n")

    print(
        verification_frame[[
            "configuration",
            "model_name",
            "feature_set",
            "variant",
            "training_rows",
            "mae",
            "rmse",
            "r2",
            "technical_verification_passed",
        ]].to_string(index=False)
    )

if not comparison_frame.empty:

    print("\nCOMBINED VS SEPARATE COMPARISON\n")

    print(
        comparison_frame[[
            "configuration",
            "model_name",
            "evaluation_system",
            "separate_mae",
            "combined_mae",
            "mae_change_pct",
            "rmse_change_pct",
            "high_latency_mae_change_pct",
            "subgroup_screening_passed",
        ]].to_string(index=False)
    )

print("\nOutput:", OUTPUT_ROOT)

print("No new models were trained.")

print("Test dataset was not used.")

if failures:

    raise RuntimeError(
        "One or more requested models failed "
        "technical verification. Review the summary."
    )

if all_verified:

    print("\nALL 12 TECHNICAL VERIFICATIONS PASSED")

    if review_count > 0:

        print(
            "Some combined candidates require "
            "subgroup performance review."
        )

    print(
        "Review the generated reports before "
        "starting hyperparameter tuning."
    )

else:

    print(
        "\nPartial verification completed. "
        "Remaining candidates must be verified."
    )

    if (
        args.system is None
        and args.method is None
        and args.model is None
    ):

        raise RuntimeError(
            "Full verification is incomplete"
        )

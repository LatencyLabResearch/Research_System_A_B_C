import argparse
import gc
import json
import math
from pathlib import Path

import pandas as pd

from request_ml_training_config import (
    get_feature_sets,
    TARGET_COLUMN,
    SAMPLING_SEED,
)

from request_training_data_loader import (
    count_rows,
    load_nested_sample,
    load_full_split,
)

from request_ml_utils_v2 import (
    fit_pipeline,
    evaluate_full_split,
    save_model,
)


# =========================================================
# 1. DIRECTORY CONFIGURATION
# =========================================================

ML_ROOT = Path(__file__).resolve().parents[1]

MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level_optimization"
    / "feature_ablation"
)

REPORT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_optimization"
    / "feature_ablation"
)

PROGRESSIVE_REPORT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_progressive"
    / "progressive_training"
)


# =========================================================
# 2. RESEARCH CONFIGURATION
# =========================================================

SYSTEMS = [
    "system_a",
    "system_b",
    "combined_ab",
]

METHODS = [
    "within_experiment",
    "unseen_experiments",
]

FAMILIES = [
    "F2_v2",
    "F3_v2",
]

ALGORITHMS = [
    "random_forest",
    "xgboost",
]

EVALUATION_SYSTEMS = [
    "system_a",
    "system_b",
]

EXPECTED_FEATURE_COUNTS = {

    "system_a": {
        "F2_v2": 11,
        "F3_v2": 14,
    },

    "system_b": {
        "F2_v2": 12,
        "F3_v2": 15,
    },

    "combined_ab": {
        "F2_v2": 12,
        "F3_v2": 15,
    },
}

EXPECTED_VARIANT_COUNTS = {

    "system_a": {
        "F2_v2": 14,
        "F3_v2": 19,
    },

    "system_b": {
        "F2_v2": 15,
        "F3_v2": 20,
    },

    "combined_ab": {
        "F2_v2": 15,
        "F3_v2": 20,
    },
}

ABLATION_VERSION = 2

# Reproducibility tolerance for comparing A00
# with the corresponding progressive model.
#
# This is NOT a feature selection threshold.

REFERENCE_MAE_TOLERANCE_MS = 0.1


# =========================================================
# 3. FEATURE ABLATION VARIANTS
# =========================================================

REMOVALS = {

    # -----------------------------------------------------
    # Original reference feature family
    # -----------------------------------------------------

    "A00": [],

    # -----------------------------------------------------
    # Individual request information
    # -----------------------------------------------------

    "A01": [
        "http_method",
    ],

    "A02": [
        "complexity_score",
    ],

    "A03": [
        "db_query_count",
    ],

    "A04": [
        "payload_size_kb",
    ],

    # -----------------------------------------------------
    # Grouped request metadata removal
    # -----------------------------------------------------

    "A05": [
        "http_method",
        "complexity_score",
        "db_query_count",
    ],

    "A06": [
        "endpoint_id",
    ],

    # -----------------------------------------------------
    # Historical latency information
    # -----------------------------------------------------

    "A07": [
        "p99_latency_5s",
    ],

    "A08": [
        "p95_latency_5s",
    ],

    "A09": [
        "p95_latency_5s",
        "p99_latency_5s",
    ],

    # Remove all historical latency information.

    "A10": [
        "rolling_avg_latency_5s",
        "p95_latency_5s",
        "p99_latency_5s",
    ],

    # -----------------------------------------------------
    # CPU information
    # -----------------------------------------------------

    "A11": [
        "cpu_utilization_pct",
    ],

    "A12": [
        "rolling_avg_cpu_5s",
    ],

    # Remove both CPU features.

    "A13": [
        "cpu_utilization_pct",
        "rolling_avg_cpu_5s",
    ],

    # -----------------------------------------------------
    # Runtime information
    # -----------------------------------------------------

    "A14": [
        "event_loop_lag_ms",
    ],

    # -----------------------------------------------------
    # Traffic information
    # -----------------------------------------------------

    "A15": [
        "req_per_sec",
    ],

    # -----------------------------------------------------
    # Connection information
    # -----------------------------------------------------

    "A16": [
        "active_connections",
    ],

    # -----------------------------------------------------
    # Memory information
    # -----------------------------------------------------

    "A17": [
        "memory_usage_mb",
    ],

    # -----------------------------------------------------
    # Infrastructure capacity
    # -----------------------------------------------------

    "A18": [
        "instance_count",
    ],

    # -----------------------------------------------------
    # Individual rolling latency removal
    # -----------------------------------------------------

    "A19": [
        "rolling_avg_latency_5s",
    ],
}


# =========================================================
# 4. ABLATION DESCRIPTIONS
# =========================================================

DESCRIPTIONS = {

    "A00": "Original reference feature family",

    "A01": "Remove HTTP method",

    "A02": "Remove complexity score",

    "A03": "Remove expected database query count",

    "A04": "Remove payload size",

    "A05": "Remove related request metadata group",

    "A06": "Remove endpoint ID",

    "A07": "Remove P99 historical latency",

    "A08": "Remove P95 historical latency",

    "A09": "Remove both latency percentiles",

    "A10": "Remove all historical latency features",

    "A11": "Remove current CPU utilisation",

    "A12": "Remove rolling average CPU",

    "A13": "Remove both CPU features",

    "A14": "Remove event loop lag",

    "A15": "Remove request rate",

    "A16": "Remove active connections",

    "A17": "Remove memory usage",

    "A18": "Remove instance count",

    "A19": "Remove rolling average latency",
}


# =========================================================
# 5. COMMAND-LINE ARGUMENTS
# =========================================================

def parse_arguments():

    parser = argparse.ArgumentParser(

        description=(
            "Feature ablation for individual and "
            "combined request-level latency "
            "prediction models"
        )
    )

    parser.add_argument(
        "--system",
        required=True,
        choices=SYSTEMS,
    )

    parser.add_argument(
        "--method",
        required=True,
        choices=METHODS,
    )

    parser.add_argument(
        "--family",
        required=True,
        choices=FAMILIES,
    )

    parser.add_argument(
        "--model",
        required=True,
        choices=ALGORITHMS,
    )

    parser.add_argument(
        "--size",
        required=True,
        help="Training row count or 'full'",
    )

    parser.add_argument(
        "--allow-full",
        action="store_true",
        help="Explicitly permit full-data training",
    )

    parser.add_argument(
        "--variant",
        nargs="+",
        choices=list(REMOVALS),
        help=(
            "Run selected ablation variants. "
            "A00 is automatically included."
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain requested completed variants",
    )

    return parser.parse_args()


# =========================================================
# 6. JSON AND CSV SAVING UTILITIES
# =========================================================

def make_json_safe(value):

    if isinstance(value, dict):

        return {
            key: make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_safe(item)
            for item in value
        ]

    if hasattr(value, "item"):

        return make_json_safe(value.item())

    if isinstance(value, float):

        if not math.isfinite(value):

            return None

    return value


def write_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        ".json.tmp"
    )

    temporary_path.write_text(

        json.dumps(
            make_json_safe(data),
            indent=4,
            allow_nan=False,
        ),

        encoding="utf-8",
    )

    temporary_path.replace(path)


def write_csv(path, dataframe):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        ".csv.tmp"
    )

    dataframe.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(path)


# =========================================================
# 7. IDENTIFY APPLICABLE VARIANTS
# =========================================================

def get_applicable_variants(
    base_features,
    selected_variants=None,
):

    requested_variants = (

        list(selected_variants)

        if selected_variants

        else list(REMOVALS)
    )

    # Always include the reference model.

    if "A00" not in requested_variants:

        requested_variants.insert(
            0,
            "A00",
        )

    # Remove duplicate variant IDs.

    requested_variants = list(
        dict.fromkeys(requested_variants)
    )

    # Ensure A00 executes first.

    requested_variants = [

        "A00",

        *[
            variant
            for variant in requested_variants
            if variant != "A00"
        ],
    ]

    applicable = []

    skipped = []

    for variant in requested_variants:

        removed_features = REMOVALS[variant]

        missing_features = [

            feature

            for feature in removed_features

            if feature not in base_features
        ]

        # Skip variants that remove features
        # not present in the reference family.

        if missing_features:

            skipped.append({

                "variant": variant,

                "reason": (
                    "Features are not present "
                    "in the reference family"
                ),

                "missing_features":
                    missing_features,
            })

            continue

        remaining_features = [

            feature

            for feature in base_features

            if feature not in removed_features
        ]

        if not remaining_features:

            raise ValueError(
                f"Variant {variant} produces "
                f"an empty feature set"
            )

        applicable.append(variant)

    return applicable, skipped


# =========================================================
# 8. LOAD TRAINING DATA
# =========================================================

def load_training_data(
    args,
    base_features,
    total_rows,
):

    if args.size == "full":

        if not args.allow_full:

            raise RuntimeError(

                "Full-data training requires "
                "--allow-full. Check available "
                "RAM before continuing."
            )

        print(
            "\nLoading complete training dataset..."
        )

        train = load_full_split(

            args.system,

            args.method,

            "train",

            base_features,
        )

        expected_rows = total_rows

    else:

        expected_rows = int(args.size)

        if not 0 < expected_rows <= total_rows:

            raise ValueError(

                f"Invalid training size: "
                f"{expected_rows}"
            )

        print(

            f"\nLoading deterministic nested "
            f"sample of {expected_rows:,} records..."
        )

        train = load_nested_sample(

            args.system,

            args.method,

            base_features,

            expected_rows,

            seed=SAMPLING_SEED,
        )

    # Verify the loaded training row count.

    if len(train) != expected_rows:

        raise ValueError(

            f"Expected {expected_rows:,} rows, "
            f"but loaded {len(train):,}"
        )

    required_columns = [

        *base_features,

        TARGET_COLUMN,
    ]

    missing_columns = [

        column

        for column in required_columns

        if column not in train.columns
    ]

    if missing_columns:

        raise ValueError(

            f"Missing training columns: "
            f"{missing_columns}"
        )

    if train[TARGET_COLUMN].isna().any():

        raise ValueError(
            "Missing target values detected"
        )

    if not train[TARGET_COLUMN].map(
        math.isfinite
    ).all():

        raise ValueError(
            "Non-finite target values detected"
        )

    if (train[TARGET_COLUMN] < 0).any():

        raise ValueError(
            "Negative latency values detected"
        )

    print(

        f"Training rows loaded: "
        f"{len(train):,}"
    )

    return train


# =========================================================
# 9. VALIDATE EVALUATION METRICS
# =========================================================

def validate_metrics(metrics):

    required_metrics = [

        "mae",

        "rmse",

        "r2",

        "evaluation_rows",
    ]

    for metric in required_metrics:

        if metric not in metrics:

            raise ValueError(

                f"Missing evaluation metric: "
                f"{metric}"
            )

        value = metrics[metric]

        if not math.isfinite(float(value)):

            raise ValueError(

                f"Invalid evaluation metric: "
                f"{metric}={value}"
            )

    if metrics["evaluation_rows"] <= 0:

        raise ValueError(
            "Validation dataset is empty"
        )

    if (
        metrics["mae"] < 0
        or metrics["rmse"] < 0
    ):

        raise ValueError(
            "Negative error metric detected"
        )


# =========================================================
# 10. EVALUATE MODEL CANDIDATE
# =========================================================

def evaluate_candidate(
    pipeline,
    args,
    features,
):

    # -----------------------------------------------------
    # Evaluate the validation dataset belonging
    # to the current training configuration.
    # -----------------------------------------------------

    metrics = evaluate_full_split(

        pipeline,

        args.system,

        args.method,

        "validation",

        features,
    )

    validate_metrics(metrics)

    expected_rows = count_rows(

        args.system,

        args.method,

        "validation",
    )

    if metrics["evaluation_rows"] != expected_rows:

        raise ValueError(

            f"Validation row count mismatch: "
            f"Expected {expected_rows:,}, "
            f"found {metrics['evaluation_rows']:,}"
        )

    # -----------------------------------------------------
    # Individual System A and System B models
    # only require their own validation datasets.
    # -----------------------------------------------------

    if args.system != "combined_ab":

        return make_json_safe(metrics)

    # -----------------------------------------------------
    # Combined models require additional
    # system-specific evaluation.
    # -----------------------------------------------------

    for evaluation_system in EVALUATION_SYSTEMS:

        system_metrics = evaluate_full_split(

            pipeline,

            evaluation_system,

            args.method,

            "validation",

            features,
        )

        validate_metrics(system_metrics)

        expected_system_rows = count_rows(

            evaluation_system,

            args.method,

            "validation",
        )

        if (
            system_metrics["evaluation_rows"]
            != expected_system_rows
        ):

            raise ValueError(

                f"Validation row mismatch: "
                f"{evaluation_system}"
            )

        for metric_name, metric_value in (
            system_metrics.items()
        ):

            metrics[
                f"{evaluation_system}_{metric_name}"
            ] = metric_value

    # -----------------------------------------------------
    # Verify combined validation coverage.
    # -----------------------------------------------------

    separate_total = (

        metrics["system_a_evaluation_rows"]

        +

        metrics["system_b_evaluation_rows"]
    )

    if (
        metrics["evaluation_rows"]
        != separate_total
    ):

        raise ValueError(

            "Combined validation row count "
            "does not match A+B row counts"
        )

    # -----------------------------------------------------
    # Verify pooled MAE consistency.
    # -----------------------------------------------------

    weighted_mae = (

        metrics["system_a_mae"]
        * metrics["system_a_evaluation_rows"]

        +

        metrics["system_b_mae"]
        * metrics["system_b_evaluation_rows"]

    ) / separate_total

    if not math.isclose(

        float(metrics["mae"]),

        float(weighted_mae),

        rel_tol=1e-6,

        abs_tol=1e-5,
    ):

        raise ValueError(

            "Combined MAE does not match "
            "weighted system-level MAE"
        )

    # -----------------------------------------------------
    # Verify pooled RMSE consistency.
    # -----------------------------------------------------

    weighted_rmse = math.sqrt(

        (
            metrics["system_a_rmse"] ** 2
            * metrics["system_a_evaluation_rows"]

            +

            metrics["system_b_rmse"] ** 2
            * metrics["system_b_evaluation_rows"]
        )

        / separate_total
    )

    if not math.isclose(

        float(metrics["rmse"]),

        float(weighted_rmse),

        rel_tol=1e-6,

        abs_tol=1e-5,
    ):

        raise ValueError(

            "Combined RMSE does not match "
            "weighted system-level RMSE"
        )

    metrics["weighted_mae_verified"] = True

    metrics["weighted_rmse_verified"] = True

    metrics["combined_row_coverage_verified"] = True

    return make_json_safe(metrics)


# =========================================================
# 11. CHECK EXISTING COMPLETED VARIANTS
# =========================================================

def get_completed_metadata(
    model_dir,
    args,
    variant,
    features,
    expected_rows,
    expected_validation_rows,
):

    metadata_path = (
        model_dir / "metadata.json"
    )

    model_path = (
        model_dir / "model.joblib"
    )

    # -----------------------------------------------------
    # Force retraining only for requested variants.
    # Preserve unrelated completed variants.
    # -----------------------------------------------------

    if args.force:

        requested = (
            args.variant or list(REMOVALS)
        )

        if variant in requested or variant == "A00":

            return None

    # Both model and metadata must exist.

    if not (
        metadata_path.exists()
        and model_path.exists()
    ):

        return None

    if model_path.stat().st_size == 0:

        return None

    try:

        metadata = json.loads(

            metadata_path.read_text(
                encoding="utf-8"
            )
        )

    except (
        OSError,
        ValueError,
    ):

        return None

    if not isinstance(metadata, dict):

        return None

    # -----------------------------------------------------
    # Verify experiment configuration.
    # -----------------------------------------------------

    expected = {

        "system": args.system,

        "method": args.method,

        "feature_set": args.family,

        "model_name": args.model,

        "variant": variant,

        "features": features,

        "removed_features": REMOVALS[variant],

        "feature_count": len(features),

        "training_rows": expected_rows,

        "training_mode": args.size,

        "sampling_seed": SAMPLING_SEED,

        "evaluation_rows":
            expected_validation_rows,

        "ablation_version":
            ABLATION_VERSION,

        "validation_mode": "full",

        "test_data_used": False,
    }

    for key, expected_value in (
        expected.items()
    ):

        if metadata.get(key) != expected_value:

            return None

    # -----------------------------------------------------
    # Required metrics for every model.
    # -----------------------------------------------------

    required_metrics = [

        "mae",

        "rmse",

        "r2",
    ]

    # -----------------------------------------------------
    # Additional metrics for combined models.
    # -----------------------------------------------------

    if args.system == "combined_ab":

        required_metrics.extend([

            "system_a_mae",

            "system_a_rmse",

            "system_a_r2",

            "system_b_mae",

            "system_b_rmse",

            "system_b_r2",
        ])

        for system in EVALUATION_SYSTEMS:

            expected_system_rows = count_rows(

                system,

                args.method,

                "validation",
            )

            if metadata.get(
                f"{system}_evaluation_rows"
            ) != expected_system_rows:

                return None

        required_flags = [

            "weighted_mae_verified",

            "weighted_rmse_verified",

            "combined_row_coverage_verified",
        ]

        for flag in required_flags:

            if metadata.get(flag) is not True:

                return None

    # -----------------------------------------------------
    # Verify metric values.
    # -----------------------------------------------------

    for metric in required_metrics:

        try:

            value = float(metadata[metric])

        except (
            KeyError,
            TypeError,
            ValueError,
        ):

            return None

        if not math.isfinite(value):

            return None

        if metric.endswith(("mae", "rmse")):

            if value < 0:

                return None

    return metadata


# =========================================================
# 12. CALCULATE PERFORMANCE CHANGES
# =========================================================

def calculate_ablation_changes(dataframe):

    df = dataframe.copy()

    baseline = df[
        df["variant"] == "A00"
    ]

    if baseline.empty:

        return df

    if len(baseline) != 1:

        raise ValueError(
            "Expected exactly one A00 reference"
        )

    baseline = baseline.iloc[0]

    # -----------------------------------------------------
    # Error metrics.
    #
    # Negative change = improvement.
    # Positive change = performance degradation.
    # -----------------------------------------------------

    comparison_metrics = [

        # Overall performance

        "mae",

        "rmse",

        "high_latency_mae",

        # System A subgroup performance

        "system_a_mae",

        "system_a_rmse",

        "system_a_high_latency_mae",

        # System B subgroup performance

        "system_b_mae",

        "system_b_rmse",

        "system_b_high_latency_mae",
    ]

    for metric in comparison_metrics:

        if metric not in df.columns:

            continue

        baseline_value = baseline[metric]

        if pd.isna(baseline_value):

            continue

        df[metric] = pd.to_numeric(

            df[metric],

            errors="coerce",
        )

        # Absolute difference.

        df[f"{metric}_difference"] = (

            df[metric]

            - float(baseline_value)
        )

        # Avoid division by zero.

        if float(baseline_value) == 0:

            df[f"{metric}_change_pct"] = (
                float("nan")
            )

            continue

        # Percentage difference.

        df[f"{metric}_change_pct"] = (

            (
                df[metric]
                - float(baseline_value)
            )

            / float(baseline_value)

            * 100
        )

    # -----------------------------------------------------
    # R² is compared using absolute difference.
    #
    # Positive difference = improvement.
    # Negative difference = degradation.
    # -----------------------------------------------------

    for metric in [

        "r2",

        "system_a_r2",

        "system_b_r2",
    ]:

        if metric in df.columns:

            if pd.isna(baseline[metric]):

                continue

            df[f"{metric}_difference"] = (

                df[metric]

                - float(baseline[metric])
            )

    # -----------------------------------------------------
    # Underprediction rate difference.
    #
    # Keep the original metric scale returned
    # by evaluate_full_split().
    # -----------------------------------------------------

    for metric in [

        "underprediction_rate",

        "system_a_underprediction_rate",

        "system_b_underprediction_rate",
    ]:

        if metric in df.columns:

            if pd.isna(baseline[metric]):

                continue

            df[f"{metric}_difference"] = (

                df[metric]

                - float(baseline[metric])
            )

    # -----------------------------------------------------
    # Number of removed features.
    # -----------------------------------------------------

    df["features_removed_count"] = (

        int(baseline["feature_count"])

        - df["feature_count"]
    )

    return df


# =========================================================
# 13. COMPARE A00 AGAINST PROGRESSIVE TRAINING
# =========================================================

def compare_progressive_reference(
    args,
    baseline,
    report_dir,
):

    progressive_path = (

        PROGRESSIVE_REPORT_ROOT

        / args.system

        / args.method

        / "learning_curve_results.csv"
    )

    comparison_path = (

        report_dir

        / "progressive_reference_comparison.json"
    )

    # -----------------------------------------------------
    # The progressive reference must exist.
    # -----------------------------------------------------

    if not progressive_path.exists():

        write_json(

            comparison_path,

            {
                "system": args.system,

                "method": args.method,

                "feature_set": args.family,

                "model_name": args.model,

                "reference_consistent": False,

                "reason": (
                    "Progressive training report "
                    "was not found"
                ),
            },
        )

        raise FileNotFoundError(

            f"Progressive report not found: "
            f"{progressive_path}"
        )

    progressive = pd.read_csv(
        progressive_path
    )

    required_columns = [

        "feature_set",

        "model_name",

        "training_rows",

        "training_mode",

        "mae",

        "rmse",

        "r2",
    ]

    missing_columns = [

        column

        for column in required_columns

        if column not in progressive.columns
    ]

    if missing_columns:

        raise ValueError(

            "Missing progressive report columns: "

            f"{missing_columns}"
        )

    # -----------------------------------------------------
    # Identify the equivalent progressive model.
    # -----------------------------------------------------

    matching = progressive[

        (
            progressive["feature_set"]
            == args.family
        )

        &

        (
            progressive["model_name"]
            == args.model
        )

        &

        (
            progressive["training_rows"]
            == baseline["training_rows"]
        )

        &

        (
            progressive["training_mode"]
            .astype(str)
            .str.strip()
            == args.size
        )
    ]

    if len(matching) != 1:

        write_json(

            comparison_path,

            {
                "system": args.system,

                "method": args.method,

                "feature_set": args.family,

                "model_name": args.model,

                "training_mode": args.size,

                "matching_reference_count":
                    len(matching),

                "reference_consistent": False,

                "reason": (
                    "Expected exactly one matching "
                    "progressive reference"
                ),
            },
        )

        raise RuntimeError(

            "Could not identify exactly one "
            "matching progressive reference. "
            "Check the progressive CSV, "
            "training rows and training_mode values."
        )

    previous = matching.iloc[0]

    for metric in ["mae", "rmse", "r2"]:

        if not math.isfinite(
            float(previous[metric])
        ):

            raise ValueError(

                f"Invalid progressive reference "
                f"metric: {metric}"
            )

    # Verify validation coverage when available.

    if "evaluation_rows" in previous.index:

        if (
            int(previous["evaluation_rows"])
            != baseline["evaluation_rows"]
        ):

            raise RuntimeError(

                "Progressive and ablation "
                "validation row counts differ"
            )

    # -----------------------------------------------------
    # Build the comparison report.
    # -----------------------------------------------------

    reference_comparison = {

        "system": args.system,

        "method": args.method,

        "feature_set": args.family,

        "model_name": args.model,

        "training_mode": args.size,

        "training_rows":
            baseline["training_rows"],

        "validation_rows":
            baseline["evaluation_rows"],

        "progressive_mae":
            float(previous["mae"]),

        "ablation_reference_mae":
            float(baseline["mae"]),

        "progressive_rmse":
            float(previous["rmse"]),

        "ablation_reference_rmse":
            float(baseline["rmse"]),

        "progressive_r2":
            float(previous["r2"]),

        "ablation_reference_r2":
            float(baseline["r2"]),
    }

    reference_comparison[
        "mae_absolute_difference"
    ] = abs(

        reference_comparison["progressive_mae"]

        -

        reference_comparison[
            "ablation_reference_mae"
        ]
    )

    reference_comparison[
        "rmse_absolute_difference"
    ] = abs(

        reference_comparison["progressive_rmse"]

        -

        reference_comparison[
            "ablation_reference_rmse"
        ]
    )

    reference_comparison[
        "r2_absolute_difference"
    ] = abs(

        reference_comparison["progressive_r2"]

        -

        reference_comparison[
            "ablation_reference_r2"
        ]
    )

    # -----------------------------------------------------
    # Proposed reproducibility threshold.
    #
    # This threshold applies only to the A00
    # progressive-reference MAE comparison.
    # -----------------------------------------------------

    reference_comparison[
        "mae_tolerance_ms"
    ] = REFERENCE_MAE_TOLERANCE_MS

    consistent = (

        reference_comparison[
            "mae_absolute_difference"
        ]

        <= REFERENCE_MAE_TOLERANCE_MS
    )

    reference_comparison[
        "reference_consistent"
    ] = consistent

    write_json(

        comparison_path,

        reference_comparison,
    )

    print(
        "\nProgressive reference comparison:"
    )

    print(

        f"Previous MAE: "
        f"{float(previous['mae']):.6f} ms"
    )

    print(

        f"Current A00 MAE: "
        f"{float(baseline['mae']):.6f} ms"
    )

    print(

        f"Absolute MAE difference: "

        f"{reference_comparison['mae_absolute_difference']:.6f} ms"
    )

    print(

        f"Reference consistent: "
        f"{consistent}"
    )

    # Stop the experiment if A00 does not reproduce
    # the previous progressive reference.

    if not consistent:

        raise RuntimeError(

            "A00 differs from the progressive "
            "reference by more than the proposed "
            f"{REFERENCE_MAE_TOLERANCE_MS} ms "
            "tolerance. Investigate the training "
            "data, model parameters and Python "
            "environment before continuing."
        )

    return reference_comparison


# =========================================================
# 14. GENERATE ABLATION REPORTS
# =========================================================

def save_reports(
    records,
    report_dir,
    args,
    applicable_variants,
    skipped_variants,
    total_rows,
):

    if not records:

        return

    # -----------------------------------------------------
    # Create the result dataframe.
    # -----------------------------------------------------

    df = pd.DataFrame(
        list(records.values())
    )

    df = calculate_ablation_changes(df)

    df = df.sort_values(
        "variant"
    ).reset_index(drop=True)

    # Convert lists and dictionaries into JSON
    # strings for reliable CSV storage.

    csv_df = df.copy()

    for column in csv_df.columns:

        csv_df[column] = csv_df[column].map(

            lambda value: json.dumps(
                make_json_safe(value)
            )

            if isinstance(
                value,
                (list, dict, tuple),
            )

            else value
        )

    # -----------------------------------------------------
    # Save complete ablation results.
    # -----------------------------------------------------

    write_csv(

        report_dir / "ablation_results.csv",

        csv_df,
    )

    # -----------------------------------------------------
    # Generate rankings.
    #
    # Ranking does not mean final feature selection.
    # -----------------------------------------------------

    rankings = csv_df.sort_values(

        [
            "mae",
            "rmse",
            "feature_count",
        ]

    ).reset_index(drop=True)

    rankings["mae_rank"] = (

        rankings["mae"]

        .rank(method="min")

        .astype(int)
    )

    write_csv(

        report_dir / "ablation_rankings.csv",

        rankings,
    )

    # -----------------------------------------------------
    # Identify completion status.
    # -----------------------------------------------------

    completed_variants = sorted(
        records.keys()
    )

    missing_variants = [

        variant

        for variant in applicable_variants

        if variant not in completed_variants
    ]

    base_features = list(

        get_feature_sets(
            args.system
        )[args.family]
    )

    all_applicable_variants, _ = (
        get_applicable_variants(
            base_features
        )
    )

    missing_all_variants = [

        variant

        for variant in all_applicable_variants

        if variant not in completed_variants
    ]

    completed_requested_count = sum(

        variant in records

        for variant in applicable_variants
    )

    # -----------------------------------------------------
    # Verify the reference model.
    # -----------------------------------------------------

    reference_consistent = False

    baseline = records.get("A00")

    if baseline is not None:

        comparison = compare_progressive_reference(

            args,

            baseline,

            report_dir,
        )

        reference_consistent = comparison[
            "reference_consistent"
        ]

    # -----------------------------------------------------
    # Build the experiment summary.
    # -----------------------------------------------------

    summary = {

        "ablation_version":
            ABLATION_VERSION,

        "system": args.system,

        "method": args.method,

        "feature_set": args.family,

        "model_name": args.model,

        "training_mode": args.size,

        "full_training_rows": total_rows,

        "sampling_seed": SAMPLING_SEED,

        "reference_feature_count":
            len(base_features),

        "reference_features":
            base_features,

        "reference_consistent":
            reference_consistent,

        "requested_applicable_variants":
            applicable_variants,

        "requested_variant_count":
            len(applicable_variants),

        "completed_requested_count":
            completed_requested_count,

        "completed_variants":
            completed_variants,

        "missing_requested_variants":
            missing_variants,

        "skipped_variants":
            skipped_variants,

        "completed_count":
            len(completed_variants),

        "requested_run_complete": (

            len(missing_variants) == 0

            and reference_consistent
        ),

        # Complete family coverage is different
        # from completing selected pilot variants.

        "all_applicable_variants":
            all_applicable_variants,

        "expected_total_variants":
            len(all_applicable_variants),

        "missing_all_variants":
            missing_all_variants,

        "all_applicable_variants_complete": (

            len(missing_all_variants) == 0

            and reference_consistent
        ),

        "validation_mode": "full",

        "test_data_used": False,

        "final_features_selected": False,

        "deployment_validated": False,
    }

    # -----------------------------------------------------
    # Record the lowest-MAE variant.
    #
    # This is an observation, not a final decision.
    # -----------------------------------------------------

    if not rankings.empty:

        best = rankings.iloc[0]

        summary["lowest_mae_variant"] = {

            "variant": best["variant"],

            "mae": float(best["mae"]),

            "rmse": float(best["rmse"]),

            "r2": float(best["r2"]),

            "feature_count":
                int(best["feature_count"]),
        }

        if "mae_change_pct" in best.index:

            summary["lowest_mae_variant"][
                "mae_change_pct"
            ] = make_json_safe(
                best["mae_change_pct"]
            )

    write_json(

        report_dir / "ablation_summary.json",

        summary,
    )


# =========================================================
# 15. MAIN FEATURE ABLATION WORKFLOW
# =========================================================

def main():

    # -----------------------------------------------------
    # 15.1 Parse command-line arguments.
    # -----------------------------------------------------

    args = parse_arguments()

    args.size = args.size.strip().lower()

    if args.size != "full":

        try:

            args.size = str(int(args.size))

        except ValueError as exc:

            raise ValueError(

                "--size must be a positive integer "
                "or 'full'"

            ) from exc

    # -----------------------------------------------------
    # 15.2 Load the reference feature family.
    # -----------------------------------------------------

    feature_sets = get_feature_sets(
        args.system
    )

    base_features = list(
        feature_sets[args.family]
    )

    if len(base_features) != len(
        set(base_features)
    ):

        raise ValueError(
            "Duplicate features detected"
        )

    if TARGET_COLUMN in base_features:

        raise ValueError(

            "Target leakage: target column "
            "is included in the feature family"
        )

    # -----------------------------------------------------
    # 15.3 Verify system-specific feature counts.
    # -----------------------------------------------------

    expected_feature_count = (

        EXPECTED_FEATURE_COUNTS

        [args.system]

        [args.family]
    )

    if len(base_features) != expected_feature_count:

        raise ValueError(

            f"Unexpected feature count for "
            f"{args.system} / {args.family}. "

            f"Expected: {expected_feature_count}, "

            f"Found: {len(base_features)}"
        )

    # -----------------------------------------------------
    # 15.4 Count training and validation rows.
    # -----------------------------------------------------

    total_rows = count_rows(

        args.system,

        args.method,

        "train",
    )

    expected_validation_rows = count_rows(

        args.system,

        args.method,

        "validation",
    )

    if total_rows <= 0:

        raise ValueError(
            "Training dataset is empty"
        )

    if expected_validation_rows <= 0:

        raise ValueError(
            "Validation dataset is empty"
        )

    # -----------------------------------------------------
    # 15.5 Validate requested training size.
    # -----------------------------------------------------

    if args.size == "full":

        if not args.allow_full:

            raise RuntimeError(

                "Full training requires "
                "--allow-full"
            )

        expected_rows = total_rows

    else:

        expected_rows = int(args.size)

        if not 0 < expected_rows <= total_rows:

            raise ValueError(

                f"Invalid training row count: "
                f"{expected_rows:,}"
            )

    # -----------------------------------------------------
    # 15.6 Identify applicable variants.
    # -----------------------------------------------------

    applicable_variants, skipped_variants = (

        get_applicable_variants(

            base_features,

            args.variant,
        )
    )

    all_applicable, _ = (

        get_applicable_variants(
            base_features
        )
    )

    expected_variant_count = (

        EXPECTED_VARIANT_COUNTS

        [args.system]

        [args.family]
    )

    if len(all_applicable) != expected_variant_count:

        raise ValueError(

            f"Unexpected applicable variant count "
            f"for {args.system} / {args.family}. "

            f"Expected: {expected_variant_count}, "

            f"Found: {len(all_applicable)}"
        )

    # -----------------------------------------------------
    # 15.7 Configure output directories.
    # -----------------------------------------------------

    model_root = (

        MODEL_ROOT

        / args.system

        / args.method

        / args.size

        / args.family

        / args.model
    )

    report_dir = (

        REPORT_ROOT

        / args.system

        / args.method

        / args.size

        / args.family

        / args.model
    )

    model_root.mkdir(

        parents=True,

        exist_ok=True,
    )

    report_dir.mkdir(

        parents=True,

        exist_ok=True,
    )

    # -----------------------------------------------------
    # 15.8 Display experiment configuration.
    # -----------------------------------------------------

    print("\n" + "=" * 75)

    print("REQUEST-LEVEL MODEL FEATURE ABLATION")

    print("=" * 75)

    print(f"Ablation version: {ABLATION_VERSION}")

    print(f"System: {args.system}")

    print(f"Method: {args.method}")

    print(f"Feature family: {args.family}")

    print(f"Algorithm: {args.model}")

    print(

        f"Full training rows: "
        f"{total_rows:,}"
    )

    print(

        f"Selected training rows: "
        f"{expected_rows:,}"
    )

    print(

        f"Validation rows: "
        f"{expected_validation_rows:,}"
    )

    print(

        f"Reference features: "
        f"{len(base_features)}"
    )

    print(

        f"Total applicable variants: "
        f"{len(all_applicable)}"
    )

    print(

        f"Requested applicable variants: "
        f"{len(applicable_variants)}"
    )

    print(

        f"Skipped variants: "
        f"{len(skipped_variants)}"
    )

    print(f"Sampling seed: {SAMPLING_SEED}")

    print("Validation mode: Full validation dataset")

    print("Test dataset used: False")

    print("\nReference feature family:")

    for feature in base_features:

        print(f"  - {feature}")

    for skipped in skipped_variants:

        print(

            f"Skipping {skipped['variant']}: "

            f"{skipped['missing_features']}"
        )

    # -----------------------------------------------------
    # 15.9 Preserve valid completed variants.
    # -----------------------------------------------------

    records = {}

    for variant in all_applicable:

        removed_features = REMOVALS[variant]

        features = [

            feature

            for feature in base_features

            if feature not in removed_features
        ]

        completed = get_completed_metadata(

            model_root / variant,

            args,

            variant,

            features,

            expected_rows,

            expected_validation_rows,
        )

        if completed is not None:

            records[variant] = completed

    # -----------------------------------------------------
    # 15.10 Verify an existing A00 before resuming.
    # -----------------------------------------------------

    if "A00" in records:

        compare_progressive_reference(

            args,

            records["A00"],

            report_dir,
        )

    # -----------------------------------------------------
    # 15.11 Identify pending experiments.
    # -----------------------------------------------------

    pending_variants = [

        variant

        for variant in applicable_variants

        if variant not in records
    ]

    print(

        f"\nExisting completed variants: "
        f"{len(records)}"
    )

    print(

        f"Pending training runs: "
        f"{len(pending_variants)}"
    )

    # -----------------------------------------------------
    # 15.12 Return if requested experiments
    # are already completed.
    # -----------------------------------------------------

    if not pending_variants:

        save_reports(

            records,

            report_dir,

            args,

            applicable_variants,

            skipped_variants,

            total_rows,
        )

        print(

            "\nAll requested variants "
            "are already completed."
        )

        return

    # -----------------------------------------------------
    # 15.13 Load training data only once.
    #
    # Every variant uses the same training rows.
    # Only the feature columns change.
    # -----------------------------------------------------

    train = load_training_data(

        args,

        base_features,

        total_rows,
    )

    # -----------------------------------------------------
    # 15.14 Train and evaluate each ablation variant.
    # -----------------------------------------------------

    try:

        for index, variant in enumerate(

            pending_variants,

            start=1,
        ):

            removed_features = REMOVALS[variant]

            features = [

                feature

                for feature in base_features

                if feature not in removed_features
            ]

            if not features:

                raise ValueError(

                    "Ablation produced an empty "
                    "feature set"
                )

            model_dir = (

                model_root

                / variant
            )

            print("\n" + "-" * 75)

            print(

                f"Run {index}/"

                f"{len(pending_variants)}"
            )

            print(f"Variant: {variant}")

            print(

                f"Description: "
                f"{DESCRIPTIONS[variant]}"
            )

            print(

                f"Removed features: "
                f"{removed_features}"
            )

            print(

                f"Remaining features: "
                f"{len(features)}"
            )

            print("Selected features:")

            for feature in features:

                print(f"  - {feature}")

            pipeline = None

            try:

                # -----------------------------------------
                # Train a fresh model.
                #
                # Keep the same default hyperparameters
                # used in progressive training.
                # -----------------------------------------

                pipeline, training_seconds = (

                    fit_pipeline(

                        train,

                        features,

                        args.model,
                    )
                )

                # -----------------------------------------
                # Evaluate the complete validation set.
                #
                # Combined models also receive separate
                # System A and System B evaluations.
                # -----------------------------------------

                metrics = evaluate_candidate(

                    pipeline,

                    args,

                    features,
                )

                # -----------------------------------------
                # Preserve estimator hyperparameters.
                # -----------------------------------------

                estimator = (

                    pipeline.steps[-1][1]
                )

                hyperparameters = (

                    estimator.get_params(
                        deep=False
                    )
                )

                # -----------------------------------------
                # Build model metadata.
                # -----------------------------------------

                metadata = {

                    "ablation_version":
                        ABLATION_VERSION,

                    "system": args.system,

                    "method": args.method,

                    "feature_set": args.family,

                    "model_name": args.model,

                    "variant": variant,

                    "description":
                        DESCRIPTIONS[variant],

                    "base_features":
                        base_features,

                    "features":
                        features,

                    "removed_features":
                        removed_features,

                    "feature_count":
                        len(features),

                    "training_rows":
                        len(train),

                    "full_training_rows":
                        total_rows,

                    "training_mode":
                        args.size,

                    "sampling_seed":
                        SAMPLING_SEED,

                    "training_seconds":
                        float(training_seconds),

                    "hyperparameters":
                        hyperparameters,

                    "validation_mode":
                        "full",

                    "test_data_used":
                        False,

                    "deployment_validated":
                        False,

                    **metrics,
                }

                metadata = make_json_safe(
                    metadata
                )

                # -----------------------------------------
                # Verify a newly trained A00 before
                # saving it or continuing other variants.
                # -----------------------------------------

                if variant == "A00":

                    compare_progressive_reference(

                        args,

                        metadata,

                        report_dir,
                    )

                # -----------------------------------------
                # Save the trained model and metadata.
                # -----------------------------------------

                save_model(

                    model_dir,

                    pipeline,

                    metadata,
                )

                # -----------------------------------------
                # Reload saved metadata.
                #
                # Retain model size and feature audit
                # information added by save_model().
                # -----------------------------------------

                saved_metadata = json.loads(

                    (
                        model_dir
                        / "metadata.json"
                    ).read_text(

                        encoding="utf-8"
                    )
                )

                records[variant] = (
                    saved_metadata
                )

                # -----------------------------------------
                # Save reports after every successful run.
                #
                # Supports interrupted training.
                # -----------------------------------------

                save_reports(

                    records,

                    report_dir,

                    args,

                    applicable_variants,

                    skipped_variants,

                    total_rows,
                )

                # -----------------------------------------
                # Display evaluation results.
                # -----------------------------------------

                print(

                    f"\nValidation MAE: "
                    f"{metrics['mae']:.4f} ms"
                )

                print(

                    f"Validation RMSE: "
                    f"{metrics['rmse']:.4f} ms"
                )

                print(

                    f"Validation R2: "
                    f"{metrics['r2']:.8f}"
                )

                if args.system == "combined_ab":

                    print(

                        f"System A MAE: "
                        f"{metrics['system_a_mae']:.4f} ms"
                    )

                    print(

                        f"System A RMSE: "
                        f"{metrics['system_a_rmse']:.4f} ms"
                    )

                    print(

                        f"System A R2: "
                        f"{metrics['system_a_r2']:.8f}"
                    )

                    print(

                        f"System B MAE: "
                        f"{metrics['system_b_mae']:.4f} ms"
                    )

                    print(

                        f"System B RMSE: "
                        f"{metrics['system_b_rmse']:.4f} ms"
                    )

                    print(

                        f"System B R2: "
                        f"{metrics['system_b_r2']:.8f}"
                    )

                # -----------------------------------------
                # Compare the current variant with A00.
                # -----------------------------------------

                if "A00" in records:

                    baseline_mae = float(

                        records["A00"]["mae"]
                    )

                    current_mae = float(

                        metrics["mae"]
                    )

                    mae_difference = (

                        current_mae

                        - baseline_mae
                    )

                    print(

                        f"MAE difference from A00: "
                        f"{mae_difference:+.6f} ms"
                    )

                    if baseline_mae > 0:

                        mae_change_pct = (

                            mae_difference

                            / baseline_mae

                            * 100
                        )

                        print(

                            f"MAE change from A00: "
                            f"{mae_change_pct:+.4f}%"
                        )

                print(

                    f"Training time: "
                    f"{training_seconds:.2f} seconds"
                )

                print(

                    f"Saved model: "
                    f"{model_dir}"
                )

            finally:

                del pipeline

                gc.collect()

    finally:

        del train

        gc.collect()

    # -----------------------------------------------------
    # 15.15 Generate final experiment reports.
    # -----------------------------------------------------

    save_reports(

        records,

        report_dir,

        args,

        applicable_variants,

        skipped_variants,

        total_rows,
    )

    # -----------------------------------------------------
    # 15.16 Display final completion status.
    # -----------------------------------------------------

    missing_requested = [

        variant

        for variant in applicable_variants

        if variant not in records
    ]

    if missing_requested:

        raise RuntimeError(

            f"Missing requested variants: "
            f"{missing_requested}"
        )

    print("\n" + "=" * 75)

    print("FEATURE ABLATION COMPLETED")

    print("=" * 75)

    print(f"System: {args.system}")

    print(f"Method: {args.method}")

    print(f"Feature family: {args.family}")

    print(f"Algorithm: {args.model}")

    print(f"Training size: {args.size}")

    print(

        f"Completed variants: "
        f"{len(records)} / {len(all_applicable)}"
    )

    print(

        f"Requested variants completed: "
        f"{len(applicable_variants)}"
    )

    print(

        f"All applicable variants completed: "

        f"{all(v in records for v in all_applicable)}"
    )

    print(

        f"Model directory: "
        f"{model_root}"
    )

    print(

        f"Report directory: "
        f"{report_dir}"
    )

    print(
        "\nTest dataset was not used."
    )

    print(
        "No final features have been selected."
    )

    print(
        "Deployment has not been validated."
    )

    print(

        "Review the ablation results before "
        "making feature-selection decisions."
    )


# =========================================================
# 16. PROGRAM ENTRY POINT
# =========================================================

if __name__ == "__main__":

    main()
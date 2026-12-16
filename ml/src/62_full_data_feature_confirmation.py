
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from request_ml_training_config import (
    TARGET_COLUMN,
    SAMPLING_SEED,
    get_feature_sets,
)

from request_training_data_loader import (
    count_rows,
    load_full_split,
)

from request_ml_utils_v2 import (
    fit_pipeline,
    evaluate_full_split,
    save_model,
)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ML_ROOT = Path(__file__).resolve().parents[1]

OPTIMIZATION_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_optimization"
)

SELECTION_ROOT = (
    OPTIMIZATION_ROOT
    / "full_data_selection"
)

SELECTION_PATH = (
    SELECTION_ROOT
    / "selected_full_data_candidates.csv"
)

SELECTION_SUMMARY_PATH = (
    SELECTION_ROOT
    / "full_data_selection_summary.json"
)

PROGRESSIVE_MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level_progressive"
    / "progressive_training"
)

MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level_optimization"
    / "full_data_confirmation"
)

REPORT_ROOT = (
    OPTIMIZATION_ROOT
    / "full_data_confirmation"
)

REPORT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

VERSION = 1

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

GROUP_COLUMNS = [
    "system",
    "method",
    "feature_set",
    "model_name",
]

KEY_COLUMNS = GROUP_COLUMNS + ["variant"]

EXPECTED_TRAINING_ROWS = {
    "AW": 652252,
    "AU": 935688,
    "BW": 640396,
    "BU": 1001609,
    "CW": 1292648,
    "CU": 1937297,
}

EXPECTED_VALIDATION_ROWS = {
    "AW": 330399,
    "AU": 161744,
    "BW": 374876,
    "BU": 183629,
    "CW": 705275,
    "CU": 345373,
}

ERROR_METRICS = [
    "mae",
    "rmse",
    "high_latency_mae",
]

METRIC_LIMITS = {
    "mae": 1.0,
    "rmse": 3.0,
    "high_latency_mae": 3.0,
}


# ============================================================
# 3. COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--system",
    choices=SYSTEMS,
)

parser.add_argument(
    "--method",
    choices=METHODS,
)

parser.add_argument(
    "--family",
    choices=FAMILIES,
)

parser.add_argument(
    "--model",
    choices=ALGORITHMS,
)

parser.add_argument(
    "--references-only",
    action="store_true",
)

parser.add_argument(
    "--allow-full",
    action="store_true",
)

args = parser.parse_args()


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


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

    output = frame.copy()

    for column in output.columns:

        output[column] = output[column].map(
            lambda value: json.dumps(
                json_safe(value)
            )
            if isinstance(
                value,
                (list, dict, tuple),
            )
            else value
        )

    temporary = path.with_suffix(".csv.tmp")

    output.to_csv(
        temporary,
        index=False,
    )

    temporary.replace(path)


def parse_features(value):

    if isinstance(value, str):

        value = json.loads(value)

    require(
        isinstance(value, list),
        "Invalid feature list",
    )

    require(
        len(value) == len(set(value)),
        "Duplicate features",
    )

    return value


def percentage_change(current, reference):

    current = float(current)
    reference = float(reference)

    if reference == 0:

        if current == 0:
            return 0.0

        return None

    return (
        (current - reference)
        / reference
        * 100
    )


def group_key(row):

    return tuple(
        row[column]
        for column in GROUP_COLUMNS
    )


# ============================================================
# 5. VERIFY THE SELECTION INPUTS
# ============================================================

summary = read_json(
    SELECTION_SUMMARY_PATH
)

require(
    summary["selected_total_count"] == 43,
    "Expected 43 selected candidates",
)

require(
    summary["selected_reference_count"] == 24,
    "Expected 24 reference candidates",
)

require(
    summary["new_training_count"] == 19,
    "Expected 19 reduced candidates",
)

require(
    summary["selected_individual_count"] == 11,
    "Expected 11 individual candidates",
)

require(
    summary["selected_joint_count"] == 8,
    "Expected 8 joint candidates",
)

require(
    summary["test_data_used"] is False,
    "Unexpected test data usage",
)

require(
    SAMPLING_SEED == 42,
    "Unexpected sampling seed",
)

# Verify that upstream reports have not changed.

upstream_paths = {
    "candidate_sha256": (
        OPTIMIZATION_ROOT
        / "feature_confirmation"
        / "400000"
        / "joint_ablation_candidates.csv"
    ),

    "comparison_sha256": (
        OPTIMIZATION_ROOT
        / "feature_confirmation"
        / "400000"
        / "comparison_100k_vs_400k.csv"
    ),

    "confirmation_sha256": (
        OPTIMIZATION_ROOT
        / "feature_confirmation"
        / "400000"
        / "confirmation_summary.json"
    ),

    "joint_results_sha256": (
        OPTIMIZATION_ROOT
        / "joint_feature_ablation"
        / "400000"
        / "joint_ablation_results.csv"
    ),
}

for name, path in upstream_paths.items():

    require(
        sha256_file(path)
        == summary["input_signature"][name],
        f"Upstream report changed: {path}",
    )

INPUT_SIGNATURE = {
    "selection_sha256": sha256_file(
        SELECTION_PATH
    ),

    "selection_summary_sha256": sha256_file(
        SELECTION_SUMMARY_PATH
    ),
}

candidates = pd.read_csv(
    SELECTION_PATH
)

require(
    len(candidates) == 43,
    "Incorrect selection row count",
)

require(
    not candidates.duplicated(
        KEY_COLUMNS
    ).any(),
    "Duplicate candidate identities",
)

require(
    candidates["candidate_type"]
    .value_counts().to_dict()
    == {
        "reference": 24,
        "individual": 11,
        "joint": 8,
    },
    "Candidate type count mismatch",
)

expected_groups = {
    (system, method, family, algorithm)

    for system in SYSTEMS
    for method in METHODS
    for family in FAMILIES
    for algorithm in ALGORITHMS
}

require(
    set(
        candidates[GROUP_COLUMNS].itertuples(
            index=False,
            name=None,
        )
    ) == expected_groups,
    "Unexpected model groups",
)

for key, group in candidates.groupby(
    GROUP_COLUMNS
):

    require(
        group["variant"].eq("A00").sum() == 1,
        f"Missing or duplicate reference: {key}",
    )

    require(
        len(group) <= 2,
        f"Too many candidates: {key}",
    )

records = candidates.to_dict("records")


# ============================================================
# 6. VERIFY FEATURE DEFINITIONS
# ============================================================

def validate_candidate(row):

    features = parse_features(
        row["features"]
    )

    base_features = parse_features(
        row["base_features"]
    )

    removed_features = parse_features(
        row["removed_features"]
    )

    expected_base = list(
        get_feature_sets(row["system"])[
            row["feature_set"]
        ]
    )

    require(
        base_features == expected_base,
        "Base feature definition mismatch",
    )

    require(
        set(removed_features).issubset(
            base_features
        ),
        "Unknown removed feature",
    )

    require(
        features == [
            feature
            for feature in base_features
            if feature not in removed_features
        ],
        "Incorrect feature removal",
    )

    require(
        len(features) == int(row["feature_count"]),
        "Feature count mismatch",
    )

    require(
        TARGET_COLUMN not in features,
        "Target leakage detected",
    )

    require(
        "active_connections" in features,
        "Protected connection feature removed",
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
        row["feature_set"] == "F3_v2"
        and row["method"] == "unseen_experiments"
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
            "All historical features removed",
        )

    require(
        (row["variant"] == "A00")
        == (row["candidate_type"] == "reference"),
        "Reference identity mismatch",
    )

    require(
        int(row["training_rows_400k"]) == 400000,
        "Incorrect previous training size",
    )

    for metric in ERROR_METRICS + ["r2"]:

        value = float(row[f"{metric}_400k"])

        require(
            math.isfinite(value),
            f"Invalid previous metric: {metric}",
        )

        if metric != "r2":

            require(
                value >= 0,
                f"Negative error metric: {metric}",
            )

    configuration = row["configuration"]

    expected_configuration = {
        "system_a": "A",
        "system_b": "B",
        "combined_ab": "C",
    }[row["system"]] + {
        "within_experiment": "W",
        "unseen_experiments": "U",
    }[row["method"]]

    require(
        configuration == expected_configuration,
        "Configuration identity mismatch",
    )

    require(
        int(row["full_training_rows"])
        == EXPECTED_TRAINING_ROWS[configuration],
        "Full training count mismatch",
    )

    require(
        int(row["evaluation_rows"])
        == EXPECTED_VALIDATION_ROWS[configuration],
        "Validation count mismatch",
    )

    return features


for row in records:

    validate_candidate(row)


# ============================================================
# 7. MODEL PATHS AND IDENTITIES
# ============================================================

def output_directory(row):

    return (
        MODEL_ROOT
        / row["system"]
        / row["method"]
        / "full"
        / row["feature_set"]
        / row["model_name"]
        / row["variant"]
    )


def progressive_directory(row):

    return (
        PROGRESSIVE_MODEL_ROOT
        / row["system"]
        / row["method"]
        / "full"
        / row["feature_set"]
        / row["model_name"]
    )


def expected_identity(row):

    return {
        "full_confirmation_version": VERSION,

        "system": row["system"],

        "method": row["method"],

        "configuration": row["configuration"],

        "feature_set": row["feature_set"],

        "model_name": row["model_name"],

        "variant": row["variant"],

        "candidate_type": row["candidate_type"],

        "features": parse_features(
            row["features"]
        ),

        "feature_count": int(
            row["feature_count"]
        ),

        "training_rows": int(
            row["full_training_rows"]
        ),

        "training_mode": "full",

        "sampling_seed": SAMPLING_SEED,

        "evaluation_rows": int(
            row["evaluation_rows"]
        ),

        "validation_mode": "full",

        "test_data_used": False,

        "input_signature": INPUT_SIGNATURE,
    }


# ============================================================
# 8. VALIDATE EVALUATION METRICS
# ============================================================

def validate_metrics(metrics):

    for metric in ERROR_METRICS + [
        "r2",
        "evaluation_rows",
    ]:

        value = float(metrics[metric])

        require(
            math.isfinite(value),
            f"Non-finite metric: {metric}",
        )

        if metric != "r2":

            require(
                value >= 0,
                f"Negative metric: {metric}",
            )

    require(
        int(metrics["evaluation_rows"]) > 0,
        "Empty validation dataset",
    )


def evaluate_candidate(pipeline, row):

    features = parse_features(
        row["features"]
    )

    metrics = evaluate_full_split(
        pipeline,
        row["system"],
        row["method"],
        "validation",
        features,
    )

    validate_metrics(metrics)

    require(
        metrics["evaluation_rows"]
        == int(row["evaluation_rows"]),
        "Overall validation row mismatch",
    )

    if row["system"] != "combined_ab":

        return metrics

    # Evaluate combined models independently
    # on System A and System B.

    subgroup_results = {}

    for system in [
        "system_a",
        "system_b",
    ]:

        result = evaluate_full_split(
            pipeline,
            system,
            row["method"],
            "validation",
            features,
        )

        validate_metrics(result)

        expected_rows = count_rows(
            system,
            row["method"],
            "validation",
        )

        require(
            result["evaluation_rows"]
            == expected_rows,
            "Subgroup validation count mismatch",
        )

        subgroup_results[system] = result

        for name, value in result.items():

            metrics[
                f"{system}_{name}"
            ] = value

    a = subgroup_results["system_a"]
    b = subgroup_results["system_b"]

    na = a["evaluation_rows"]
    nb = b["evaluation_rows"]

    total = na + nb

    require(
        total == metrics["evaluation_rows"],
        "Combined row coverage mismatch",
    )

    weighted_mae = (
        a["mae"] * na
        + b["mae"] * nb
    ) / total

    weighted_rmse = math.sqrt(
        (
            a["rmse"] ** 2 * na
            + b["rmse"] ** 2 * nb
        ) / total
    )

    require(
        math.isclose(
            weighted_mae,
            metrics["mae"],
            rel_tol=1e-6,
            abs_tol=1e-5,
        ),
        "Combined weighted MAE mismatch",
    )

    require(
        math.isclose(
            weighted_rmse,
            metrics["rmse"],
            rel_tol=1e-6,
            abs_tol=1e-5,
        ),
        "Combined weighted RMSE mismatch",
    )

    metrics["weighted_mae_verified"] = True
    metrics["weighted_rmse_verified"] = True
    metrics["combined_row_coverage_verified"] = True

    return metrics


# ============================================================
# 9. VERIFY DATASET COUNTS
# ============================================================

def verify_dataset_counts(row):

    training_rows = count_rows(
        row["system"],
        row["method"],
        "train",
    )

    validation_rows = count_rows(
        row["system"],
        row["method"],
        "validation",
    )

    require(
        training_rows
        == int(row["full_training_rows"]),
        "Actual training row count mismatch",
    )

    require(
        validation_rows
        == int(row["evaluation_rows"]),
        "Actual validation row count mismatch",
    )


# ============================================================
# 10. CHECK COMPLETED ARTIFACTS
# ============================================================

def get_completed_metadata(row):

    directory = output_directory(row)

    metadata_path = (
        directory / "metadata.json"
    )

    if not metadata_path.exists():

        return None

    metadata = read_json(metadata_path)

    for key, value in expected_identity(
        row
    ).items():

        require(
            metadata.get(key) == value,
            f"Saved identity mismatch: {key}",
        )

    validate_metrics(metadata)

    if row["system"] == "combined_ab":

        for flag in [
            "weighted_mae_verified",
            "weighted_rmse_verified",
            "combined_row_coverage_verified",
        ]:

            require(
                metadata.get(flag) is True,
                f"Missing verification: {flag}",
            )

        for system in [
            "system_a",
            "system_b",
        ]:

            for metric in ERROR_METRICS:

                require(
                    math.isfinite(
                        float(
                            metadata[
                                f"{system}_{metric}"
                            ]
                        )
                    ),
                    "Invalid subgroup metric",
                )

    model_path = (
        ML_ROOT
        / metadata["model_relative_path"]
    )

    require(
        model_path.is_file(),
        f"Missing model: {model_path}",
    )

    require(
        model_path.stat().st_size > 0,
        "Empty model file",
    )

    require(
        sha256_file(model_path)
        == metadata["model_sha256"],
        "Saved model checksum mismatch",
    )

    require(
        metadata.get("model_load_verified")
        is True,
        "Model load verification missing",
    )

    return metadata


# ============================================================
# 11. REUSE PROGRESSIVE FULL-DATA REFERENCES
# ============================================================

def verify_reference(row):

    source = progressive_directory(row)

    model_path = source / "model.joblib"

    previous = read_json(
        source / "metadata.json"
    )

    features = parse_features(
        row["features"]
    )

    for column in GROUP_COLUMNS:

        require(
            previous[column] == row[column],
            f"Reference identity mismatch: {column}",
        )

    require(
        previous["features"] == features,
        "Reference feature mismatch",
    )

    require(
        previous["training_rows"]
        == int(row["full_training_rows"]),
        "Reference training count mismatch",
    )

    require(
        str(
            previous["training_mode"]
        ).lower() == "full",
        "Reference was not trained on full data",
    )

    require(
        previous["validation_mode"] == "full",
        "Reference validation mode mismatch",
    )

    require(
        previous["sampling_seed"]
        == SAMPLING_SEED,
        "Reference sampling seed mismatch",
    )

    require(
        previous.get("test_data_used", False)
        is False,
        "Unexpected reference test usage",
    )

    require(
        previous["evaluation_rows"]
        == int(row["evaluation_rows"]),
        "Reference validation count mismatch",
    )

    require(
        model_path.stat().st_size > 0,
        "Empty progressive reference model",
    )

    pipeline = joblib.load(model_path)

    require(
        hasattr(pipeline, "predict"),
        "Invalid reference pipeline",
    )

    metrics = evaluate_candidate(
        pipeline,
        row,
    )

    # Compare recalculated metrics against
    # the previously recorded results.

    for metric, tolerance in {
        "mae": 0.0001,
        "rmse": 0.0001,
        "r2": 0.00000001,
    }.items():

        difference = abs(
            float(metrics[metric])
            - float(previous[metric])
        )

        require(
            difference <= tolerance,
            f"Reference {metric} mismatch: "
            f"{difference}",
        )

    metadata = {
        **expected_identity(row),

        **metrics,

        "base_features": parse_features(
            row["base_features"]
        ),

        "removed_features": [],

        "training_seconds": previous.get(
            "training_seconds"
        ),

        "training_action": (
            "reused_progressive_reference"
        ),

        "model_relative_path": str(
            model_path.relative_to(ML_ROOT)
        ),

        "model_sha256": sha256_file(
            model_path
        ),

        "model_size_mb": (
            model_path.stat().st_size
            / 1024 ** 2
        ),

        "model_load_verified": True,

        "reference_metrics_verified": True,

        "deployment_validated": False,
    }

    write_json(
        output_directory(row)
        / "metadata.json",
        metadata,
    )

    del pipeline
    gc.collect()

    print("REFERENCE VERIFIED AND REUSED")

    return metadata


# ============================================================
# 12. TRAIN A REDUCED MODEL ON FULL DATA
# ============================================================

def train_reduced_candidate(row):

    require(
        args.allow_full,
        "Full-data training requires --allow-full",
    )

    features = parse_features(
        row["features"]
    )

    directory = output_directory(row)

    print("\nLoading full training dataset...")

    train = load_full_split(
        row["system"],
        row["method"],
        "train",
        features,
    )

    require(
        len(train)
        == int(row["full_training_rows"]),
        "Loaded training row count mismatch",
    )

    target = train[
        TARGET_COLUMN
    ].to_numpy(dtype=float)

    require(
        np.isfinite(target).all(),
        "Non-finite training target",
    )

    require(
        (target >= 0).all(),
        "Negative training target",
    )

    del target

    print("Training rows:", len(train))
    print("Features:", features)
    print("Training model...")

    # Preserve existing default hyperparameters.

    pipeline, training_seconds = fit_pipeline(
        train,
        features,
        row["model_name"],
    )

    del train
    gc.collect()

    print("Evaluating full validation split...")

    metrics = evaluate_candidate(
        pipeline,
        row,
    )

    metadata = {
        **expected_identity(row),

        **metrics,

        "base_features": parse_features(
            row["base_features"]
        ),

        "removed_features": parse_features(
            row["removed_features"]
        ),

        "training_seconds": training_seconds,

        "training_action": (
            "new_full_data_training"
        ),

        "hyperparameters": (
            pipeline.steps[-1][1].get_params()
        ),

        "deployment_validated": False,
    }

    save_model(
        directory,
        pipeline,
        json_safe(metadata),
    )

    del pipeline
    gc.collect()

    model_path = directory / "model.joblib"

    # Verify the newly saved model is loadable.

    loaded = joblib.load(model_path)

    require(
        hasattr(loaded, "predict"),
        "Saved model is not a prediction pipeline",
    )

    del loaded
    gc.collect()

    metadata = read_json(
        directory / "metadata.json"
    )

    metadata.update({
        "model_relative_path": str(
            model_path.relative_to(ML_ROOT)
        ),

        "model_sha256": sha256_file(
            model_path
        ),

        "model_load_verified": True,
    })

    write_json(
        directory / "metadata.json",
        metadata,
    )

    print("FULL-DATA MODEL SAVED AND VERIFIED")

    return metadata


# ============================================================
# 13. COMPARE FULL DATA AGAINST 400K
# ============================================================

def build_result(row, metadata):

    result = {
        **metadata,

        "source_stage": row["source_stage"],

        "mae_400k": float(
            row["mae_400k"]
        ),

        "rmse_400k": float(
            row["rmse_400k"]
        ),

        "r2_400k": float(
            row["r2_400k"]
        ),

        "high_latency_mae_400k": float(
            row["high_latency_mae_400k"]
        ),

        "training_rows_400k": 400000,
    }

    for metric in ERROR_METRICS:

        result[
            f"{metric}_full_vs_400k_difference"
        ] = (
            float(metadata[metric])
            - float(row[f"{metric}_400k"])
        )

        result[
            f"{metric}_full_vs_400k_pct"
        ] = percentage_change(
            metadata[metric],
            row[f"{metric}_400k"],
        )

    result["r2_full_vs_400k_difference"] = (
        float(metadata["r2"])
        - float(row["r2_400k"])
    )

    return result


# ============================================================
# 14. COMPARE REDUCED MODELS WITH FULL A00
# ============================================================

def compare_with_reference(
    result,
    reference,
):

    reasons = []

    prefixes = [""]

    if result["system"] == "combined_ab":

        prefixes.extend([
            "system_a_",
            "system_b_",
        ])

    for prefix in prefixes:

        for metric in ERROR_METRICS:

            key = prefix + metric

            change = percentage_change(
                result[key],
                reference[key],
            )

            result[
                f"reference_{key}_full"
            ] = reference[key]

            result[
                f"{key}_change_pct"
            ] = change

            limit = METRIC_LIMITS[metric]

            if (
                change is None
                or change > limit
            ):

                reasons.append(
                    f"{key} exceeded {limit}%"
                )

    result["r2_difference"] = (
        result["r2"]
        - reference["r2"]
    )

    result["full_data_eligible"] = (
        len(reasons) == 0
    )

    result["screening_reasons"] = reasons

    result["mae_improved_vs_full_reference"] = (
        result["mae"] < reference["mae"]
    )

    result["features_removed_count"] = (
        reference["feature_count"]
        - result["feature_count"]
    )

    return result


# ============================================================
# 15. GENERATE REPORTS AND PROGRESS SUMMARY
# ============================================================

def refresh_reports(completed):

    results = []

    missing = []

    for row in records:

        key = tuple(
            row[column]
            for column in KEY_COLUMNS
        )

        metadata = completed.get(key)

        if metadata is None:

            missing.append({
                column: row[column]
                for column in KEY_COLUMNS
            })

            continue

        results.append(
            build_result(row, metadata)
        )

    references = {
        group_key(result): result

        for result in results

        if result["variant"] == "A00"
    }

    compared = []

    for result in results:

        reference = references.get(
            group_key(result)
        )

        if reference is None:

            continue

        compared.append(
            compare_with_reference(
                result.copy(),
                reference,
            )
        )

    result_frame = pd.DataFrame(results)

    comparison_frame = pd.DataFrame(compared)

    if not result_frame.empty:

        write_csv(
            REPORT_ROOT
            / "full_data_results.csv",
            result_frame,
        )

    if not comparison_frame.empty:

        write_csv(
            REPORT_ROOT
            / "full_data_comparison.csv",
            comparison_frame,
        )

        eligible = comparison_frame.loc[
            comparison_frame[
                "full_data_eligible"
            ].eq(True)
        ].copy()

        write_csv(
            REPORT_ROOT
            / "eligible_full_data_candidates.csv",
            eligible,
        )

        rankings = comparison_frame.sort_values([
            "configuration",
            "mae",
            "rmse",
            "feature_count",
        ])

        write_csv(
            REPORT_ROOT
            / "full_data_rankings.csv",
            rankings,
        )

        eligible_reduced = int(
            (
                comparison_frame[
                    "full_data_eligible"
                ].eq(True)

                & comparison_frame[
                    "variant"
                ].ne("A00")
            ).sum()
        )

    else:

        eligible_reduced = 0

    reference_count = sum(
        result["variant"] == "A00"
        for result in results
    )

    reduced_count = (
        len(results) - reference_count
    )

    report = {
        "expected_total_candidates": 43,

        "expected_references": 24,

        "expected_new_models": 19,

        "completed_total_candidates": len(
            results
        ),

        "verified_references": reference_count,

        "completed_new_models": reduced_count,

        "missing_candidates_count": len(
            missing
        ),

        "missing_candidates": missing,

        "eligible_reduced_models": (
            eligible_reduced
        ),

        "all_full_data_runs_complete": (
            len(results) == 43
            and len(compared) == 43
        ),

        "validation_mode": "full",

        "test_data_used": False,

        "final_features_selected": False,

        "hyperparameter_tuning_completed": False,

        "deployment_validated": False,

        "input_signature": INPUT_SIGNATURE,

        "screening_thresholds_pct": (
            METRIC_LIMITS
        ),
    }

    write_json(
        REPORT_ROOT
        / "full_data_confirmation_summary.json",
        report,
    )

    print("\n" + "=" * 65)

    print(
        "Completed:",
        len(results),
        "/ 43",
    )

    print(
        "Verified references:",
        reference_count,
        "/ 24",
    )

    print(
        "New models:",
        reduced_count,
        "/ 19",
    )

    print(
        "Eligible reduced models:",
        eligible_reduced,
    )

    print("=" * 65)


# ============================================================
# 16. SELECT REQUESTED RUNS
# ============================================================

requested = candidates.copy()

filters = {
    "system": args.system,

    "method": args.method,

    "feature_set": args.family,

    "model_name": args.model,
}

for column, value in filters.items():

    if value is not None:

        requested = requested.loc[
            requested[column].eq(value)
        ]

if args.references_only:

    requested = requested.loc[
        requested["variant"].eq("A00")
    ]

require(
    not requested.empty,
    "No matching candidates",
)

# Process references before reduced candidates.

requested = requested.assign(
    execution_order=(
        requested["variant"].ne("A00")
        .astype(int)
    )
).sort_values([
    "execution_order",
    "full_training_rows",
    "system",
    "method",
    "feature_set",
    "model_name",
])

requested_records = requested.to_dict(
    "records"
)

completed = {}

print("Verifying previously completed artifacts...")

for row in records:

    metadata = get_completed_metadata(row)

    if metadata is not None:

        key = tuple(
            row[column]
            for column in KEY_COLUMNS
        )

        completed[key] = metadata

pending_reduced = [
    row

    for row in requested_records

    if row["variant"] != "A00"

    and tuple(
        row[column]
        for column in KEY_COLUMNS
    ) not in completed
]

require(
    not pending_reduced or args.allow_full,
    "Use --allow-full to authorize full-data training",
)

refresh_reports(completed)


# ============================================================
# 17. EXECUTE REQUESTED MODELS
# ============================================================

for index, row in enumerate(
    requested_records,
    start=1,
):

    print("\n" + "=" * 75)

    print(
        f"REQUESTED RUN "
        f"{index}/{len(requested_records)}"
    )

    print("Configuration:", row["configuration"])
    print("Feature family:", row["feature_set"])
    print("Algorithm:", row["model_name"])
    print("Variant:", row["variant"])

    key = tuple(
        row[column]
        for column in KEY_COLUMNS
    )

    if key in completed:

        print("SKIPPED: Verified completed model")

        continue

    verify_dataset_counts(row)

    if row["variant"] == "A00":

        verify_reference(row)

    else:

        reference_key = (
            *group_key(row),
            "A00",
        )

        require(
            reference_key in completed,
            "Full-data A00 must be verified first",
        )

        train_reduced_candidate(row)

    metadata = get_completed_metadata(row)

    require(
        metadata is not None,
        "Completed artifact verification failed",
    )

    completed[key] = metadata

    print("MAE:", metadata["mae"])
    print("RMSE:", metadata["rmse"])
    print("R2:", metadata["r2"])

    refresh_reports(completed)

    gc.collect()


# ============================================================
# 18. FINAL STATUS
# ============================================================

refresh_reports(completed)

requested_keys = {
    tuple(
        row[column]
        for column in KEY_COLUMNS
    )

    for row in requested_records
}

require(
    requested_keys.issubset(completed),
    "Some requested models are incomplete",
)

print("\nREQUESTED FULL-DATA RUNS COMPLETED")

print("Reports:", REPORT_ROOT)

print("Test dataset was not used.")

print("Final features have not been selected.")

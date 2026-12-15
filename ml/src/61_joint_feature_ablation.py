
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
    load_nested_sample,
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

CONFIRMATION_ROOT = (
    OPTIMIZATION_ROOT
    / "feature_confirmation"
    / "400000"
)

CANDIDATE_PATH = (
    CONFIRMATION_ROOT
    / "joint_ablation_candidates.csv"
)

COMPARISON_PATH = (
    CONFIRMATION_ROOT
    / "comparison_100k_vs_400k.csv"
)

CONFIRMATION_SUMMARY_PATH = (
    CONFIRMATION_ROOT
    / "confirmation_summary.json"
)

MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level_optimization"
    / "joint_feature_ablation"
)

REPORT_ROOT = (
    OPTIMIZATION_ROOT
    / "joint_feature_ablation"
    / "400000"
)

REPORT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. RESEARCH CONFIGURATION
# ============================================================

TRAINING_SIZE = 400000

JOINT_VERSION = 1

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

MODELS = [
    "random_forest",
    "xgboost",
]

GROUP_COLUMNS = [
    "system",
    "method",
    "feature_set",
    "model_name",
]

KEY_COLUMNS = GROUP_COLUMNS + [
    "joint_variant"
]

CPU_FEATURES = {
    "cpu_utilization_pct",
    "rolling_avg_cpu_5s",
}

HISTORICAL_FEATURES = {
    "rolling_avg_latency_5s",
    "p95_latency_5s",
    "p99_latency_5s",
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
    choices=MODELS,
)

parser.add_argument(
    "--force",
    action="store_true",
)

args = parser.parse_args()


# ============================================================
# 4. GENERAL HELPER FUNCTIONS
# ============================================================

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def parse_features(value):

    if isinstance(value, str):
        value = json.loads(value)

    if not isinstance(value, list):
        raise ValueError("Invalid feature list")

    if len(value) != len(set(value)):
        raise ValueError("Duplicate features")

    return value


def json_safe(value):

    if isinstance(value, dict):

        return {
            key: json_safe(item)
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

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            json_safe(data),
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(path)


def write_csv(path, records):

    frame = pd.DataFrame(records)

    for column in frame.columns:

        frame[column] = frame[column].map(
            lambda value: json.dumps(
                json_safe(value)
            )
            if isinstance(value, (list, dict))
            else value
        )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    frame.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(path)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def percentage_change(current, reference):

    if reference == 0:

        if current == 0:
            return 0.0

        return float("inf")

    return (
        (current - reference)
        / reference
        * 100
    )


def require(condition, message):

    if not condition:
        raise ValueError(message)


# ============================================================
# 5. LOAD AND VERIFY FILE 60 OUTPUTS
# ============================================================

for path in [
    CANDIDATE_PATH,
    COMPARISON_PATH,
    CONFIRMATION_SUMMARY_PATH,
]:

    if not path.is_file():
        raise FileNotFoundError(path)


confirmation = read_json(
    CONFIRMATION_SUMMARY_PATH
)

require(
    confirmation["exact_shortlist_match"] is True,
    "Original shortlist verification failed",
)

require(
    confirmation["verified_100k_results"] == 412,
    "Unexpected 100K result count",
)

require(
    confirmation["verified_400k_results"] == 70,
    "Unexpected 400K result count",
)

require(
    confirmation["test_data_used"] is False,
    "Unexpected test dataset usage",
)

candidates = pd.read_csv(
    CANDIDATE_PATH
)

comparison = pd.read_csv(
    COMPARISON_PATH
)

require(
    len(candidates)
    == confirmation["joint_candidate_count"],
    "Joint candidate count mismatch",
)

require(
    len(candidates) == 10,
    "Expected exactly 10 joint proposals",
)

require(
    not candidates.duplicated(KEY_COLUMNS).any(),
    "Duplicate joint candidate identities",
)

require(
    len(comparison) == 70,
    "Incorrect 400K comparison count",
)

require(
    not comparison.duplicated(
        GROUP_COLUMNS + ["variant"]
    ).any(),
    "Duplicate comparison identities",
)

require(
    candidates["training_rows"].eq(
        TRAINING_SIZE
    ).all(),
    "Incorrect training size",
)

require(
    candidates["status"].eq(
        "proposal_not_trained"
    ).all(),
    "Unexpected proposal status",
)

require(
    SAMPLING_SEED == 42,
    "Unexpected sampling seed",
)

THRESHOLDS = confirmation["thresholds"]

INPUT_SIGNATURE = {
    "candidate_sha256": sha256_file(
        CANDIDATE_PATH
    ),
    "comparison_sha256": sha256_file(
        COMPARISON_PATH
    ),
    "confirmation_sha256": sha256_file(
        CONFIRMATION_SUMMARY_PATH
    ),
}


# ============================================================
# 6. REFERENCE AND PARENT LOOKUP
# ============================================================

def get_group(candidate):

    group = comparison

    for column in GROUP_COLUMNS:

        group = group.loc[
            group[column].eq(candidate[column])
        ]

    return group


def get_variant(group, variant):

    matched = group.loc[
        group["variant"].eq(variant)
    ]

    require(
        len(matched) == 1,
        f"Invalid variant lookup: {variant}",
    )

    return matched.iloc[0]


def validate_candidate(candidate):

    system = candidate["system"]
    method = candidate["method"]
    family = candidate["feature_set"]
    model = candidate["model_name"]

    require(
        system in SYSTEMS
        and method in METHODS
        and family in FAMILIES
        and model in MODELS,
        "Invalid candidate identity",
    )

    base_features = parse_features(
        candidate["base_features"]
    )

    features = parse_features(
        candidate["features"]
    )

    removed_features = parse_features(
        candidate["removed_features"]
    )

    configured_features = list(
        get_feature_sets(system)[family]
    )

    require(
        base_features == configured_features,
        "Base features differ from ML configuration",
    )

    require(
        TARGET_COLUMN not in features,
        "Target leakage detected",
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
        len(features) == candidate["feature_count"],
        "Feature count mismatch",
    )

    require(
        "active_connections" in features,
        "Protected feature removed",
    )

    require(
        bool(set(features) & CPU_FEATURES),
        "All CPU features removed",
    )

    if (
        family == "F3_v2"
        and method == "unseen_experiments"
    ):

        require(
            bool(
                set(features)
                & HISTORICAL_FEATURES
            ),
            "All historical features removed",
        )

    group = get_group(candidate)

    reference = get_variant(
        group,
        "A00",
    )

    parent_1 = get_variant(
        group,
        candidate["parent_variant_1"],
    )

    parent_2 = get_variant(
        group,
        candidate["parent_variant_2"],
    )

    require(
        bool(parent_1["stable_eligible"])
        and bool(parent_2["stable_eligible"]),
        "Unstable parent candidate",
    )

    require(
        candidate["parent_variant_1"]
        != candidate["parent_variant_2"],
        "Identical parent variants",
    )

    expected_removal = set(
        parse_features(
            parent_1["removed_features_400k"]
        )
    ).union(
        parse_features(
            parent_2["removed_features_400k"]
        )
    )

    require(
        set(removed_features) == expected_removal,
        "Joint parent removal mismatch",
    )

    require(
        base_features == parse_features(
            reference["features_400k"]
        ),
        "Reference feature mismatch",
    )

    require(
        int(candidate["evaluation_rows"])
        == int(reference["evaluation_rows_400k"]),
        "Reference validation count mismatch",
    )

    require(
        math.isclose(
            float(candidate["reference_mae_400k"]),
            float(reference["mae_400k"]),
            rel_tol=1e-9,
            abs_tol=1e-8,
        ),
        "Reference MAE mismatch",
    )

    return features, reference, parent_1, parent_2


# ============================================================
# 7. MODEL AND REPORT DIRECTORIES
# ============================================================

def get_model_directory(candidate):

    return (
        MODEL_ROOT
        / candidate["system"]
        / candidate["method"]
        / str(TRAINING_SIZE)
        / candidate["feature_set"]
        / candidate["model_name"]
        / candidate["joint_variant"]
    )


def expected_identity(candidate, features):

    return {
        "joint_version": JOINT_VERSION,
        "system": candidate["system"],
        "method": candidate["method"],
        "configuration": candidate["configuration"],
        "feature_set": candidate["feature_set"],
        "model_name": candidate["model_name"],
        "joint_variant": candidate["joint_variant"],
        "parent_variant_1": candidate["parent_variant_1"],
        "parent_variant_2": candidate["parent_variant_2"],
        "features": features,
        "feature_count": len(features),
        "training_rows": TRAINING_SIZE,
        "sampling_seed": SAMPLING_SEED,
        "evaluation_rows": int(
            candidate["evaluation_rows"]
        ),
        "validation_mode": "full",
        "test_data_used": False,
        "input_signature": INPUT_SIGNATURE,
    }


# ============================================================
# 8. VALIDATE MODEL EVALUATION METRICS
# ============================================================

def validate_metrics(metrics):

    required = [
        "mae",
        "rmse",
        "r2",
        "high_latency_mae",
        "evaluation_rows",
    ]

    for key in required:

        require(
            key in metrics,
            f"Missing metric: {key}",
        )

        require(
            metrics[key] is not None
            and math.isfinite(float(metrics[key])),
            f"Invalid metric: {key}",
        )

    for key in [
        "mae",
        "rmse",
        "high_latency_mae",
    ]:

        require(
            metrics[key] >= 0,
            f"Negative metric: {key}",
        )

    require(
        metrics["evaluation_rows"] > 0,
        "No evaluation records",
    )


def evaluate_candidate(
    pipeline,
    candidate,
    features,
):

    system = candidate["system"]
    method = candidate["method"]

    metrics = evaluate_full_split(
        pipeline,
        system,
        method,
        "validation",
        features,
    )

    validate_metrics(metrics)

    require(
        metrics["evaluation_rows"]
        == int(candidate["evaluation_rows"]),
        "Incorrect validation row count",
    )

    if system != "combined_ab":

        return metrics

    subgroup_results = {}

    for source in [
        "system_a",
        "system_b",
    ]:

        subgroup = evaluate_full_split(
            pipeline,
            source,
            method,
            "validation",
            features,
        )

        validate_metrics(subgroup)

        expected_rows = count_rows(
            source,
            method,
            "validation",
        )

        require(
            subgroup["evaluation_rows"]
            == expected_rows,
            f"Incorrect subgroup count: {source}",
        )

        subgroup_results[source] = subgroup

        for key, value in subgroup.items():

            metrics[
                f"{source}_{key}"
            ] = value

    a = subgroup_results["system_a"]
    b = subgroup_results["system_b"]

    n_a = a["evaluation_rows"]
    n_b = b["evaluation_rows"]

    total = n_a + n_b

    require(
        total == metrics["evaluation_rows"],
        "Combined row coverage mismatch",
    )

    weighted_mae = (
        n_a * a["mae"]
        + n_b * b["mae"]
    ) / total

    weighted_rmse = math.sqrt(
        (
            n_a * a["rmse"] ** 2
            + n_b * b["rmse"] ** 2
        ) / total
    )

    require(
        math.isclose(
            weighted_mae,
            metrics["mae"],
            rel_tol=1e-6,
            abs_tol=1e-5,
        ),
        "Weighted MAE mismatch",
    )

    require(
        math.isclose(
            weighted_rmse,
            metrics["rmse"],
            rel_tol=1e-6,
            abs_tol=1e-5,
        ),
        "Weighted RMSE mismatch",
    )

    metrics["weighted_mae_verified"] = True
    metrics["weighted_rmse_verified"] = True
    metrics["combined_row_coverage_verified"] = True

    return metrics


# ============================================================
# 9. COMPARE JOINT MODEL AGAINST A00
# ============================================================

def compare_metrics(
    candidate,
    metrics,
    reference,
    parent_1,
    parent_2,
):

    limits = {
        "mae": THRESHOLDS["mae_pct"],
        "rmse": THRESHOLDS["rmse_pct"],
        "high_latency_mae": (
            THRESHOLDS["high_latency_mae_pct"]
        ),
    }

    if candidate["system"] == "combined_ab":

        for source in [
            "system_a",
            "system_b",
        ]:

            limits[f"{source}_mae"] = (
                THRESHOLDS["subgroup_mae_pct"]
            )

            limits[f"{source}_rmse"] = (
                THRESHOLDS["rmse_pct"]
            )

            limits[
                f"{source}_high_latency_mae"
            ] = THRESHOLDS[
                "high_latency_mae_pct"
            ]

    changes = {}

    rejection_reasons = []

    for metric, tolerance in limits.items():

        current = float(
            metrics[metric]
        )

        baseline = float(
            reference[f"{metric}_400k"]
        )

        change = percentage_change(
            current,
            baseline,
        )

        changes[f"reference_{metric}"] = (
            baseline
        )

        changes[f"{metric}_difference"] = (
            current - baseline
        )

        changes[f"{metric}_change_pct"] = (
            change
        )

        if (
            not math.isfinite(change)
            or change > tolerance
        ):

            rejection_reasons.append(
                f"{metric}: "
                f"{change:.4f}% > "
                f"{tolerance}%"
            )

    best_parent_mae = min(
        float(parent_1["mae_400k"]),
        float(parent_2["mae_400k"]),
    )

    changes["best_parent_mae"] = (
        best_parent_mae
    )

    changes["mae_difference_from_best_parent"] = (
        metrics["mae"] - best_parent_mae
    )

    changes["better_than_best_parent"] = (
        metrics["mae"] < best_parent_mae
    )

    changes["r2_difference"] = (
        metrics["r2"]
        - float(reference["r2_400k"])
    )

    changes["joint_eligible"] = (
        not rejection_reasons
    )

    changes["screening_reasons"] = (
        "; ".join(rejection_reasons)
    )

    return changes


# ============================================================
# 10. RESUME AND ARTIFACT VERIFICATION
# ============================================================

def get_completed_metadata(candidate):

    features, _, _, _ = validate_candidate(
        candidate
    )

    directory = get_model_directory(
        candidate
    )

    model_path = directory / "model.joblib"
    metadata_path = directory / "metadata.json"

    if not model_path.is_file():
        return None

    if not metadata_path.is_file():
        return None

    if model_path.stat().st_size == 0:
        return None

    try:

        metadata = read_json(metadata_path)

        expected = expected_identity(
            candidate,
            features,
        )

        for key, value in expected.items():

            if metadata.get(key) != value:
                return None

        validate_metrics(metadata)

        if metadata.get("model_sha256") != (
            sha256_file(model_path)
        ):
            return None

        if not isinstance(
            metadata.get("joint_eligible"),
            bool,
        ):
            return None

        if candidate["system"] == "combined_ab":

            for flag in [
                "weighted_mae_verified",
                "weighted_rmse_verified",
                "combined_row_coverage_verified",
            ]:

                if metadata.get(flag) is not True:
                    return None

            for source in [
                "system_a",
                "system_b",
            ]:

                subgroup = {
                    metric: metadata[
                        f"{source}_{metric}"
                    ]
                    for metric in [
                        "mae",
                        "rmse",
                        "r2",
                        "high_latency_mae",
                        "evaluation_rows",
                    ]
                }

                validate_metrics(subgroup)

        return metadata

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
    ):

        return None


# ============================================================
# 11. REFRESH GLOBAL REPORTS
# ============================================================

def refresh_reports():

    records = []

    missing = []

    for candidate in candidates.to_dict(
        "records"
    ):

        metadata = get_completed_metadata(
            candidate
        )

        if metadata is None:

            missing.append({
                key: candidate[key]
                for key in KEY_COLUMNS
            })

        else:

            records.append(metadata)

    write_csv(
        REPORT_ROOT / "joint_ablation_results.csv",
        records,
    )

    if records:

        frame = pd.DataFrame(records)

        ranked = frame.sort_values([
            "configuration",
            "mae",
            "rmse",
            "feature_count",
        ])

        write_csv(
            REPORT_ROOT / "joint_ablation_rankings.csv",
            ranked.to_dict("records"),
        )

        eligible = frame.loc[
            frame["joint_eligible"]
        ]

        write_csv(
            REPORT_ROOT / "eligible_joint_candidates.csv",
            eligible.to_dict("records"),
        )

        eligible_count = len(eligible)

        improved_parent_count = int(
            frame["better_than_best_parent"].sum()
        )

    else:

        eligible_count = 0
        improved_parent_count = 0

    summary = {
        "joint_version": JOINT_VERSION,
        "expected_models": len(candidates),
        "completed_models": len(records),
        "missing_models": len(missing),
        "eligible_joint_models": eligible_count,
        "better_than_best_parent_count": (
            improved_parent_count
        ),
        "missing_candidates": missing,
        "all_joint_runs_complete": (
            len(missing) == 0
        ),
        "training_rows_per_model": TRAINING_SIZE,
        "sampling_seed": SAMPLING_SEED,
        "validation_mode": "full",
        "test_data_used": False,
        "final_features_selected": False,
        "hyperparameter_tuning_completed": False,
        "deployment_validated": False,
        "input_signature": INPUT_SIGNATURE,
    }

    write_json(
        REPORT_ROOT / "joint_ablation_summary.json",
        summary,
    )

    return summary


# ============================================================
# 12. TRAIN ONE JOINT CANDIDATE
# ============================================================

def train_candidate(candidate):

    (
        features,
        reference,
        parent_1,
        parent_2,
    ) = validate_candidate(candidate)

    system = candidate["system"]
    method = candidate["method"]
    model_name = candidate["model_name"]

    model_directory = get_model_directory(
        candidate
    )

    total_rows = count_rows(
        system,
        method,
        "train",
    )

    require(
        total_rows >= TRAINING_SIZE,
        "Insufficient training rows",
    )

    validation_rows = count_rows(
        system,
        method,
        "validation",
    )

    require(
        validation_rows
        == int(candidate["evaluation_rows"]),
        "Validation dataset count changed",
    )

    print()
    print("Configuration:", candidate["configuration"])
    print("System:", system)
    print("Method:", method)
    print("Family:", candidate["feature_set"])
    print("Algorithm:", model_name)
    print("Joint variant:", candidate["joint_variant"])
    print("Parents:", candidate["parent_variant_1"],
          candidate["parent_variant_2"])
    print("Removed features:", candidate["removed_features"])
    print("Remaining features:", len(features))

    existing = get_completed_metadata(
        candidate
    )

    if existing is not None and not args.force:

        print("SKIPPED: Verified completed model")

        return

    train = None
    pipeline = None
    loaded_model = None

    try:

        print("Loading deterministic 400K sample...")

        train = load_nested_sample(
            system,
            method,
            features,
            TRAINING_SIZE,
            seed=SAMPLING_SEED,
        )

        require(
            len(train) == TRAINING_SIZE,
            "Incorrect sampled training size",
        )

        target = train[
            TARGET_COLUMN
        ].to_numpy(dtype=float)

        require(
            np.isfinite(target).all(),
            "Invalid target values",
        )

        require(
            (target >= 0).all(),
            "Negative target values",
        )

        print("Training model...")

        pipeline, training_seconds = fit_pipeline(
            train,
            features,
            model_name,
        )

        # Release the training frame before evaluation.
        del train
        train = None

        gc.collect()

        print("Evaluating full validation dataset...")

        metrics = evaluate_candidate(
            pipeline,
            candidate,
            features,
        )

        changes = compare_metrics(
            candidate,
            metrics,
            reference,
            parent_1,
            parent_2,
        )

        estimator = pipeline.steps[-1][1]

        metadata = {
            **expected_identity(
                candidate,
                features,
            ),
            "base_features": parse_features(
                candidate["base_features"]
            ),
            "removed_features": parse_features(
                candidate["removed_features"]
            ),
            "training_mode": str(TRAINING_SIZE),
            "full_training_rows": total_rows,
            "training_seconds": training_seconds,
            "hyperparameters": (
                estimator.get_params()
            ),
            "deployment_validated": False,
            **metrics,
            **changes,
        }

        metadata = json_safe(metadata)

        save_model(
            model_directory,
            pipeline,
            metadata,
        )

        model_path = (
            model_directory / "model.joblib"
        )

        metadata_path = (
            model_directory / "metadata.json"
        )

        # Release original model before checking
        # whether the saved model can be loaded.
        del pipeline
        pipeline = None

        gc.collect()

        loaded_model = joblib.load(model_path)

        require(
            hasattr(loaded_model, "predict"),
            "Saved model is not loadable",
        )

        del loaded_model
        loaded_model = None

        saved_metadata = read_json(
            metadata_path
        )

        saved_metadata["model_sha256"] = (
            sha256_file(model_path)
        )

        saved_metadata["model_load_verified"] = True

        write_json(
            metadata_path,
            saved_metadata,
        )

        require(
            get_completed_metadata(candidate)
            is not None,
            "Saved artifact verification failed",
        )

        print()
        print(
            f"Validation MAE: "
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

        print(
            f"MAE change from A00: "
            f"{changes['mae_change_pct']:+.4f}%"
        )

        print(
            "Better than best parent:",
            changes["better_than_best_parent"],
        )

        print(
            "Joint eligible:",
            changes["joint_eligible"],
        )

        print(
            "Screening reasons:",
            changes["screening_reasons"],
        )

        print(
            f"Training time: "
            f"{training_seconds:.2f} seconds"
        )

        print(
            "Saved model:",
            model_directory,
        )

    finally:

        del train
        del pipeline
        del loaded_model

        gc.collect()


# ============================================================
# 13. FILTER REQUESTED CANDIDATES
# ============================================================

selected = candidates.copy()

filters = {
    "system": args.system,
    "method": args.method,
    "feature_set": args.family,
    "model_name": args.model,
}

for column, value in filters.items():

    if value is not None:

        selected = selected.loc[
            selected[column].eq(value)
        ]

require(
    not selected.empty,
    "No joint candidates match the requested filters",
)


# ============================================================
# 14. MAIN EXECUTION
# ============================================================

print("=" * 75)
print("JOINT FEATURE ABLATION")
print("=" * 75)

print("Total planned candidates:", len(candidates))
print("Requested candidates:", len(selected))
print("Training rows:", TRAINING_SIZE)
print("Sampling seed:", SAMPLING_SEED)
print("Validation mode: Full")
print("Test dataset used: False")

# Verify every proposal before training.
for candidate in candidates.to_dict("records"):

    validate_candidate(candidate)

initial_summary = refresh_reports()

print(
    "Previously completed models:",
    initial_summary["completed_models"],
)

for index, candidate in enumerate(
    selected.to_dict("records"),
    start=1,
):

    print()
    print("-" * 75)

    print(
        f"Requested run "
        f"{index}/{len(selected)}"
    )

    train_candidate(candidate)

    summary = refresh_reports()

    print(
        "Overall completed:",
        f"{summary['completed_models']}"
        f"/{summary['expected_models']}",
    )


# ============================================================
# 15. FINAL VERIFICATION
# ============================================================

summary = refresh_reports()

requested_complete = all(
    get_completed_metadata(candidate)
    is not None
    for candidate in selected.to_dict("records")
)

require(
    requested_complete,
    "Some requested candidates are incomplete",
)

print()
print("=" * 75)
print("REQUESTED JOINT FEATURE ABLATION COMPLETED")
print("=" * 75)

print(json.dumps(summary, indent=4))

print()
print("Requested runs complete:", requested_complete)

print(
    "All joint runs complete:",
    summary["all_joint_runs_complete"],
)

print("Report directory:", REPORT_ROOT)
print("Test dataset was not used.")
print("Final features have not been selected.")
print("Deployment has not been validated.")

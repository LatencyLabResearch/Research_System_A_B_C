
import argparse
import gc
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from request_ml_training_config import (
    SAMPLING_SEED,
    TARGET_COLUMN,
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


# ==========================================================
# 1. PATH CONFIGURATION
# ==========================================================

ML_ROOT = Path(__file__).resolve().parents[1]

OPT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_optimization"
)

INPUT_ROOT = OPT_ROOT / "tuning_analysis"

TUNING_ROOT = (
    OPT_ROOT / "hyperparameter_tuning_v2"
)

REPORT_ROOT = (
    OPT_ROOT / "tuned_training_size_confirmation"
)

MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level_optimization"
    / "tuned_training_size_confirmation"
)

REPORT_ROOT.mkdir(parents=True, exist_ok=True)
MODEL_ROOT.mkdir(parents=True, exist_ok=True)

VERSION = 1

EXPECTED_REFERENCES = 12
EXPECTED_NEW_RUNS = 30
EXPECTED_TOTAL = 42

THRESHOLDS = {
    "mae": 1.0,
    "rmse": 3.0,
    "high_latency_mae": 3.0,
}

METRICS = [
    "mae",
    "rmse",
    "high_latency_mae",
]

SYSTEMS = [
    "system_a",
    "system_b",
    "combined_ab",
]

METHODS = [
    "within_experiment",
    "unseen_experiments",
]

MODELS = [
    "random_forest",
    "xgboost",
]

CONFIGURATIONS = {
    ("system_a", "unseen_experiments"): "AU",
    ("system_a", "within_experiment"): "AW",
    ("system_b", "unseen_experiments"): "BU",
    ("system_b", "within_experiment"): "BW",
    ("combined_ab", "unseen_experiments"): "CU",
    ("combined_ab", "within_experiment"): "CW",
}


# ==========================================================
# 2. COMMAND-LINE ARGUMENTS
# ==========================================================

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
    "--model",
    choices=MODELS,
)

parser.add_argument(
    "--size",
    help="Training row count, all, or full",
    default="all",
)

parser.add_argument(
    "--references-only",
    action="store_true",
)

parser.add_argument(
    "--allow-full",
    action="store_true",
)

parser.add_argument(
    "--force",
    action="store_true",
)

args = parser.parse_args()

if args.size not in {"all", "full"}:
    try:
        requested_size = int(args.size)

        if requested_size <= 0:
            raise ValueError

    except ValueError:
        parser.error(
            "--size must be a positive integer, "
            "'all', or 'full'"
        )


# ==========================================================
# 3. HELPER FUNCTIONS
# ==========================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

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

        if not np.isfinite(value):
            return None

    return value


def write_json(path, value):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    temporary.write_text(
        json.dumps(
            json_safe(value),
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


def write_csv(path, records):

    temporary = path.with_suffix(
        path.suffix + ".tmp"
    )

    pd.DataFrame(records).to_csv(
        temporary,
        index=False,
    )

    temporary.replace(path)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def as_bool(value):

    return str(value).strip().lower() == "true"


def relative_path(path):

    return path.relative_to(
        ML_ROOT
    ).as_posix()


def pct_change(candidate, reference):

    require(
        np.isfinite(candidate)
        and np.isfinite(reference)
        and reference > 0,
        "Invalid comparison metric",
    )

    return (
        (candidate - reference)
        / reference
    ) * 100.0


def compare_metrics(candidate, reference):

    changes = {
        metric: pct_change(
            float(candidate[metric]),
            float(reference[metric]),
        )
        for metric in METRICS
    }

    passed = all(
        changes[metric]
        <= THRESHOLDS[metric] + 1e-9
        for metric in METRICS
    )

    return changes, passed


def verify_equal_metrics(actual, expected):

    for metric in METRICS + ["r2"]:

        tolerance = (
            1e-8 if metric == "r2" else 1e-4
        )

        require(
            np.isclose(
                float(actual[metric]),
                float(expected[metric]),
                atol=tolerance,
                rtol=1e-8,
            ),
            f"Metric verification failed: {metric}",
        )

    require(
        int(actual["evaluation_rows"])
        == int(expected["evaluation_rows"]),
        "Validation row count mismatch",
    )


# ==========================================================
# 4. LOAD AND VERIFY FILE 66 INPUTS
# ==========================================================

print("=" * 75)
print("TUNED TRAINING-SIZE CONFIRMATION")
print("=" * 75)

summary_path = (
    INPUT_ROOT / "tuning_analysis_summary.json"
)

plan_path = (
    INPUT_ROOT / "proposed_training_size_plan.csv"
)

shortlist_path = (
    INPUT_ROOT
    / "training_size_confirmation_candidates.csv"
)

for path in [
    summary_path,
    plan_path,
    shortlist_path,
]:

    require(
        path.is_file(),
        f"Missing File 66 input: {path}",
    )

summary = read_json(summary_path)

require(
    summary["source_tuning_version"] == 2,
    "Expected V2 tuning results",
)

require(
    summary["report_verification_completed"] is True,
    "File 66 verification is incomplete",
)

require(
    summary[
        "comparison_against_tuned_separate_models_completed"
    ] is True,
    "Combined model analysis incomplete",
)

require(
    summary["test_data_used"] is False,
    "Test data usage detected",
)

require(
    summary["screening_thresholds_pct"]
    == THRESHOLDS,
    "Screening thresholds changed",
)

require(
    summary["proposed_new_training_runs"]
    == EXPECTED_NEW_RUNS,
    "Unexpected proposed training count",
)

# Verify that File 65 V2 reports have not changed
# since File 66 was executed.

for filename, expected_hash in (
    summary["input_signature"].items()
):

    path = TUNING_ROOT / filename

    require(
        path.is_file(),
        f"Missing upstream report: {filename}",
    )

    require(
        sha256_file(path) == expected_hash,
        f"Upstream report changed: {filename}",
    )

plan = pd.read_csv(plan_path)
shortlist = pd.read_csv(shortlist_path)

require(
    len(plan) == EXPECTED_TOTAL,
    "Expected 42 planned records",
)

require(
    len(shortlist) == EXPECTED_REFERENCES,
    "Expected 12 shortlisted candidates",
)

require(
    plan["action"].eq(
        "reuse_existing_reference"
    ).sum() == EXPECTED_REFERENCES,
    "Incorrect reference count",
)

require(
    plan["action"].eq(
        "proposed_new_training"
    ).sum() == EXPECTED_NEW_RUNS,
    "Incorrect new training count",
)

require(
    not plan.duplicated([
        "configuration",
        "model_name",
        "trial_id",
        "proposed_training_rows",
    ]).any(),
    "Duplicate planned experiments",
)

INPUT_SIGNATURE = {
    "analysis_summary_sha256":
        sha256_file(summary_path),

    "training_plan_sha256":
        sha256_file(plan_path),

    "shortlist_sha256":
        sha256_file(shortlist_path),

    "script_sha256":
        sha256_file(Path(__file__).resolve()),
}

# Existing combined subgroup metrics.

original_subgroups = pd.read_csv(
    TUNING_ROOT / "tuning_subgroup_results.csv"
)

# Original File 65 comparison records.

tuning_results = pd.read_csv(
    TUNING_ROOT / "tuning_results.csv"
)


# ==========================================================
# 5. VERIFY TRAINING PLAN AND DATASET COUNTS
# ==========================================================

dataset_counts = {}

for system in SYSTEMS:

    for method in METHODS:

        dataset_counts[(system, method)] = {
            "train": count_rows(
                system,
                method,
                "train",
            ),
            "validation": count_rows(
                system,
                method,
                "validation",
            ),
        }

for _, row in plan.iterrows():

    system = row["system"]
    method = row["method"]

    require(
        CONFIGURATIONS[(system, method)]
        == row["configuration"],
        "Configuration mismatch",
    )

    current_rows = int(row["training_rows"])
    proposed_rows = int(
        row["proposed_training_rows"]
    )
    full_rows = int(row["full_training_rows"])

    require(
        full_rows
        == dataset_counts[(system, method)]["train"],
        "Training dataset count changed",
    )

    require(
        int(row["evaluation_rows"])
        == dataset_counts[
            (system, method)
        ]["validation"],
        "Validation dataset count changed",
    )

    require(
        current_rows <= proposed_rows <= full_rows,
        "Invalid proposed training size",
    )

    if row["action"] == "reuse_existing_reference":

        require(
            proposed_rows == current_rows,
            "Reference training size mismatch",
        )

    else:

        require(
            proposed_rows > current_rows,
            "New size must exceed reference size",
        )

    require(
        (
            str(row["proposed_training_mode"])
            == "full"
        ) == (proposed_rows == full_rows),
        "Training mode mismatch",
    )

    features = json.loads(row["features"])

    require(
        len(features)
        == int(row["feature_count"]),
        "Feature count mismatch",
    )

    require(
        len(features) == len(set(features)),
        "Duplicate features",
    )

    require(
        TARGET_COLUMN not in features,
        "Target leakage detected",
    )

    require(
        not as_bool(row["test_data_used"]),
        "Test data usage detected",
    )

    source = tuning_results[
        (
            tuning_results["configuration"]
            == row["configuration"]
        )
        & (
            tuning_results["model_name"]
            == row["model_name"]
        )
        & (
            tuning_results["trial_id"]
            == row["trial_id"]
        )
    ]

    require(
        len(source) == 1,
        "Missing original tuning candidate",
    )

    source = source.iloc[0]

    for column in [
        "features",
        "hyperparameters",
        "model_relative_path",
        "model_sha256",
    ]:

        require(
            str(row[column]) == str(source[column]),
            f"Candidate mismatch: {column}",
        )

    require(
        int(source["training_rows"])
        == current_rows,
        "Original training size mismatch",
    )

    verify_equal_metrics(row, source)

print("File 66 training plan verified.")
print("All training and validation counts verified.")


# ==========================================================
# 6. EXPERIMENT IDENTITY AND PATHS
# ==========================================================

def get_identity(row):

    return {
        "confirmation_version": VERSION,

        "input_signature": INPUT_SIGNATURE,

        "system": row["system"],
        "method": row["method"],

        "configuration": row["configuration"],

        "model_name": row["model_name"],
        "feature_set": row["feature_set"],
        "variant": row["variant"],

        "source_trial_id": row["trial_id"],

        "features": json.loads(row["features"]),

        "feature_count": int(
            row["feature_count"]
        ),

        "reference_training_rows": int(
            row["training_rows"]
        ),

        "training_rows": int(
            row["proposed_training_rows"]
        ),

        "full_training_rows": int(
            row["full_training_rows"]
        ),

        "training_mode": str(
            row["proposed_training_mode"]
        ),

        "source_model_sha256":
            row["model_sha256"],

        "source_model_relative_path":
            row["model_relative_path"],

        "source_hyperparameters":
            json_safe(
                json.loads(row["hyperparameters"])
            ),

        "action": row["action"],

        "sampling_seed": SAMPLING_SEED,

        "validation_mode": "full",

        "test_data_used": False,
    }


def get_directory(row):

    size_label = (
        "full"
        if str(row["proposed_training_mode"])
        == "full"
        else str(
            int(row["proposed_training_rows"])
        )
    )

    return (
        MODEL_ROOT
        / row["system"]
        / row["method"]
        / row["model_name"]
        / row["trial_id"]
        / size_label
    )


def get_metadata_path(row):

    return (
        get_directory(row) / "metadata.json"
    )


# ==========================================================
# 7. VERIFY SAVED EXPERIMENTS FOR RESUME
# ==========================================================

def verify_existing(row):

    metadata_path = get_metadata_path(row)

    if not metadata_path.is_file():
        return None

    try:

        metadata = read_json(metadata_path)

        identity = get_identity(row)

        for key, value in identity.items():

            require(
                metadata.get(key) == value,
                f"Saved identity mismatch: {key}",
            )

        require(
            metadata["model_load_verified"] is True,
            "Saved model was not verified",
        )

        model_path = (
            ML_ROOT
            / metadata["model_relative_path"]
        )

        require(
            model_path.is_file(),
            "Saved model missing",
        )

        require(
            sha256_file(model_path)
            == metadata["model_sha256"],
            "Saved model checksum mismatch",
        )

        return metadata

    except (
        RuntimeError,
        KeyError,
        ValueError,
        OSError,
        TypeError,
    ) as error:

        print(
            "Existing result failed verification:",
            error,
        )

        return None


# ==========================================================
# 8. MODEL AND HYPERPARAMETER VERIFICATION
# ==========================================================

def get_estimator(pipeline):

    return pipeline.steps[-1][1]


def verify_pipeline(pipeline, features, model_name):

    require(
        hasattr(pipeline, "feature_names_in_"),
        "Pipeline feature names missing",
    )

    require(
        list(pipeline.feature_names_in_)
        == features,
        "Pipeline feature order mismatch",
    )

    estimator = get_estimator(pipeline)

    expected_class = {
        "random_forest": "RandomForestRegressor",
        "xgboost": "XGBRegressor",
    }[model_name]

    require(
        estimator.__class__.__name__
        == expected_class,
        "Estimator class mismatch",
    )

    require(
        estimator.get_params().get("random_state")
        == SAMPLING_SEED,
        "Random seed mismatch",
    )


def load_source_model(row):

    model_path = (
        ML_ROOT / row["model_relative_path"]
    )

    require(
        model_path.is_file(),
        f"Source model missing: {model_path}",
    )

    require(
        sha256_file(model_path)
        == row["model_sha256"],
        "Source model checksum mismatch",
    )

    pipeline = joblib.load(model_path)

    features = json.loads(row["features"])

    verify_pipeline(
        pipeline,
        features,
        row["model_name"],
    )

    actual_parameters = json_safe(
        get_estimator(pipeline).get_params()
    )

    recorded_parameters = json_safe(
        json.loads(row["hyperparameters"])
    )

    for key, value in recorded_parameters.items():

        require(
            key in actual_parameters
            and actual_parameters[key] == value,
            f"Source hyperparameter mismatch: {key}",
        )

    return pipeline


# ==========================================================
# 9. FULL VALIDATION AND SUBGROUP EVALUATION
# ==========================================================

def evaluate_candidate(pipeline, row, features):

    overall = evaluate_full_split(
        pipeline,
        row["system"],
        row["method"],
        "validation",
        features,
    )

    overall = json_safe(overall)

    require(
        int(overall["evaluation_rows"])
        == int(row["evaluation_rows"]),
        "Full validation count mismatch",
    )

    subgroup_metrics = []

    if row["system"] == "combined_ab":

        for evaluation_system in [
            "system_a",
            "system_b",
        ]:

            metrics = evaluate_full_split(
                pipeline,
                evaluation_system,
                row["method"],
                "validation",
                features,
            )

            metrics = json_safe(metrics)

            require(
                int(metrics["evaluation_rows"])
                == dataset_counts[
                    (
                        evaluation_system,
                        row["method"],
                    )
                ]["validation"],
                "Subgroup validation count mismatch",
            )

            metrics["evaluation_system"] = (
                evaluation_system
            )

            subgroup_metrics.append(metrics)

        weights = np.array([
            item["evaluation_rows"]
            for item in subgroup_metrics
        ])

        mae_values = np.array([
            item["mae"]
            for item in subgroup_metrics
        ])

        rmse_values = np.array([
            item["rmse"]
            for item in subgroup_metrics
        ])

        pooled_mae = np.average(
            mae_values,
            weights=weights,
        )

        pooled_rmse = np.sqrt(
            np.average(
                rmse_values ** 2,
                weights=weights,
            )
        )

        require(
            int(weights.sum())
            == int(overall["evaluation_rows"]),
            "Combined validation count mismatch",
        )

        require(
            np.isclose(
                pooled_mae,
                overall["mae"],
                atol=1e-4,
                rtol=1e-8,
            ),
            "Combined MAE verification failed",
        )

        require(
            np.isclose(
                pooled_rmse,
                overall["rmse"],
                atol=1e-4,
                rtol=1e-8,
            ),
            "Combined RMSE verification failed",
        )

    for metrics in [overall] + subgroup_metrics:

        for metric in METRICS + ["r2"]:

            require(
                metrics[metric] is not None
                and np.isfinite(metrics[metric]),
                f"Invalid metric: {metric}",
            )

    return overall, subgroup_metrics


# ==========================================================
# 10. COMPARE AGAINST SELECTED REFERENCE
# ==========================================================

def screen_candidate(row, overall, subgroups):

    changes, passed = compare_metrics(
        overall,
        row,
    )

    subgroup_comparisons = []

    for subgroup in subgroups:

        reference = original_subgroups[
            (
                original_subgroups["configuration"]
                == row["configuration"]
            )
            & (
                original_subgroups["model_name"]
                == row["model_name"]
            )
            & (
                original_subgroups["trial_id"]
                == row["trial_id"]
            )
            & (
                original_subgroups["evaluation_system"]
                == subgroup["evaluation_system"]
            )
        ]

        require(
            len(reference) == 1,
            "Original subgroup reference missing",
        )

        reference = reference.iloc[0]

        subgroup_changes, subgroup_passed = (
            compare_metrics(
                subgroup,
                reference,
            )
        )

        passed = passed and subgroup_passed

        subgroup_comparisons.append({
            "evaluation_system":
                subgroup["evaluation_system"],

            "metric_changes_pct":
                subgroup_changes,

            "screen_passed":
                subgroup_passed,
        })

    return {
        "overall_metric_changes_pct": changes,
        "subgroup_comparisons":
            subgroup_comparisons,

        "own_reference_eligible":
            bool(passed),
    }


# ==========================================================
# 11. REUSE AND REVERIFY EXISTING REFERENCES
# ==========================================================

def verify_reference(row):

    print("Loading existing reference model...")

    pipeline = load_source_model(row)

    features = json.loads(row["features"])

    overall, subgroups = evaluate_candidate(
        pipeline,
        row,
        features,
    )

    verify_equal_metrics(
        overall,
        row,
    )

    for subgroup in subgroups:

        reference = original_subgroups[
            (
                original_subgroups["configuration"]
                == row["configuration"]
            )
            & (
                original_subgroups["model_name"]
                == row["model_name"]
            )
            & (
                original_subgroups["trial_id"]
                == row["trial_id"]
            )
            & (
                original_subgroups["evaluation_system"]
                == subgroup["evaluation_system"]
            )
        ]

        require(
            len(reference) == 1,
            "Missing reference subgroup",
        )

        verify_equal_metrics(
            subgroup,
            reference.iloc[0],
        )

    metadata = get_identity(row)

    metadata.update({
        "model_relative_path":
            row["model_relative_path"],

        "model_sha256":
            row["model_sha256"],

        "hyperparameters":
            json_safe(
                get_estimator(pipeline).get_params()
            ),

        "metrics": overall,

        "subgroup_metrics": subgroups,

        "screening": screen_candidate(
            row,
            overall,
            subgroups,
        ),

        "training_seconds": 0.0,

        "new_model_trained": False,

        "model_load_verified": True,

        "deployment_validated": False,
    })

    write_json(
        get_metadata_path(row),
        metadata,
    )

    del pipeline
    gc.collect()

    return metadata


# ==========================================================
# 12. TRAIN AT A LARGER DATASET SIZE
# ==========================================================

def train_candidate(row):

    identity = get_identity(row)

    features = identity["features"]

    rows = identity["training_rows"]

    # Read the actual fitted estimator's parameters.
    # This preserves the selected source configuration.

    source_pipeline = load_source_model(row)

    parameters = (
        get_estimator(source_pipeline)
        .get_params()
    )

    expected_parameters = json_safe(parameters)

    del source_pipeline
    gc.collect()

    print("Loading training records...")

    if identity["training_mode"] == "full":

        require(
            args.allow_full,
            "Full training requires --allow-full",
        )

        train = load_full_split(
            row["system"],
            row["method"],
            "train",
            features,
        )

    else:

        train = load_nested_sample(
            row["system"],
            row["method"],
            features,
            max_rows=rows,
            seed=SAMPLING_SEED,
        )

    require(
        len(train) == rows,
        "Loaded training row count mismatch",
    )

    print("Training records:", len(train))
    print("Features:", len(features))

    # Keep a small sample for saved-model verification.

    smoke_sample = (
        train[features].head(5).copy()
    )

    pipeline, training_seconds = fit_pipeline(
        train,
        features,
        row["model_name"],
        parameters={
            key: value
            for key, value in parameters.items()
            if value is not None
        },
    )

    verify_pipeline(
        pipeline,
        features,
        row["model_name"],
    )

    actual_parameters = json_safe(
        get_estimator(pipeline).get_params()
    )

    require(
        actual_parameters == expected_parameters,
        "Hyperparameters changed during training",
    )

    # Release training data before validation.

    del train
    gc.collect()

    print("Evaluating full validation dataset...")

    overall, subgroups = evaluate_candidate(
        pipeline,
        row,
        features,
    )

    screening = screen_candidate(
        row,
        overall,
        subgroups,
    )

    metadata = dict(identity)

    metadata.update({
        "hyperparameters":
            actual_parameters,

        "metrics": overall,

        "subgroup_metrics": subgroups,

        "screening": screening,

        "training_seconds":
            float(training_seconds),

        "new_model_trained": True,

        "model_load_verified": False,

        "deployment_validated": False,
    })

    directory = get_directory(row)

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save using our existing model utility.

    save_model(
        directory,
        pipeline,
        json_safe(metadata),
    )

    model_path = directory / "model.joblib"

    require(
        model_path.is_file(),
        "Model save failed",
    )

    del pipeline
    gc.collect()

    # Reload the saved model to verify persistence.

    loaded = joblib.load(model_path)

    verify_pipeline(
        loaded,
        features,
        row["model_name"],
    )

    require(
        json_safe(
            get_estimator(loaded).get_params()
        ) == expected_parameters,
        "Saved model hyperparameters changed",
    )

    predictions = np.asarray(
        loaded.predict(smoke_sample),
        dtype=float,
    )

    require(
        len(predictions) == len(smoke_sample),
        "Prediction count mismatch",
    )

    require(
        np.isfinite(predictions).all(),
        "Saved model produced invalid predictions",
    )

    del loaded
    del smoke_sample
    gc.collect()

    # Preserve metadata fields added by save_model.

    saved_metadata = read_json(
        directory / "metadata.json"
    )

    saved_metadata.update(metadata)

    saved_metadata.update({
        "model_relative_path":
            relative_path(model_path),

        "model_sha256":
            sha256_file(model_path),

        "model_load_verified": True,
    })

    write_json(
        directory / "metadata.json",
        saved_metadata,
    )

    print(
        "MAE:", overall["mae"],
        "| RMSE:", overall["rmse"],
        "| R2:", overall["r2"],
    )

    print(
        "Own reference eligible:",
        screening["own_reference_eligible"],
    )

    return saved_metadata


# ==========================================================
# 13. REBUILD GLOBAL REPORTS
# ==========================================================

def refresh_reports():

    records = []
    subgroup_records = []
    missing_records = []

    for _, row in plan.iterrows():

        metadata = verify_existing(row)

        if metadata is None:

            missing_records.append({
                "configuration":
                    row["configuration"],

                "model_name":
                    row["model_name"],

                "source_trial_id":
                    row["trial_id"],

                "training_rows": int(
                    row["proposed_training_rows"]
                ),

                "action": row["action"],
            })

            continue

        record = {
            "configuration":
                metadata["configuration"],

            "system": metadata["system"],

            "method": metadata["method"],

            "model_name":
                metadata["model_name"],

            "feature_set":
                metadata["feature_set"],

            "variant": metadata["variant"],

            "source_trial_id":
                metadata["source_trial_id"],

            "features": json.dumps(
                metadata["features"]
            ),

            "feature_count":
                metadata["feature_count"],

            "hyperparameters": json.dumps(
                metadata["hyperparameters"],
                sort_keys=True,
            ),

            "reference_training_rows":
                metadata["reference_training_rows"],

            "training_rows":
                metadata["training_rows"],

            "full_training_rows":
                metadata["full_training_rows"],

            "training_mode":
                metadata["training_mode"],

            "training_seconds":
                metadata["training_seconds"],

            "action": metadata["action"],

            "model_relative_path":
                metadata["model_relative_path"],

            "model_sha256":
                metadata["model_sha256"],

            "model_load_verified":
                metadata["model_load_verified"],

            "own_reference_eligible":
                metadata["screening"][
                    "own_reference_eligible"
                ],

            "test_data_used": False,

            "deployment_validated": False,
        }

        record.update(
            metadata["metrics"]
        )

        for metric, change in (
            metadata["screening"][
                "overall_metric_changes_pct"
            ].items()
        ):

            record[
                f"{metric}_change_pct"
            ] = change

        records.append(record)

        for subgroup in metadata[
            "subgroup_metrics"
        ]:

            subgroup_record = {
                "configuration":
                    metadata["configuration"],

                "method":
                    metadata["method"],

                "model_name":
                    metadata["model_name"],

                "source_trial_id":
                    metadata["source_trial_id"],

                "training_rows":
                    metadata["training_rows"],

                "training_mode":
                    metadata["training_mode"],

                "test_data_used": False,
            }

            subgroup_record.update(subgroup)

            subgroup_records.append(
                subgroup_record
            )

    results = pd.DataFrame(records)

    write_csv(
        REPORT_ROOT / "training_size_results.csv",
        results,
    )

    write_csv(
        REPORT_ROOT
        / "training_size_subgroup_results.csv",
        subgroup_records,
    )

    missing_columns = [
        "configuration",
        "model_name",
        "source_trial_id",
        "training_rows",
        "action",
    ]

    write_csv(
        REPORT_ROOT / "missing_runs.csv",
        pd.DataFrame(
            missing_records,
            columns=missing_columns,
        ),
    )

    selected_records = []

    if not results.empty:

        rankings = results.sort_values([
            "configuration",
            "model_name",
            "mae",
            "rmse",
            "high_latency_mae",
            "training_rows",
        ])

        write_csv(
            REPORT_ROOT
            / "training_size_rankings.csv",
            rankings,
        )

        eligible = rankings[
            rankings["own_reference_eligible"]
        ]

        for _, group in eligible.groupby([
            "configuration",
            "model_name",
        ]):

            selected_records.append(
                group.iloc[0].to_dict()
            )

        write_csv(
            REPORT_ROOT
            / "provisional_best_training_sizes.csv",
            selected_records,
        )

    completed_references = sum(
        item["action"]
        == "reuse_existing_reference"
        for item in records
    )

    completed_new_runs = sum(
        item["action"]
        == "proposed_new_training"
        for item in records
    )

    full_training_results = sum(
        item["training_rows"]
        == item["full_training_rows"]
        for item in records
    )

    complete = (
        completed_references
        == EXPECTED_REFERENCES

        and completed_new_runs
        == EXPECTED_NEW_RUNS

        and len(records)
        == EXPECTED_TOTAL
    )

    output_summary = {
        "confirmation_version": VERSION,

        "expected_references":
            EXPECTED_REFERENCES,

        "completed_references":
            completed_references,

        "expected_new_training_runs":
            EXPECTED_NEW_RUNS,

        "completed_new_training_runs":
            completed_new_runs,

        "expected_total_results":
            EXPECTED_TOTAL,

        "completed_total_results":
            len(records),

        "missing_runs":
            len(missing_records),

        "combined_subgroup_records":
            len(subgroup_records),

        "full_training_results":
            full_training_results,

        "provisional_selected_candidates":
            len(selected_records),

        "all_training_size_runs_complete":
            complete,

        "training_size_confirmation_completed":
            complete,

        "comparison_against_updated_separate_models_completed":
            False,

        "final_training_size_confirmed":
            False,

        "final_features_selected":
            False,

        "final_model_selected":
            False,

        "test_data_used":
            False,

        "deployment_validated":
            False,

        "screening_thresholds_pct":
            THRESHOLDS,

        "sampling_seed":
            SAMPLING_SEED,

        "input_signature":
            INPUT_SIGNATURE,
    }

    write_json(
        REPORT_ROOT
        / "training_size_confirmation_summary.json",
        output_summary,
    )

    return output_summary


# ==========================================================
# 14. FILTER REQUESTED EXPERIMENTS
# ==========================================================

requested = plan.copy()

if args.system:

    requested = requested[
        requested["system"] == args.system
    ]

if args.method:

    requested = requested[
        requested["method"] == args.method
    ]

if args.model:

    requested = requested[
        requested["model_name"] == args.model
    ]

if args.references_only:

    requested = requested[
        requested["action"]
        == "reuse_existing_reference"
    ]

if args.size == "full":

    requested = requested[
        requested["proposed_training_mode"]
        .astype(str).eq("full")
    ]

elif args.size != "all":

    requested = requested[
        requested["proposed_training_rows"]
        == int(args.size)
    ]

require(
    not requested.empty,
    "No matching planned experiments",
)

# Execute references before new training.

requested = requested.assign(
    action_order=np.where(
        requested["action"]
        == "reuse_existing_reference",
        0,
        1,
    )
).sort_values([
    "action_order",
    "configuration",
    "model_name",
    "proposed_training_rows",
])

# Check full-data permission before starting.

for _, row in requested.iterrows():

    if (
        row["action"] == "proposed_new_training"

        and str(row["proposed_training_mode"])
        == "full"

        and not args.allow_full
    ):

        if args.force or verify_existing(row) is None:

            raise RuntimeError(
                "Requested plan contains new "
                "full-data training. "
                "Use --allow-full."
            )

print("Requested experiments:", len(requested))


# ==========================================================
# 15. EXECUTE EXPERIMENTS
# ==========================================================

for _, row in requested.iterrows():

    print()
    print("=" * 75)

    print(
        row["configuration"],
        row["model_name"],
        row["trial_id"],
        "| Rows:",
        int(row["proposed_training_rows"]),
    )

    print("Action:", row["action"])

    existing = verify_existing(row)

    if existing is not None and not args.force:

        print("Skipping verified experiment.")
        continue

    if row["action"] == "reuse_existing_reference":

        verify_reference(row)

    else:

        train_candidate(row)

    current_summary = refresh_reports()

    print(
        "Completed:",
        current_summary["completed_total_results"],
        "/",
        EXPECTED_TOTAL,
    )

    gc.collect()


# ==========================================================
# 16. FINAL SUMMARY
# ==========================================================

final_summary = refresh_reports()

print()
print("=" * 75)
print("TRAINING-SIZE CONFIRMATION SUMMARY")
print("=" * 75)

print(
    json.dumps(
        final_summary,
        indent=4,
        allow_nan=False,
    )
)

print()
print("Reports:", REPORT_ROOT)
print("Models:", MODEL_ROOT)
print("Test data was not used.")

if final_summary[
    "all_training_size_runs_complete"
]:

    print(
        "ALL 42 TRAINING-SIZE RESULTS COMPLETED"
    )

    print(
        "Next: analyze training-size performance "
        "and updated combined subgroup comparisons."
    )

else:

    print(
        "Remaining experiments:",
        final_summary["missing_runs"],
    )

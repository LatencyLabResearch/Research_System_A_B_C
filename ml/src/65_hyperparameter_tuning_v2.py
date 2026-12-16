
import argparse
import gc
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import ParameterSampler

from request_ml_training_config import (
    SAMPLING_SEED,
    TARGET_COLUMN,
    get_feature_sets,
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


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ML_ROOT = Path(__file__).resolve().parents[1]

OPT_ROOT = (
    ML_ROOT / "reports" / "ml"
    / "request_level_optimization"
)

VERIFY_ROOT = OPT_ROOT / "pre_tuning_verification"

REPORT_ROOT = OPT_ROOT / "hyperparameter_tuning_v2"

MODEL_ROOT = (
    ML_ROOT / "models"
    / "request_level_optimization"
    / "hyperparameter_tuning_v2"
)

REPORT_ROOT.mkdir(parents=True, exist_ok=True)

SYSTEMS = ["system_a", "system_b", "combined_ab"]

METHODS = [
    "within_experiment",
    "unseen_experiments",
]

ALGORITHMS = ["random_forest", "xgboost"]

TUNING_VERSION = 2
N_TRIALS = 8

THRESHOLDS = {
    "mae": 1.0,
    "rmse": 3.0,
    "high_latency_mae": 3.0,
}

METRICS = [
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


# ============================================================
# 2. HYPERPARAMETER SEARCH SPACES
# ============================================================

SEARCH_SPACES = {
    "random_forest": {
        "n_estimators": [60, 100, 200],
        "max_depth": [8, 12, 16],
        "min_samples_leaf": [2, 5, 10],
        "min_samples_split": [2, 5, 10],
        "max_features": ["sqrt", 0.8, 1.0],
    },

    "xgboost": {
        "n_estimators": [200, 300, 500],
        "max_depth": [3, 5, 7],
        "learning_rate": [0.03, 0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "reg_alpha": [0.0, 0.1, 1.0],
        "reg_lambda": [1.0, 5.0, 10.0],
    },
}


# ============================================================
# 3. COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument("--system", choices=SYSTEMS)
parser.add_argument("--method", choices=METHODS)
parser.add_argument("--model", choices=ALGORITHMS)

parser.add_argument(
    "--trial",
    type=int,
    choices=range(1, N_TRIALS + 1),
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


# ============================================================
# 4. HELPER FUNCTIONS
# ============================================================

def require(condition, message):
    if not condition:
        raise ValueError(message)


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
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def json_safe(value):

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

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

    temporary = path.with_suffix(".csv.tmp")

    frame.to_csv(temporary, index=False)

    temporary.replace(path)


def resolve_path(value):

    path = (
        ML_ROOT / str(value).replace("\\", "/")
    ).resolve()

    require(
        path.is_relative_to(ML_ROOT),
        "Path outside ML root",
    )

    return path


def parse_features(value):

    features = (
        json.loads(value)
        if isinstance(value, str)
        else value
    )

    require(
        isinstance(features, list)
        and len(features) > 0
        and all(
            isinstance(f, str) and f.strip()
            for f in features
        )
        and len(features) == len(set(features)),
        "Invalid feature list",
    )

    return features


def pct_change(actual, baseline):

    actual = float(actual)
    baseline = float(baseline)

    if baseline == 0:
        return 0.0 if actual == 0 else None

    return (
        (actual - baseline) / baseline * 100
    )


def validate_metrics(metrics, expected_rows):

    require(
        int(metrics["evaluation_rows"])
        == expected_rows,
        "Validation row count mismatch",
    )

    for metric in METRICS:

        value = float(metrics[metric])

        require(
            math.isfinite(value),
            f"Invalid metric: {metric}",
        )

        if metric != "r2":
            require(value >= 0, "Negative error metric")


def compare_metrics(actual, baseline):

    changes = {}
    reasons = []

    for metric, threshold in THRESHOLDS.items():

        change = pct_change(
            actual[metric],
            baseline[metric],
        )

        changes[f"{metric}_change_pct"] = change

        if change is None or change > threshold:
            reasons.append(
                f"{metric} exceeds {threshold}%"
            )

    return {
        **changes,
        "passed": not reasons,
        "reasons": reasons,
    }


# ============================================================
# 5. VERIFY FILE 64 INPUTS
# ============================================================

SUMMARY_PATH = (
    VERIFY_ROOT
    / "pre_tuning_verification_summary.json"
)

RESULTS_PATH = (
    VERIFY_ROOT / "verification_results.csv"
)

SUBGROUP_PATH = (
    VERIFY_ROOT / "combined_subgroup_results.csv"
)

READINESS_PATH = (
    VERIFY_ROOT / "tuning_readiness.csv"
)

summary = read_json(SUMMARY_PATH)

require(
    summary["all_technical_verifications_complete"]
    is True,
    "File 64 technical verification incomplete",
)

require(
    summary["technically_verified_candidates"] == 12,
    "Expected 12 verified candidates",
)

require(
    summary["completed_combined_subgroup_evaluations"]
    == 8,
    "Missing combined subgroup evaluations",
)

require(
    summary["completed_combined_vs_separate_comparisons"]
    == 8,
    "Missing combined comparisons",
)

require(
    summary["test_data_used"] is False,
    "Unexpected test data usage",
)

require(SAMPLING_SEED == 42, "Unexpected seed")

# Deliberately retain technically verified combined
# models requiring subgroup performance review.

verified = pd.read_csv(RESULTS_PATH)
subgroups = pd.read_csv(SUBGROUP_PATH)
readiness = pd.read_csv(READINESS_PATH)

require(len(verified) == 12, "Expected 12 rows")
require(len(subgroups) == 8, "Expected 8 subgroups")
require(len(readiness) == 12, "Expected 12 readiness rows")

require(
    not verified.duplicated(GROUP_COLUMNS).any(),
    "Duplicate tuning groups",
)

expected_groups = {
    (s, m, a)
    for s in SYSTEMS
    for m in METHODS
    for a in ALGORITHMS
}

require(
    set(
        verified[GROUP_COLUMNS].itertuples(
            index=False,
            name=None,
        )
    ) == expected_groups,
    "Incomplete tuning groups",
)

# Verify File 63 reports referenced by File 64.

selection_root = OPT_ROOT / "tuning_selection"

selection_files = {
    "selected_candidates_sha256":
        selection_root / "selected_tuning_candidates.csv",

    "candidate_pool_sha256":
        selection_root / "global_candidate_pool.csv",

    "selection_summary_sha256":
        selection_root / "tuning_selection_summary.json",
}

for key, path in selection_files.items():

    require(
        sha256_file(path)
        == summary["input_signature"][key],
        f"File 63 input changed: {path}",
    )

INPUT_SIGNATURE = {
    "verification_summary_sha256":
        sha256_file(SUMMARY_PATH),

    "verification_results_sha256":
        sha256_file(RESULTS_PATH),

    "combined_subgroups_sha256":
        sha256_file(SUBGROUP_PATH),

    "readiness_sha256":
        sha256_file(READINESS_PATH),

    "tuning_script_sha256":
        sha256_file(Path(__file__)),
}

baseline_lookup = {
    (
        row["system"],
        row["method"],
        row["model_name"],
    ): row

    for row in verified.to_dict("records")
}

print("All 12 File 64 candidates verified.")


# ============================================================
# 6. GENERATE REPRODUCIBLE TRIALS
# ============================================================

def generate_trials(algorithm, baseline_parameters):

    space = SEARCH_SPACES[algorithm]

    total = math.prod(
        len(values)
        for values in space.values()
    )

    # Request one extra combination in case
    # the original baseline is sampled.
    sample_count = N_TRIALS + 1

    require(
        sample_count < total,
        "Search space too small for randomized sampling",
    )

    sampled = ParameterSampler(
        space,
        n_iter=sample_count,
        random_state=SAMPLING_SEED,
    )

    trials = []

    for parameters in sampled:

        # Exclude the original baseline configuration.
        is_baseline = all(
            baseline_parameters.get(key) == value
            for key, value in parameters.items()
        )

        if is_baseline:
            continue

        trials.append(
            json_safe(parameters)
        )

        if len(trials) == N_TRIALS:
            break

    require(
        len(trials) == N_TRIALS,
        "Insufficient parameter combinations",
    )

    # Verify that all selected trials are unique.
    unique_trials = {
        json.dumps(parameters, sort_keys=True)
        for parameters in trials
    }

    require(
        len(unique_trials) == N_TRIALS,
        "Duplicate hyperparameter trials detected",
    )

    return trials

# ============================================================
# 7. COMBINED SUBGROUP EVALUATION
# ============================================================

def get_baseline_subgroups(row):

    result = {}

    for system in ["system_a", "system_b"]:

        matching = subgroups.loc[
            subgroups["method"].eq(row["method"])
            & subgroups["model_name"].eq(
                row["model_name"]
            )
            & subgroups["evaluation_system"].eq(system)
        ]

        require(
            len(matching) == 1,
            "Missing or duplicate baseline subgroup",
        )

        result[system] = matching.iloc[0].to_dict()

    return result


def evaluate_subgroups(pipeline, row, features, overall):

    results = {}

    for system in ["system_a", "system_b"]:

        metrics = evaluate_full_split(
            pipeline,
            system,
            row["method"],
            "validation",
            features,
        )

        validate_metrics(
            metrics,
            count_rows(
                system,
                row["method"],
                "validation",
            ),
        )

        results[system] = metrics

    a = results["system_a"]
    b = results["system_b"]

    n_a = int(a["evaluation_rows"])
    n_b = int(b["evaluation_rows"])

    total = n_a + n_b

    require(
        total == overall["evaluation_rows"],
        "Combined subgroup coverage mismatch",
    )

    weighted_mae = (
        a["mae"] * n_a + b["mae"] * n_b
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
        "Weighted subgroup MAE mismatch",
    )

    require(
        math.isclose(
            weighted_rmse,
            overall["rmse"],
            rel_tol=1e-6,
            abs_tol=1e-5,
        ),
        "Weighted subgroup RMSE mismatch",
    )

    return results


# ============================================================
# 8. TRIAL SCREENING
# ============================================================

def screen_trial(row, metrics, subgroup_metrics):

    overall_screen = compare_metrics(
        metrics,
        row,
    )

    own_subgroup_screens = {}
    separate_screens = {}

    if row["system"] == "combined_ab":

        baseline_subgroups = get_baseline_subgroups(row)

        for system in ["system_a", "system_b"]:

            own_subgroup_screens[system] = (
                compare_metrics(
                    subgroup_metrics[system],
                    baseline_subgroups[system],
                )
            )

            separate = baseline_lookup[
                (
                    system,
                    row["method"],
                    row["model_name"],
                )
            ]

            separate_screens[system] = (
                compare_metrics(
                    subgroup_metrics[system],
                    separate,
                )
            )

    own_baseline_eligible = (
        overall_screen["passed"]
        and all(
            result["passed"]
            for result in own_subgroup_screens.values()
        )
    )

    separate_screen_passed = (
        all(
            result["passed"]
            for result in separate_screens.values()
        )
        if separate_screens
        else None
    )

    # Measure the worst threshold exceedance.
    # Used only for identifying promising combined
    # candidates that still require further review.

    violations = []

    for result in separate_screens.values():

        for metric, limit in THRESHOLDS.items():

            change = result[f"{metric}_change_pct"]

            violations.append(
                max(0.0, change - limit)
                if change is not None
                else float("inf")
            )

    worst_violation = max(violations, default=0.0)

    return {
        "overall_screen": overall_screen,

        "own_subgroup_screens":
            own_subgroup_screens,

        "separate_screens":
            separate_screens,

        "own_baseline_eligible":
            own_baseline_eligible,

        "separate_screen_passed":
            separate_screen_passed,

        "worst_subgroup_violation":
            worst_violation,
    }


# ============================================================
# 9. MODEL PATH AND IDENTITY
# ============================================================

def trial_directory(row, trial_id):

    return (
        MODEL_ROOT
        / row["system"]
        / row["method"]
        / row["model_name"]
        / trial_id
    )


def trial_identity(row, trial_id, parameters):

    return {
        "tuning_version": TUNING_VERSION,

        "input_signature": INPUT_SIGNATURE,

        "system": row["system"],

        "method": row["method"],

        "configuration": row["configuration"],

        "model_name": row["model_name"],

        "feature_set": row["feature_set"],

        "variant": row["variant"],

        "features": parse_features(row["features"]),

        "feature_count": int(row["feature_count"]),

        "training_rows": int(row["training_rows"]),

        "training_mode": str(row["training_mode"]),

        "trial_id": trial_id,

        "search_parameters": parameters,

        "baseline_model_sha256": row["model_sha256"],

        "sampling_seed": SAMPLING_SEED,

        "validation_mode": "full",

        "test_data_used": False,
    }


def verify_existing_trial(directory, identity):

    model_path = directory / "model.joblib"
    metadata_path = directory / "metadata.json"

    if not (
        model_path.is_file()
        and metadata_path.is_file()
    ):
        return None

    metadata = read_json(metadata_path)

    if not all(
        metadata.get(key) == value
        for key, value in identity.items()
    ):
        return None

    if metadata.get("model_load_verified") is not True:
        return None

    if (
        sha256_file(model_path)
        != metadata.get("model_sha256")
    ):
        return None

    return metadata


# ============================================================
# 10. TRAIN ONE TRIAL
# ============================================================

def train_trial(
    row,
    train,
    trial_id,
    parameters,
    baseline_parameters,
):

    identity = trial_identity(
        row,
        trial_id,
        parameters,
    )

    directory = trial_directory(
        row,
        trial_id,
    )

    features = identity["features"]

    # Retain original estimator settings and
    # override only the sampled hyperparameters.
    #
    # XGBoost's NaN missing-value setting may
    # have been serialized as null in File 64.

    effective_parameters = {
        key: value
        for key, value in baseline_parameters.items()
        if value is not None
    }

    effective_parameters.update(parameters)

    effective_parameters["random_state"] = SAMPLING_SEED
    effective_parameters["n_jobs"] = 2

    pipeline = None
    loaded = None

    try:

        pipeline, training_seconds = fit_pipeline(
            train,
            features,
            row["model_name"],
            parameters=effective_parameters,
        )

        require(
            list(pipeline.feature_names_in_) == features,
            "Trained pipeline feature mismatch",
        )

        metrics = evaluate_full_split(
            pipeline,
            row["system"],
            row["method"],
            "validation",
            features,
        )

        validate_metrics(
            metrics,
            int(row["evaluation_rows"]),
        )

        subgroup_metrics = {}

        if row["system"] == "combined_ab":

            subgroup_metrics = evaluate_subgroups(
                pipeline,
                row,
                features,
                metrics,
            )

        screening = screen_trial(
            row,
            metrics,
            subgroup_metrics,
        )

        metadata = {
            **identity,
            **metrics,

            "hyperparameters": json_safe(
                pipeline.steps[-1][1].get_params(
                    deep=False
                )
            ),

            "training_seconds":
                float(training_seconds),

            "subgroup_metrics":
                subgroup_metrics,

            "screening":
                screening,

            "model_load_verified": False,

            "deployment_validated": False,
        }

        metadata = json_safe(metadata)

        save_model(
            directory,
            pipeline,
            metadata,
        )

        # Release the original fitted model before
        # loading the saved model for verification.

        del pipeline
        pipeline = None
        gc.collect()

        model_path = directory / "model.joblib"

        loaded = joblib.load(model_path)

        require(
            list(loaded.feature_names_in_) == features,
            "Saved model feature mismatch",
        )

        sample = train[features].head(5)

        predictions = np.asarray(
            loaded.predict(sample)
        )

        require(
            predictions.size == len(sample)
            and np.isfinite(predictions).all(),
            "Saved model prediction verification failed",
        )

        metadata = read_json(
            directory / "metadata.json"
        )

        metadata["model_sha256"] = sha256_file(model_path)
        metadata["model_load_verified"] = True

        metadata["model_relative_path"] = (
            model_path.relative_to(ML_ROOT).as_posix()
        )

        write_json(
            directory / "metadata.json",
            metadata,
        )

        return metadata

    finally:

        if pipeline is not None:
            del pipeline

        if loaded is not None:
            del loaded

        gc.collect()


# ============================================================
# 11. VERIFY BASELINE AND LOAD TRAINING DATA
# ============================================================

def prepare_candidate(row):

    features = parse_features(row["features"])

    base_features = list(
        get_feature_sets(row["system"])[row["feature_set"]]
    )

    require(
        features == [
            f for f in base_features if f in features
        ],
        "Feature configuration mismatch",
    )

    require(
        TARGET_COLUMN not in features,
        "Target leakage detected",
    )

    require(
        len(features) == int(row["feature_count"]),
        "Feature count mismatch",
    )

    require(
        "active_connections" in features,
        "Protected feature missing",
    )

    require(
        bool(
            set(features)
            & {"cpu_utilization_pct", "rolling_avg_cpu_5s"}
        ),
        "CPU features missing",
    )

    model_path = resolve_path(
        row["model_relative_path"]
    )

    require(
        sha256_file(model_path) == row["model_sha256"],
        "Baseline model checksum mismatch",
    )

    require(
        sha256_file(model_path.parent / "metadata.json")
        == row["metadata_sha256"],
        "Baseline metadata changed",
    )

    verification_path = (
        VERIFY_ROOT / "individual"
        / row["system"]
        / row["method"]
        / row["model_name"]
        / "verification.json"
    )

    original = read_json(verification_path)

    require(
        original["technical_verification_passed"] is True
        and original["model_sha256"] == row["model_sha256"]
        and original["input_signature"]
        == summary["input_signature"],
        "Original verification mismatch",
    )

    require(
        original["features"] == features
        and original["training_rows"]
        == int(row["training_rows"]),
        "Verified training identity mismatch",
    )

    for metric in METRICS:

        require(
            math.isclose(
                float(original["metrics"][metric]),
                float(row[metric]),
                rel_tol=1e-8,
                abs_tol=1e-4,
            ),
            "Baseline metric mismatch",
        )

    parameters = original["hyperparameters"]

    require(
        parameters["random_state"] == SAMPLING_SEED,
        "Baseline random state mismatch",
    )

    require(
        count_rows(
            row["system"],
            row["method"],
            "validation",
        ) == int(row["evaluation_rows"]),
        "Validation dataset count changed",
    )

    return features, parameters


def load_training_data(row, features):

    rows = int(row["training_rows"])

    if str(row["training_mode"]) == "full":

        require(
            args.allow_full,
            "Full-data training requires --allow-full",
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
        "Training sample size mismatch",
    )

    require(
        all(
            column in train.columns
            for column in features + [TARGET_COLUMN]
        ),
        "Missing training columns",
    )

    return train


# ============================================================
# 12. BUILD BASELINE REPORT RECORDS
# ============================================================

def baseline_record(row):

    subgroup_metrics = (
        get_baseline_subgroups(row)
        if row["system"] == "combined_ab"
        else {}
    )

    screening = screen_trial(
        row,
        row,
        subgroup_metrics,
    )

    return {
        **row,

        "trial_id": "T00",

        "candidate_type": "baseline",

        "own_baseline_eligible": True,

        "separate_screen_passed":
            screening["separate_screen_passed"],

        "worst_subgroup_violation":
            screening["worst_subgroup_violation"],

        "mae_change_pct": 0.0,

        "rmse_change_pct": 0.0,

        "high_latency_mae_change_pct": 0.0,

        "model_load_verified": True,

        "test_data_used": False,
    }


def trial_record(metadata):

    screening = metadata["screening"]

    return {
        "system": metadata["system"],
        "method": metadata["method"],
        "configuration": metadata["configuration"],
        "model_name": metadata["model_name"],
        "feature_set": metadata["feature_set"],
        "variant": metadata["variant"],

        "features": json.dumps(metadata["features"]),

        "feature_count": metadata["feature_count"],
        "training_rows": metadata["training_rows"],
        "training_mode": metadata["training_mode"],
        "trial_id": metadata["trial_id"],

        "candidate_type": "tuned",

        "search_parameters": json.dumps(
            metadata["search_parameters"]
        ),

        "hyperparameters": json.dumps(
            metadata["hyperparameters"]
        ),

        "mae": metadata["mae"],
        "rmse": metadata["rmse"],
        "r2": metadata["r2"],

        "high_latency_mae":
            metadata["high_latency_mae"],

        "evaluation_rows":
            metadata["evaluation_rows"],

        "training_seconds":
            metadata["training_seconds"],

        "own_baseline_eligible":
            screening["own_baseline_eligible"],

        "separate_screen_passed":
            screening["separate_screen_passed"],

        "worst_subgroup_violation":
            screening["worst_subgroup_violation"],

        "mae_change_pct":
            screening["overall_screen"]["mae_change_pct"],

        "rmse_change_pct":
            screening["overall_screen"]["rmse_change_pct"],

        "high_latency_mae_change_pct":
            screening["overall_screen"]
            ["high_latency_mae_change_pct"],

        "model_relative_path":
            metadata["model_relative_path"],

        "model_sha256":
            metadata["model_sha256"],

        "model_load_verified": True,

        "test_data_used": False,
    }


# ============================================================
# 13. REFRESH GLOBAL REPORTS
# ============================================================

def refresh_reports():

    records = []
    subgroup_records = []
    missing = []

    for row in verified.to_dict("records"):

        records.append(baseline_record(row))

        if row["system"] == "combined_ab":

            for system, metrics in (
                get_baseline_subgroups(row).items()
            ):

                subgroup_records.append({
                    "configuration": row["configuration"],
                    "method": row["method"],
                    "model_name": row["model_name"],
                    "trial_id": "T00",
                    "evaluation_system": system,
                    **{
                        key: metrics[key]
                        for key in METRICS
                        + ["evaluation_rows"]
                    },
                })

        baseline_parameters = json.loads(
            row["hyperparameters"]
        )

        trials = generate_trials(
            row["model_name"],
            baseline_parameters,
        )

        for index, parameters in enumerate(trials, 1):

            trial_id = f"T{index:02d}"

            identity = trial_identity(
                row,
                trial_id,
                parameters,
            )

            metadata = verify_existing_trial(
                trial_directory(row, trial_id),
                identity,
            )

            if metadata is None:

                missing.append({
                    "configuration": row["configuration"],
                    "model_name": row["model_name"],
                    "trial_id": trial_id,
                })

                continue

            records.append(trial_record(metadata))

            for system, metrics in (
                metadata["subgroup_metrics"].items()
            ):

                subgroup_records.append({
                    "configuration": row["configuration"],
                    "method": row["method"],
                    "model_name": row["model_name"],
                    "trial_id": trial_id,
                    "evaluation_system": system,
                    **{
                        key: metrics[key]
                        for key in METRICS
                        + ["evaluation_rows"]
                    },
                })

    frame = pd.DataFrame(records)

    subgroup_frame = pd.DataFrame(subgroup_records)

    selected = []

    for _, group in frame.groupby(
        GROUP_COLUMNS,
        sort=True,
    ):

        eligible = group.loc[
            group["own_baseline_eligible"].eq(True)
        ].copy()

        require(
            not eligible.empty,
            "Baseline candidate missing",
        )

        if group.iloc[0]["system"] == "combined_ab":

            competitive = eligible.loc[
                eligible["separate_screen_passed"].eq(True)
            ]

            if not competitive.empty:

                winner = competitive.sort_values([
                    "mae",
                    "rmse",
                    "high_latency_mae",
                    "trial_id",
                ]).iloc[0].to_dict()

                winner["selection_status"] = (
                    "fixed_reference_screen_passed"
                )

            else:

                # No combined candidate satisfies all
                # subgroup thresholds. Retain the most
                # promising candidate for further review.

                winner = eligible.sort_values([
                    "worst_subgroup_violation",
                    "mae",
                    "rmse",
                    "high_latency_mae",
                    "trial_id",
                ]).iloc[0].to_dict()

                winner["selection_status"] = (
                    "subgroup_review_required"
                )

        else:

            winner = eligible.sort_values([
                "mae",
                "rmse",
                "high_latency_mae",
                "trial_id",
            ]).iloc[0].to_dict()

            winner["selection_status"] = (
                "eligible_separate_candidate"
            )

        selected.append(winner)

    selected_frame = pd.DataFrame(selected)

    rankings = frame.sort_values([
        "configuration",
        "model_name",
        "mae",
        "rmse",
    ])

    write_csv(
        REPORT_ROOT / "tuning_results.csv",
        frame,
    )

    write_csv(
        REPORT_ROOT / "tuning_rankings.csv",
        rankings,
    )

    write_csv(
        REPORT_ROOT / "tuning_subgroup_results.csv",
        subgroup_frame,
    )

    write_csv(
        REPORT_ROOT / "selected_tuned_candidates.csv",
        selected_frame,
    )

    write_csv(
        REPORT_ROOT / "missing_trials.csv",
        pd.DataFrame(
            missing,
            columns=[
                "configuration",
                "model_name",
                "trial_id",
            ],
        ),
    )

    completed = int(
        frame["candidate_type"].eq("tuned").sum()
    )

    final_summary = {
        "tuning_version": TUNING_VERSION,

        "expected_baselines": 12,

        "expected_new_trials": 12 * N_TRIALS,

        "completed_new_trials": completed,

        "missing_trials": len(missing),

        "total_comparison_models": len(frame),

        "provisional_selected_candidates":
            len(selected_frame),

        "selected_tuned_models": int(
            selected_frame["candidate_type"]
            .eq("tuned").sum()
        ),

        "selected_original_baselines": int(
            selected_frame["candidate_type"]
            .eq("baseline").sum()
        ),

        "combined_candidates_requiring_review": int(
            selected_frame["selection_status"]
            .eq("subgroup_review_required").sum()
        ),

        "all_tuning_trials_complete": not missing,

        "hyperparameter_tuning_completed": not missing,

        "comparison_against_tuned_separate_models_completed":
            False,

        "final_training_size_confirmed": False,

        "final_features_selected": False,

        "test_data_used": False,

        "deployment_validated": False,

        "sampling_seed": SAMPLING_SEED,

        "trials_per_candidate": N_TRIALS,

        "screening_thresholds_pct": THRESHOLDS,

        "search_spaces": SEARCH_SPACES,

        "input_signature": INPUT_SIGNATURE,
    }

    write_json(
        REPORT_ROOT / "tuning_summary.json",
        final_summary,
    )

    return final_summary


# ============================================================
# 14. FILTER REQUESTED CANDIDATES
# ============================================================

requested = verified.copy()

if args.system:
    requested = requested.loc[
        requested["system"].eq(args.system)
    ]

if args.method:
    requested = requested.loc[
        requested["method"].eq(args.method)
    ]

if args.model:
    requested = requested.loc[
        requested["model_name"].eq(args.model)
    ]

require(
    not requested.empty,
    "No matching tuning candidates",
)

if not args.allow_full:

    require(
        not requested["training_mode"]
        .astype(str).eq("full").any(),
        "Requested candidates include full-data training. "
        "Use --allow-full after checking available RAM.",
    )


# ============================================================
# 15. EXECUTE HYPERPARAMETER TUNING
# ============================================================

print("=" * 75)
print("SUBGROUP-AWARE HYPERPARAMETER TUNING")
print("=" * 75)

print("Requested candidates:", len(requested))

for row in requested.to_dict("records"):

    print("\n" + "=" * 75)

    print(
        row["configuration"],
        row["model_name"],
        row["feature_set"],
        row["variant"],
        "Rows:", row["training_rows"],
    )

    features, baseline_parameters = prepare_candidate(row)

    trials = generate_trials(
        row["model_name"],
        baseline_parameters,
    )

    require(
        trials == generate_trials(
            row["model_name"],
            json.loads(row["hyperparameters"]),
        ),
        "Hyperparameter trial generation mismatch",
    )

    pending = []

    for index, parameters in enumerate(trials, 1):

        if args.trial and index != args.trial:
            continue

        trial_id = f"T{index:02d}"

        identity = trial_identity(
            row,
            trial_id,
            parameters,
        )

        directory = trial_directory(row, trial_id)

        existing = verify_existing_trial(
            directory,
            identity,
        )

        if existing is not None and not args.force:

            print("Skipping verified trial:", trial_id)
            continue

        pending.append((trial_id, parameters))

    if not pending:
        continue

    train = None

    try:

        print("Loading selected training records...")

        train = load_training_data(
            row,
            features,
        )

        print("Training records:", len(train))

        for trial_id, parameters in pending:

            print("\nTraining:", trial_id)

            print(
                json.dumps(
                    parameters,
                    indent=2,
                )
            )

            metadata = train_trial(
                row,
                train,
                trial_id,
                parameters,
                baseline_parameters,
            )

            print(
                "MAE:", metadata["mae"],
                "| RMSE:", metadata["rmse"],
                "| R2:", metadata["r2"],
            )

            print(
                "Own baseline eligible:",
                metadata["screening"]
                ["own_baseline_eligible"],
            )

            print(
                "Separate subgroup screen:",
                metadata["screening"]
                ["separate_screen_passed"],
            )

            progress = refresh_reports()

            print(
                "Completed:",
                progress["completed_new_trials"],
                "/",
                progress["expected_new_trials"],
            )

    finally:

        if train is not None:
            del train

        gc.collect()


# ============================================================
# 16. FINAL REPORT
# ============================================================

final_summary = refresh_reports()

print("\n" + "=" * 75)
print("HYPERPARAMETER TUNING SUMMARY")
print("=" * 75)

print(json.dumps(final_summary, indent=4))

print("\nOutput:", REPORT_ROOT)

print("Test data was not used.")

if final_summary["all_tuning_trials_complete"]:

    print("ALL 96 TUNING TRIALS COMPLETED")

    print(
        "Next: compare selected combined models "
        "against tuned separate models."
    )

else:

    print(
        "Partial tuning completed. "
        "Remaining trials can be resumed."
    )

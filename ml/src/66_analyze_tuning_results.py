
import json
import hashlib
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd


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

INPUT_ROOT = OPT_ROOT / "hyperparameter_tuning_v2"
OUTPUT_ROOT = OPT_ROOT / "tuning_analysis"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


# ==========================================================
# 2. ANALYSIS CONFIGURATION
# ==========================================================

SYSTEMS = [
    "system_a",
    "system_b",
    "combined_ab",
]

METHODS = [
    "unseen_experiments",
    "within_experiment",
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

FULL_TRAINING_ROWS = {
    "AU": 935688,
    "AW": 652252,
    "BU": 1001609,
    "BW": 640396,
    "CU": 1937297,
    "CW": 1292648,
}

VALIDATION_ROWS = {
    "AU": 161744,
    "AW": 330399,
    "BU": 183629,
    "BW": 374876,
    "CU": 345373,
    "CW": 705275,
}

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

GROUP_KEYS = [
    "configuration",
    "model_name",
]

TRIAL_KEYS = GROUP_KEYS + ["trial_id"]

EXPECTED_TRIALS = {
    f"T{i:02d}" for i in range(9)
}


# ==========================================================
# 3. HELPER FUNCTIONS
# ==========================================================

def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def as_bool(value):

    return str(value).strip().lower() == "true"


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def pct_change(candidate, reference):

    require(
        np.isfinite(candidate)
        and np.isfinite(reference),
        "Non-finite comparison metric",
    )

    require(
        reference > 0,
        "Percentage comparison requires "
        "a positive reference",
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

    violations = {
        metric: max(
            0.0,
            changes[metric] - THRESHOLDS[metric],
        )
        for metric in METRICS
    }

    passed = all(
        changes[metric]
        <= THRESHOLDS[metric] + 1e-9
        for metric in METRICS
    )

    return changes, passed, max(violations.values())


def rank_models(frame):

    return frame.sort_values(
        [
            "mae",
            "rmse",
            "high_latency_mae",
            "feature_count",
            "trial_id",
        ],
        ascending=True,
    )


def save_csv(records, filename):

    if isinstance(records, pd.DataFrame):
        frame = records
    else:
        frame = pd.DataFrame(records)

    frame.to_csv(
        OUTPUT_ROOT / filename,
        index=False,
    )

    print(
        f"Saved: {filename} | "
        f"Rows: {len(frame)}"
    )


# ==========================================================
# 4. LOAD FILE 65 V2 REPORTS
# ==========================================================

print("=" * 75)
print("HYPERPARAMETER TUNING RESULTS ANALYSIS")
print("=" * 75)

required_files = [
    "tuning_results.csv",
    "tuning_rankings.csv",
    "tuning_subgroup_results.csv",
    "selected_tuned_candidates.csv",
    "missing_trials.csv",
    "tuning_summary.json",
]

for filename in required_files:

    require(
        (INPUT_ROOT / filename).is_file(),
        f"Missing input file: {filename}",
    )

input_signature = {
    filename: sha256_file(INPUT_ROOT / filename)
    for filename in required_files
}

summary = json.loads(
    (INPUT_ROOT / "tuning_summary.json")
    .read_text(encoding="utf-8")
)

results = pd.read_csv(
    INPUT_ROOT / "tuning_results.csv"
)

subgroups = pd.read_csv(
    INPUT_ROOT / "tuning_subgroup_results.csv"
)

previous_selected = pd.read_csv(
    INPUT_ROOT / "selected_tuned_candidates.csv"
)

missing = pd.read_csv(
    INPUT_ROOT / "missing_trials.csv"
)

previous_rankings = pd.read_csv(
    INPUT_ROOT / "tuning_rankings.csv"
)


# ==========================================================
# 5. VERIFY REPORT COMPLETENESS
# ==========================================================

require(
    summary["tuning_version"] == 2,
    "Expected corrected V2 tuning results",
)

require(
    summary["completed_new_trials"] == 96,
    "Not all tuning trials completed",
)

require(
    summary["all_tuning_trials_complete"] is True,
    "Tuning completion flag is false",
)

require(
    summary["test_data_used"] is False,
    "Test data must not be used",
)

require(
    summary["screening_thresholds_pct"]
    == THRESHOLDS,
    "Screening thresholds changed",
)

require(len(results) == 108, "Expected 108 models")
require(len(subgroups) == 72, "Expected 72 subgroups")
require(len(previous_selected) == 12, "Expected 12 selections")
require(len(previous_rankings) == 108, "Expected 108 rankings")
require(len(missing) == 0, "Missing tuning trials exist")

require(
    not results.duplicated(TRIAL_KEYS).any(),
    "Duplicate model trial identities",
)

require(
    not subgroups.duplicated(
        TRIAL_KEYS + ["evaluation_system"]
    ).any(),
    "Duplicate subgroup trial identities",
)

require(
    not previous_selected.duplicated(
        GROUP_KEYS
    ).any(),
    "Duplicate provisional selections",
)

require(
    results["test_data_used"]
    .map(as_bool).eq(False).all(),
    "Test data usage detected",
)

require(
    results["model_load_verified"]
    .map(as_bool).all(),
    "Unverified model load status",
)

for column in METRICS + ["r2"]:

    require(
        np.isfinite(
            results[column].to_numpy(dtype=float)
        ).all(),
        f"Invalid result metric: {column}",
    )

    require(
        np.isfinite(
            subgroups[column].to_numpy(dtype=float)
        ).all(),
        f"Invalid subgroup metric: {column}",
    )

expected_groups = {
    (configuration, model)
    for configuration in CONFIGURATIONS.values()
    for model in MODELS
}

actual_groups = set(
    results[GROUP_KEYS]
    .drop_duplicates()
    .itertuples(index=False, name=None)
)

require(
    actual_groups == expected_groups,
    "Unexpected candidate groups",
)

result_keys = set(
    results[TRIAL_KEYS]
    .itertuples(index=False, name=None)
)

ranking_keys = set(
    previous_rankings[TRIAL_KEYS]
    .itertuples(index=False, name=None)
)

require(
    result_keys == ranking_keys,
    "Ranking trial identities do not match",
)

selected_keys = set(
    previous_selected[TRIAL_KEYS]
    .itertuples(index=False, name=None)
)

require(
    selected_keys.issubset(result_keys),
    "Provisional selection is missing",
)

results["own_baseline_eligible"] = (
    results["own_baseline_eligible"]
    .map(as_bool)
)

verification_records = []
coverage_records = []

for keys, group in results.groupby(GROUP_KEYS):

    configuration, model = keys

    require(
        len(group) == 9,
        f"Expected 9 models: {keys}",
    )

    require(
        set(group["trial_id"]) == EXPECTED_TRIALS,
        f"Missing trial identities: {keys}",
    )

    require(
        group["features"].nunique() == 1,
        f"Features changed during tuning: {keys}",
    )

    require(
        group["training_rows"].nunique() == 1,
        f"Training size changed: {keys}",
    )

    require(
        group["training_mode"].nunique() == 1,
        f"Training mode changed: {keys}",
    )

    require(
        group["evaluation_rows"]
        .eq(VALIDATION_ROWS[configuration]).all(),
        f"Incorrect validation row count: {keys}",
    )

    for _, row in group.iterrows():

        expected_config = CONFIGURATIONS[
            (row["system"], row["method"])
        ]

        require(
            expected_config == configuration,
            f"Configuration mismatch: {keys}",
        )

        features = json.loads(row["features"])

        require(
            len(features)
            == int(row["feature_count"]),
            f"Feature count mismatch: {keys}",
        )

        require(
            len(features) == len(set(features)),
            f"Duplicate features: {keys}",
        )

        require(
            "response_time_ms" not in features,
            f"Target leakage: {keys}",
        )

    baseline = group[
        group["trial_id"] == "T00"
    ].iloc[0]

    tuned = group[
        group["trial_id"] != "T00"
    ]

    require(
        baseline["candidate_type"] == "baseline",
        f"Incorrect baseline type: {keys}",
    )

    require(
        tuned["candidate_type"].eq("tuned").all(),
        f"Incorrect tuned candidate type: {keys}",
    )

    search_parameters = [
        json.loads(value)
        for value in tuned["search_parameters"]
    ]

    unique_parameters = {
        json.dumps(params, sort_keys=True)
        for params in search_parameters
    }

    require(
        len(unique_parameters) == 8,
        f"Duplicate hyperparameter trials: {keys}",
    )

    search_space = summary["search_spaces"][model]

    for params in search_parameters:

        require(
            set(params) == set(search_space),
            f"Unexpected parameter names: {keys}",
        )

        for parameter, value in params.items():

            require(
                value in search_space[parameter],
                f"Parameter outside search space: {keys}",
            )

    for parameter in search_space:

        observed = {
            json.dumps(params[parameter])
            for params in search_parameters
        }

        coverage_records.append({
            "configuration": configuration,
            "model_name": model,
            "hyperparameter": parameter,
            "available_values": json.dumps(
                search_space[parameter]
            ),
            "observed_values": json.dumps(
                sorted(observed)
            ),
            "available_value_count": len(
                search_space[parameter]
            ),
            "observed_value_count": len(observed),
            "coverage_pct": (
                len(observed)
                / len(search_space[parameter])
                * 100
            ),
        })

    verification_records.append({
        "configuration": configuration,
        "model_name": model,
        "baseline_count": 1,
        "tuned_trial_count": 8,
        "unique_parameter_combinations": 8,
        "training_rows": int(
            baseline["training_rows"]
        ),
        "validation_rows": int(
            baseline["evaluation_rows"]
        ),
        "feature_count": int(
            baseline["feature_count"]
        ),
        "report_verification_passed": True,
    })


# ==========================================================
# 6. VERIFY COMBINED SUBGROUP METRICS
# ==========================================================

combined = results[
    results["system"] == "combined_ab"
].copy()

expected_subgroup_keys = {
    (
        row.configuration,
        row.model_name,
        row.trial_id,
        evaluation_system,
    )
    for row in combined.itertuples()
    for evaluation_system in [
        "system_a",
        "system_b",
    ]
}

actual_subgroup_keys = set(
    subgroups[
        TRIAL_KEYS + ["evaluation_system"]
    ].itertuples(index=False, name=None)
)

require(
    actual_subgroup_keys == expected_subgroup_keys,
    "Subgroup identities do not match",
)

for _, row in combined.iterrows():

    subset = subgroups[
        (subgroups["configuration"]
         == row["configuration"])
        & (subgroups["model_name"]
           == row["model_name"])
        & (subgroups["trial_id"]
           == row["trial_id"])
    ]

    require(
        subset["method"].eq(row["method"]).all(),
        "Subgroup method mismatch",
    )

    for _, subgroup in subset.iterrows():

        expected_config = CONFIGURATIONS[
            (
                subgroup["evaluation_system"],
                row["method"],
            )
        ]

        require(
            int(subgroup["evaluation_rows"])
            == VALIDATION_ROWS[expected_config],
            "Subgroup validation count mismatch",
        )

    weights = subset[
        "evaluation_rows"
    ].to_numpy(dtype=float)

    require(
        int(weights.sum())
        == int(row["evaluation_rows"]),
        "Combined validation count mismatch",
    )

    pooled_mae = np.average(
        subset["mae"],
        weights=weights,
    )

    pooled_rmse = np.sqrt(
        np.average(
            subset["rmse"] ** 2,
            weights=weights,
        )
    )

    require(
        np.isclose(
            pooled_mae,
            row["mae"],
            atol=1e-4,
            rtol=1e-8,
        ),
        "Combined MAE verification failed",
    )

    require(
        np.isclose(
            pooled_rmse,
            row["rmse"],
            atol=1e-4,
            rtol=1e-8,
        ),
        "Combined RMSE verification failed",
    )

print("All report-level verification checks passed.")


# ==========================================================
# 7. RECOMPUTE OWN-BASELINE ELIGIBILITY
# ==========================================================

for keys, group in results.groupby(GROUP_KEYS):

    configuration, model = keys

    baseline = group[
        group["trial_id"] == "T00"
    ].iloc[0]

    for _, candidate in group.iterrows():

        _, passed, _ = compare_metrics(
            candidate,
            baseline,
        )

        if candidate["system"] == "combined_ab":

            for evaluation_system in [
                "system_a",
                "system_b",
            ]:

                mask = (
                    (subgroups["configuration"]
                     == configuration)
                    & (subgroups["model_name"]
                       == model)
                    & (subgroups["evaluation_system"]
                       == evaluation_system)
                )

                baseline_subgroup = subgroups[
                    mask
                    & (subgroups["trial_id"] == "T00")
                ].iloc[0]

                candidate_subgroup = subgroups[
                    mask
                    & (subgroups["trial_id"]
                       == candidate["trial_id"])
                ].iloc[0]

                _, subgroup_passed, _ = compare_metrics(
                    candidate_subgroup,
                    baseline_subgroup,
                )

                passed = passed and subgroup_passed

        require(
            passed
            == bool(candidate["own_baseline_eligible"]),
            "Own-baseline screening mismatch: "
            f"{configuration}, {model}, "
            f"{candidate['trial_id']}",
        )


# ==========================================================
# 8. ORIGINAL VS TUNED MODEL COMPARISON
# ==========================================================

baseline_comparisons = []
best_algorithm_records = []

for keys, group in results.groupby(GROUP_KEYS):

    configuration, model = keys

    baseline = group[
        group["trial_id"] == "T00"
    ].iloc[0]

    tuned = group[
        group["trial_id"] != "T00"
    ]

    best_raw_tuned = rank_models(tuned).iloc[0]

    eligible = group[
        group["own_baseline_eligible"]
    ]

    require(
        not eligible.empty,
        f"No eligible baseline or trial: {keys}",
    )

    best_eligible = rank_models(
        eligible
    ).iloc[0]

    changes, _, _ = compare_metrics(
        best_eligible,
        baseline,
    )

    baseline_comparisons.append({
        "configuration": configuration,
        "model_name": model,
        "baseline_trial": "T00",
        "baseline_mae": baseline["mae"],
        "baseline_rmse": baseline["rmse"],
        "baseline_high_latency_mae":
            baseline["high_latency_mae"],
        "best_raw_tuned_trial":
            best_raw_tuned["trial_id"],
        "best_raw_tuned_mae":
            best_raw_tuned["mae"],
        "best_raw_tuned_eligible":
            best_raw_tuned["own_baseline_eligible"],
        "eligible_new_trials": int(
            tuned["own_baseline_eligible"].sum()
        ),
        "selected_trial":
            best_eligible["trial_id"],
        "selected_mae":
            best_eligible["mae"],
        "selected_rmse":
            best_eligible["rmse"],
        "selected_high_latency_mae":
            best_eligible["high_latency_mae"],
        "mae_change_pct": changes["mae"],
        "rmse_change_pct": changes["rmse"],
        "high_latency_mae_change_pct":
            changes["high_latency_mae"],
        "training_rows":
            int(best_eligible["training_rows"]),
        "feature_count":
            int(best_eligible["feature_count"]),
    })

    best_algorithm_records.append(
        best_eligible.to_dict()
    )

best_by_algorithm = pd.DataFrame(
    best_algorithm_records
)


# ==========================================================
# 9. BEST ALGORITHM FOR EACH CONFIGURATION
# ==========================================================

best_configuration_records = []

for configuration, group in (
    best_by_algorithm.groupby("configuration")
):

    winner = rank_models(group).iloc[0]

    record = winner.to_dict()

    record["selection_scope"] = (
        "own_baseline_screening_only"
    )

    best_configuration_records.append(record)

best_by_configuration = pd.DataFrame(
    best_configuration_records
)


# ==========================================================
# 10. UPDATED SEPARATE MODEL REFERENCES
# ==========================================================

separate_best = best_by_algorithm[
    best_by_algorithm["system"] != "combined_ab"
].copy()

separate_best_any_algorithm = (
    best_by_configuration[
        best_by_configuration["system"]
        != "combined_ab"
    ].copy()
)


# ==========================================================
# 11. COMPARE ALL COMBINED TRIALS
# ==========================================================

comparison_records = []

for _, candidate in combined.iterrows():

    configuration = candidate["configuration"]
    model = candidate["model_name"]
    method = candidate["method"]
    trial = candidate["trial_id"]

    for evaluation_system in [
        "system_a",
        "system_b",
    ]:

        subgroup = subgroups[
            (subgroups["configuration"]
             == configuration)
            & (subgroups["model_name"] == model)
            & (subgroups["trial_id"] == trial)
            & (subgroups["evaluation_system"]
               == evaluation_system)
        ].iloc[0]

        original_reference = results[
            (results["system"] == evaluation_system)
            & (results["method"] == method)
            & (results["model_name"] == model)
            & (results["trial_id"] == "T00")
        ].iloc[0]

        same_algorithm_reference = separate_best[
            (separate_best["system"]
             == evaluation_system)
            & (separate_best["method"] == method)
            & (separate_best["model_name"] == model)
        ].iloc[0]

        best_any_reference = (
            separate_best_any_algorithm[
                (
                    separate_best_any_algorithm["system"]
                    == evaluation_system
                )
                & (
                    separate_best_any_algorithm["method"]
                    == method
                )
            ].iloc[0]
        )

        references = {
            "original_same_algorithm":
                original_reference,

            "updated_same_algorithm":
                same_algorithm_reference,

            "best_separate_any_algorithm":
                best_any_reference,
        }

        for reference_type, reference in (
            references.items()
        ):

            require(
                int(subgroup["evaluation_rows"])
                == int(reference["evaluation_rows"]),
                "Comparison row counts differ",
            )

            changes, passed, violation = (
                compare_metrics(
                    subgroup,
                    reference,
                )
            )

            comparison_records.append({
                "configuration": configuration,
                "method": method,
                "model_name": model,
                "trial_id": trial,
                "evaluation_system":
                    evaluation_system,
                "reference_type":
                    reference_type,
                "reference_model":
                    reference["model_name"],
                "reference_trial":
                    reference["trial_id"],
                "evaluation_rows":
                    int(subgroup["evaluation_rows"]),
                "combined_mae": subgroup["mae"],
                "reference_mae": reference["mae"],
                "combined_rmse": subgroup["rmse"],
                "reference_rmse": reference["rmse"],
                "combined_high_latency_mae":
                    subgroup["high_latency_mae"],
                "reference_high_latency_mae":
                    reference["high_latency_mae"],
                "mae_change_pct":
                    changes["mae"],
                "rmse_change_pct":
                    changes["rmse"],
                "high_latency_mae_change_pct":
                    changes["high_latency_mae"],
                "subgroup_screen_passed": passed,
                "worst_violation": violation,
                "own_baseline_eligible":
                    candidate["own_baseline_eligible"],
            })

comparisons = pd.DataFrame(comparison_records)

require(
    len(comparisons) == 216,
    "Expected 216 subgroup comparisons",
)


# ==========================================================
# 12. SUMMARIZE COMBINED MODEL PERFORMANCE
# ==========================================================

combined_summary_records = []

for _, candidate in combined.iterrows():

    subset = comparisons[
        (comparisons["configuration"]
         == candidate["configuration"])
        & (comparisons["model_name"]
           == candidate["model_name"])
        & (comparisons["trial_id"]
           == candidate["trial_id"])
    ]

    record = candidate.to_dict()

    for reference_type in [
        "original_same_algorithm",
        "updated_same_algorithm",
        "best_separate_any_algorithm",
    ]:

        comparison = subset[
            subset["reference_type"]
            == reference_type
        ]

        require(
            len(comparison) == 2,
            "Expected A and B subgroup comparisons",
        )

        weights = comparison[
            "evaluation_rows"
        ].to_numpy(dtype=float)

        pooled_reference_mae = np.average(
            comparison["reference_mae"],
            weights=weights,
        )

        pooled_reference_rmse = np.sqrt(
            np.average(
                comparison["reference_rmse"] ** 2,
                weights=weights,
            )
        )

        record[f"{reference_type}_passed"] = bool(
            comparison["subgroup_screen_passed"].all()
        )

        record[f"{reference_type}_worst_violation"] = (
            float(comparison["worst_violation"].max())
        )

        record[f"{reference_type}_pooled_mae"] = (
            float(pooled_reference_mae)
        )

        record[f"{reference_type}_pooled_rmse"] = (
            float(pooled_reference_rmse)
        )

        record[f"{reference_type}_mae_change_pct"] = (
            pct_change(
                candidate["mae"],
                pooled_reference_mae,
            )
        )

        record[f"{reference_type}_rmse_change_pct"] = (
            pct_change(
                candidate["rmse"],
                pooled_reference_rmse,
            )
        )

    record["combined_screen_passed"] = bool(
        candidate["own_baseline_eligible"]
        and record["updated_same_algorithm_passed"]
        and record["best_separate_any_algorithm_passed"]
    )

    combined_summary_records.append(record)

combined_summary = pd.DataFrame(
    combined_summary_records
)


# ==========================================================
# 13. SELECT PROMISING COMBINED CANDIDATES
# ==========================================================

combined_selection_records = []

for keys, group in (
    combined_summary.groupby(GROUP_KEYS)
):

    eligible = group[
        group["own_baseline_eligible"]
    ].copy()

    require(
        not eligible.empty,
        f"No eligible combined candidates: {keys}",
    )

    # Candidate 1:
    # Best overall MAE among own-baseline
    # eligible candidates.

    best_accuracy = rank_models(
        eligible
    ).iloc[0]

    record = best_accuracy.to_dict()

    record["selection_role"] = (
        "best_overall_accuracy"
    )

    combined_selection_records.append(record)

    # Candidate 2:
    # Prefer candidates passing both updated
    # subgroup comparisons.

    passed = eligible[
        eligible["combined_screen_passed"]
    ]

    if not passed.empty:

        balanced = rank_models(passed).iloc[0]

    else:

        # If none passes, retain the candidate
        # with the smallest worst violation.

        eligible["maximum_updated_violation"] = (
            eligible[
                [
                    "updated_same_algorithm_worst_violation",
                    "best_separate_any_algorithm_worst_violation",
                ]
            ].max(axis=1)
        )

        balanced = eligible.sort_values(
            [
                "maximum_updated_violation",
                "mae",
                "rmse",
                "high_latency_mae",
            ]
        ).iloc[0]

    record = balanced.to_dict()

    record["selection_role"] = (
        "best_subgroup_balance"
    )

    combined_selection_records.append(record)

combined_selections = pd.DataFrame(
    combined_selection_records
)


# ==========================================================
# 14. BUILD TRAINING-SIZE CONFIRMATION SHORTLIST
# ==========================================================

shortlist_records = []

# Retain both algorithms for each separate
# system/method combination.

for _, candidate in separate_best.iterrows():

    record = candidate.to_dict()

    record["selection_role"] = (
        "best_separate_algorithm"
    )

    shortlist_records.append(record)

# Retain promising combined candidates,
# including subgroup-balanced alternatives.

shortlist_records.extend(
    combined_selections.to_dict("records")
)

shortlist = pd.DataFrame(shortlist_records)

# A candidate may be both best accuracy and
# best subgroup balance. Train it only once.

roles = (
    shortlist.groupby(TRIAL_KEYS)["selection_role"]
    .agg(lambda values: "|".join(sorted(set(values))))
    .reset_index()
)

shortlist = (
    shortlist.drop(columns=["selection_role"])
    .drop_duplicates(TRIAL_KEYS)
    .merge(roles, on=TRIAL_KEYS, how="left")
)

shortlist["full_training_rows"] = (
    shortlist["configuration"]
    .map(FULL_TRAINING_ROWS)
)

shortlist["training_usage_pct"] = (
    shortlist["training_rows"]
    / shortlist["full_training_rows"]
    * 100.0
)

shortlist["requires_larger_size_confirmation"] = (
    shortlist["training_rows"]
    < shortlist["full_training_rows"]
)

shortlist["test_data_used"] = False
shortlist["deployment_validated"] = False

shortlist["confirmation_status"] = np.where(
    shortlist["requires_larger_size_confirmation"],
    "larger_size_review_required",
    "already_full_training_size",
)


# ==========================================================
# 15. GENERATE PROPOSED TRAINING-SIZE PLAN
# ==========================================================

training_plan = []

for _, candidate in shortlist.iterrows():

    current_rows = int(candidate["training_rows"])
    full_rows = int(candidate["full_training_rows"])

    proposed_sizes = sorted({
        size
        for size in [
            100000,
            400000,
            800000,
            full_rows,
        ]
        if current_rows < size <= full_rows
    })

    # Existing reference: no retraining required.

    reference = candidate.to_dict()

    reference["proposed_training_rows"] = current_rows
    reference["proposed_training_mode"] = (
        candidate["training_mode"]
    )
    reference["action"] = "reuse_existing_reference"

    training_plan.append(reference)

    # Larger sizes are proposals, not automatic
    # approval to train every listed model.

    for size in proposed_sizes:

        record = candidate.to_dict()

        record["proposed_training_rows"] = size

        record["proposed_training_mode"] = (
            "full"
            if size == full_rows
            else str(size)
        )

        record["action"] = "proposed_new_training"

        training_plan.append(record)

training_plan = pd.DataFrame(training_plan)


# ==========================================================
# 16. SAVE ANALYSIS REPORTS
# ==========================================================

save_csv(
    verification_records,
    "verification_results.csv",
)

save_csv(
    coverage_records,
    "hyperparameter_coverage.csv",
)

save_csv(
    baseline_comparisons,
    "baseline_vs_tuned.csv",
)

save_csv(
    best_by_algorithm,
    "best_by_algorithm.csv",
)

save_csv(
    best_by_configuration,
    "best_by_configuration.csv",
)

save_csv(
    comparisons,
    "combined_vs_tuned_separate.csv",
)

save_csv(
    combined_summary,
    "combined_subgroup_analysis.csv",
)

save_csv(
    combined_selections,
    "combined_candidate_selections.csv",
)

save_csv(
    results.sort_values(
        [
            "configuration",
            "model_name",
            "mae",
            "rmse",
        ]
    ),
    "final_candidate_rankings.csv",
)

save_csv(
    shortlist,
    "training_size_confirmation_candidates.csv",
)

save_csv(
    training_plan,
    "proposed_training_size_plan.csv",
)


# ==========================================================
# 17. GENERATE FINAL ANALYSIS SUMMARY
# ==========================================================

analysis_summary = {
    "analysis_version": 1,
    "source_tuning_version": 2,

    "comparison_models_verified": len(results),
    "baseline_models": int(
        results["trial_id"].eq("T00").sum()
    ),
    "new_tuning_trials": int(
        results["trial_id"].ne("T00").sum()
    ),

    "candidate_groups_verified":
        len(verification_records),

    "subgroup_records_verified":
        len(subgroups),

    "subgroup_comparisons":
        len(comparisons),

    "combined_trials_analyzed":
        len(combined_summary),

    "combined_own_baseline_eligible": int(
        combined_summary[
            "own_baseline_eligible"
        ].sum()
    ),

    "combined_passing_updated_screen": int(
        combined_summary[
            "combined_screen_passed"
        ].sum()
    ),

    "best_by_algorithm_count":
        len(best_by_algorithm),

    "best_by_configuration_count":
        len(best_by_configuration),

    "training_size_confirmation_candidates":
        len(shortlist),

    "candidates_requiring_larger_size_review": int(
        shortlist[
            "requires_larger_size_confirmation"
        ].sum()
    ),

    "proposed_new_training_runs": int(
        training_plan["action"]
        .eq("proposed_new_training").sum()
    ),

    "screening_thresholds_pct": THRESHOLDS,

    "hyperparameter_tuning_completed": True,

    "comparison_against_tuned_separate_models_completed":
        True,

    "report_verification_completed": True,
    "independent_model_reverification_completed": False,

    "training_size_plan_approved": False,
    "final_training_size_confirmed": False,
    "final_features_selected": False,
    "final_model_selected": False,

    "new_models_trained": 0,
    "test_data_used": False,
    "deployment_validated": False,

    "input_signature": input_signature,
}

(
    OUTPUT_ROOT / "tuning_analysis_summary.json"
).write_text(
    json.dumps(
        analysis_summary,
        indent=4,
        allow_nan=False,
    ),
    encoding="utf-8",
)

print()
print("=" * 75)
print("TUNING ANALYSIS SUMMARY")
print("=" * 75)

print(
    json.dumps(
        analysis_summary,
        indent=4,
        allow_nan=False,
    )
)

print()
print(f"Output: {OUTPUT_ROOT}")
print("No new models were trained.")
print("Test data was not used.")
print("Review the proposed training-size plan.")
print("Next: File 67 training-size confirmation.")

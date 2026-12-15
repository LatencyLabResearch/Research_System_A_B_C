
import json
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd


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

ABLATION_ROOT = (
    OPTIMIZATION_ROOT / "feature_ablation"
)

SHORTLIST_PATH = (
    OPTIMIZATION_ROOT
    / "feature_selection"
    / "100000"
    / "shortlisted_400k_candidates.csv"
)

OUTPUT_ROOT = (
    OPTIMIZATION_ROOT
    / "feature_confirmation"
    / "400000"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2. RESEARCH CONFIGURATION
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

KEY_COLUMNS = GROUP_COLUMNS + ["variant"]

CONFIGURATION_NAMES = {
    ("system_a", "within_experiment"): "AW",
    ("system_a", "unseen_experiments"): "AU",
    ("system_b", "within_experiment"): "BW",
    ("system_b", "unseen_experiments"): "BU",
    ("combined_ab", "within_experiment"): "CW",
    ("combined_ab", "unseen_experiments"): "CU",
}

EXPECTED_VALIDATION_ROWS = {
    "AW": 330399,
    "AU": 161744,
    "BW": 374876,
    "BU": 183629,
    "CW": 705275,
    "CU": 345373,
}

EXPECTED_100K_RESULTS = 412
EXPECTED_400K_RESULTS = 70

MAE_TOLERANCE = 1.0
RMSE_TOLERANCE = 3.0
HIGH_LATENCY_TOLERANCE = 3.0
SUBGROUP_TOLERANCE = 1.0

MAX_JOINT_PER_GROUP = 1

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
# 3. HELPER FUNCTIONS
# ============================================================

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def parse_features(value):

    result = json.loads(value)

    if not isinstance(result, list):
        raise ValueError("Invalid feature list")

    if len(result) != len(set(result)):
        raise ValueError("Duplicate features")

    return result


def is_false(value):

    return str(value).strip().lower() == "false"


def check_features(features, family, method):

    feature_set = set(features)

    reasons = []

    if "active_connections" not in feature_set:
        reasons.append(
            "active_connections removed"
        )

    if not feature_set.intersection(CPU_FEATURES):
        reasons.append(
            "All CPU features removed"
        )

    if (
        family == "F3_v2"
        and method == "unseen_experiments"
        and not feature_set.intersection(
            HISTORICAL_FEATURES
        )
    ):
        reasons.append(
            "All historical latency features removed"
        )

    return reasons


# ============================================================
# 4. LOAD AND VERIFY ABLATION RESULTS
# ============================================================

def load_ablation_results(size):

    frames = []
    verification = []

    for system in SYSTEMS:

        for method in METHODS:

            configuration = CONFIGURATION_NAMES[
                (system, method)
            ]

            for family in FAMILIES:

                for model in MODELS:

                    directory = (
                        ABLATION_ROOT
                        / system
                        / method
                        / str(size)
                        / family
                        / model
                    )

                    result_path = (
                        directory
                        / "ablation_results.csv"
                    )

                    summary_path = (
                        directory
                        / "ablation_summary.json"
                    )

                    reference_path = (
                        directory
                        / "progressive_reference_comparison.json"
                    )

                    for path in [
                        result_path,
                        summary_path,
                        reference_path,
                    ]:

                        if not path.is_file():
                            raise FileNotFoundError(path)

                    frame = pd.read_csv(result_path)

                    summary = read_json(summary_path)

                    reference = read_json(reference_path)

                    identity = {
                        "system": system,
                        "method": method,
                        "feature_set": family,
                        "model_name": model,
                    }

                    for column, expected in identity.items():

                        if not frame[column].eq(expected).all():
                            raise ValueError(
                                f"Incorrect identity: {directory}"
                            )

                    if not frame["training_rows"].eq(size).all():
                        raise ValueError(
                            f"Incorrect training size: {directory}"
                        )

                    if not frame["sampling_seed"].eq(42).all():
                        raise ValueError(
                            f"Incorrect sampling seed: {directory}"
                        )

                    if not frame["ablation_version"].eq(2).all():
                        raise ValueError(
                            f"Incorrect ablation version: {directory}"
                        )

                    if not frame["validation_mode"].eq("full").all():
                        raise ValueError(
                            f"Incomplete validation: {directory}"
                        )

                    if not frame["test_data_used"].map(is_false).all():
                        raise ValueError(
                            f"Test data usage detected: {directory}"
                        )

                    expected_rows = (
                        EXPECTED_VALIDATION_ROWS[configuration]
                    )

                    if not frame["evaluation_rows"].eq(
                        expected_rows
                    ).all():

                        raise ValueError(
                            f"Incorrect validation rows: {directory}"
                        )

                    if summary["requested_run_complete"] is not True:
                        raise ValueError(
                            f"Incomplete requested runs: {directory}"
                        )

                    if size == 100000:

                        if (
                            summary["all_applicable_variants_complete"]
                            is not True
                        ):
                            raise ValueError(
                                f"Incomplete 100K results: {directory}"
                            )

                    if reference["reference_consistent"] is not True:
                        raise ValueError(
                            f"Reference mismatch: {directory}"
                        )

                    if summary["test_data_used"] is not False:
                        raise ValueError(
                            f"Invalid summary: {directory}"
                        )

                    if frame["variant"].duplicated().any():
                        raise ValueError(
                            f"Duplicate variants: {directory}"
                        )

                    if frame["variant"].eq("A00").sum() != 1:
                        raise ValueError(
                            f"Invalid A00 reference: {directory}"
                        )

                    if len(frame) != summary["completed_count"]:
                        raise ValueError(
                            f"Result count mismatch: {directory}"
                        )

                    if set(frame["variant"]) != set(
                        summary["completed_variants"]
                    ):
                        raise ValueError(
                            f"Completed variant mismatch: {directory}"
                        )

                    metric_columns = [
                        "mae",
                        "rmse",
                        "r2",
                        "high_latency_mae",
                    ]

                    if system == "combined_ab":

                        for source in ["system_a", "system_b"]:

                            metric_columns.extend([
                                f"{source}_mae",
                                f"{source}_rmse",
                                f"{source}_high_latency_mae",
                            ])

                    if not np.isfinite(
                        frame[metric_columns].to_numpy(dtype=float)
                    ).all():

                        raise ValueError(
                            f"Invalid metrics: {directory}"
                        )

                    for column in metric_columns:

                        if column != "r2":

                            if frame[column].lt(0).any():
                                raise ValueError(
                                    f"Negative error metric: {directory}"
                                )

                    for _, row in frame.iterrows():

                        base = parse_features(
                            row["base_features"]
                        )

                        features = parse_features(
                            row["features"]
                        )

                        removed = parse_features(
                            row["removed_features"]
                        )

                        expected_features = [
                            feature for feature in base
                            if feature not in removed
                        ]

                        if features != expected_features:
                            raise ValueError(
                                f"Feature mismatch: {directory}"
                            )

                        if not set(removed).issubset(base):
                            raise ValueError(
                                f"Unknown removed feature: {directory}"
                            )

                        if len(features) != row["feature_count"]:
                            raise ValueError(
                                f"Feature count mismatch: {directory}"
                            )

                    frame["configuration"] = configuration

                    frames.append(frame)

                    verification.append({
                        **identity,
                        "configuration": configuration,
                        "training_size": size,
                        "result_count": len(frame),
                        "reference_consistent": True,
                        "requested_run_complete": True,
                        "test_data_used": False,
                        "verification_passed": True,
                    })

    result = pd.concat(
        frames,
        ignore_index=True
    )

    expected_count = (
        EXPECTED_100K_RESULTS
        if size == 100000
        else EXPECTED_400K_RESULTS
    )

    if len(result) != expected_count:
        raise ValueError(
            f"Expected {expected_count}, found {len(result)}"
        )

    if result.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate model identities")

    return result, pd.DataFrame(verification)


# ============================================================
# 5. RECALCULATE RELATIVE METRIC CHANGES
# ============================================================

def calculate_changes(frame):

    result = frame.copy()

    metrics = [
        "mae",
        "rmse",
        "high_latency_mae",
    ]

    for source in ["system_a", "system_b"]:

        metrics.extend([
            f"{source}_mae",
            f"{source}_rmse",
            f"{source}_high_latency_mae",
        ])

    for metric in metrics:

        result[f"{metric}_change_pct"] = np.nan

    for _, group in result.groupby(GROUP_COLUMNS):

        reference = group.loc[
            group["variant"].eq("A00")
        ].iloc[0]

        for metric in metrics:

            baseline = reference[metric]

            if pd.isna(baseline):
                continue

            if baseline == 0:

                changes = np.where(
                    group[metric].eq(0),
                    0.0,
                    np.inf,
                )

            else:

                changes = (
                    (group[metric] - baseline)
                    / baseline
                    * 100
                )

            result.loc[
                group.index,
                f"{metric}_change_pct"
            ] = changes

    return result


# ============================================================
# 6. SCREENING RULES
# ============================================================

def screening_reasons(row, suffix):

    reasons = []

    limits = {
        "mae": MAE_TOLERANCE,
        "rmse": RMSE_TOLERANCE,
        "high_latency_mae": HIGH_LATENCY_TOLERANCE,
    }

    if row["system"] == "combined_ab":

        for source in ["system_a", "system_b"]:

            limits[f"{source}_mae"] = SUBGROUP_TOLERANCE

            limits[f"{source}_rmse"] = RMSE_TOLERANCE

            limits[
                f"{source}_high_latency_mae"
            ] = HIGH_LATENCY_TOLERANCE

    for metric, tolerance in limits.items():

        column = (
            f"{metric}_change_pct_{suffix}"
        )

        value = row[column]

        if not np.isfinite(value):

            reasons.append(
                f"{column}: invalid value"
            )

        elif value > tolerance:

            reasons.append(
                f"{column}: {value:.4f}% > {tolerance}%"
            )

    features = parse_features(
        row[f"features_{suffix}"]
    )

    reasons.extend(
        check_features(
            features,
            row["feature_set"],
            row["method"],
        )
    )

    return reasons


# ============================================================
# 7. LOAD BOTH TRAINING SIZES
# ============================================================

print("=" * 70)
print("400K FEATURE CONFIRMATION ANALYSIS")
print("=" * 70)

results_100k, verification_100k = (
    load_ablation_results(100000)
)

results_400k, verification_400k = (
    load_ablation_results(400000)
)

results_100k = calculate_changes(results_100k)
results_400k = calculate_changes(results_400k)

shortlist = pd.read_csv(SHORTLIST_PATH)

if len(shortlist) != EXPECTED_400K_RESULTS:
    raise ValueError("Unexpected shortlist size")

if shortlist.duplicated(KEY_COLUMNS).any():
    raise ValueError("Duplicate shortlist entries")

expected_keys = set(
    shortlist[KEY_COLUMNS].itertuples(
        index=False,
        name=None,
    )
)

actual_keys = set(
    results_400k[KEY_COLUMNS].itertuples(
        index=False,
        name=None,
    )
)

if expected_keys != actual_keys:

    raise ValueError(
        f"Shortlist mismatch. "
        f"Missing: {expected_keys - actual_keys}; "
        f"Unexpected: {actual_keys - expected_keys}"
    )

print("100K results verified:", len(results_100k))
print("400K results verified:", len(results_400k))
print("Exact shortlist match: True")


# ============================================================
# 8. MATCH IDENTICAL VARIANTS ACROSS SIZES
# ============================================================

comparison = results_400k.merge(
    results_100k,
    on=KEY_COLUMNS,
    how="left",
    suffixes=("_400k", "_100k"),
    validate="one_to_one",
    indicator=True,
)

if not comparison["_merge"].eq("both").all():
    raise ValueError("Missing 100K comparison")

comparison = comparison.drop(columns="_merge")

for _, row in comparison.iterrows():

    if parse_features(
        row["features_100k"]
    ) != parse_features(
        row["features_400k"]
    ):

        raise ValueError(
            "Feature mismatch between training sizes"
        )

    if (
        row["evaluation_rows_100k"]
        != row["evaluation_rows_400k"]
    ):
        raise ValueError(
            "Validation count mismatch between sizes"
        )

comparison["configuration"] = (
    comparison["configuration_400k"]
)

comparison["screening_reasons_100k"] = (
    comparison.apply(
        lambda row: "; ".join(
            screening_reasons(row, "100k")
        ),
        axis=1,
    )
)

comparison["screening_reasons_400k"] = (
    comparison.apply(
        lambda row: "; ".join(
            screening_reasons(row, "400k")
        ),
        axis=1,
    )
)

comparison["eligible_100k"] = (
    comparison["screening_reasons_100k"].eq("")
)

comparison["eligible_400k"] = (
    comparison["screening_reasons_400k"].eq("")
)

comparison["stable_eligible"] = (
    comparison["eligible_100k"]
    & comparison["eligible_400k"]
)

comparison["mae_improvement_maintained"] = (
    comparison["mae_change_pct_100k"].lt(0)
    & comparison["mae_change_pct_400k"].lt(0)
)

comparison["relative_mae_change_shift_pp"] = (
    comparison["mae_change_pct_400k"]
    - comparison["mae_change_pct_100k"]
)

comparison["absolute_mae_change_ms"] = (
    comparison["mae_400k"]
    - comparison["mae_100k"]
)


# ============================================================
# 9. CLASSIFY FEATURE STABILITY
# ============================================================

def classify(row):

    if row["variant"] == "A00":
        return "reference"

    if (
        row["stable_eligible"]
        and row["mae_improvement_maintained"]
    ):
        return "stable_improvement"

    if row["stable_eligible"]:
        return "stable_acceptable"

    if (
        row["eligible_100k"]
        and not row["eligible_400k"]
    ):
        return "not_confirmed_at_400k"

    if (
        not row["eligible_100k"]
        and row["eligible_400k"]
    ):
        return "improved_at_400k_only"

    return "not_eligible"


comparison["stability_classification"] = (
    comparison.apply(classify, axis=1)
)

comparison = comparison.sort_values(
    GROUP_COLUMNS + [
        "mae_400k",
        "rmse_400k",
        "feature_count_400k",
    ]
).reset_index(drop=True)


# ============================================================
# 10. IDENTIFY BEST CANDIDATES
# ============================================================

ranked = comparison.sort_values([
    "mae_400k",
    "rmse_400k",
    "feature_count_400k",
])

best_by_configuration = (
    ranked.groupby(
        ["system", "method"],
        sort=False,
    )
    .head(1)
    .copy()
)

best_by_algorithm = (
    ranked.groupby(
        ["system", "method", "model_name"],
        sort=False,
    )
    .head(1)
    .copy()
)

stable_candidates = comparison.loc[
    comparison["stable_eligible"]
].copy()


# ============================================================
# 11. GENERATE RESTRICTED JOINT REMOVALS
# ============================================================

joint_proposals = []

for identity, group in comparison.groupby(
    GROUP_COLUMNS,
    sort=True,
):

    system, method, family, model = identity

    reference = group.loc[
        group["variant"].eq("A00")
    ].iloc[0]

    base_features = parse_features(
        reference["features_400k"]
    )

    candidates = group.loc[
        group["stable_eligible"]
        & group["variant"].ne("A00")
    ].sort_values([
        "mae_400k",
        "rmse_400k",
        "feature_count_400k",
    ])

    known_feature_sets = set()

    previous_group = results_100k

    for column, value in zip(
        GROUP_COLUMNS,
        identity,
    ):

        previous_group = previous_group.loc[
            previous_group[column].eq(value)
        ]

    for value in previous_group["features"]:

        known_feature_sets.add(
            tuple(parse_features(value))
        )

    proposed_sets = set()

    group_proposals = []

    for first, second in combinations(
        candidates.to_dict("records"),
        2,
    ):

        removed = set(
            parse_features(
                first["removed_features_400k"]
            )
        ).union(
            parse_features(
                second["removed_features_400k"]
            )
        )

        features = [
            feature for feature in base_features
            if feature not in removed
        ]

        feature_key = tuple(features)

        if feature_key in known_feature_sets:
            continue

        if feature_key in proposed_sets:
            continue

        if check_features(
            features,
            family,
            method,
        ):
            continue

        proposed_sets.add(feature_key)

        group_proposals.append({
            "system": system,
            "method": method,
            "configuration": (
                CONFIGURATION_NAMES[(system, method)]
            ),
            "feature_set": family,
            "model_name": model,
            "parent_variant_1": first["variant"],
            "parent_variant_2": second["variant"],
            "base_features": json.dumps(base_features),
            "features": json.dumps(features),
            "removed_features": json.dumps([
                feature for feature in base_features
                if feature in removed
            ]),
            "feature_count": len(features),
            "parent_1_mae_400k": first["mae_400k"],
            "parent_2_mae_400k": second["mae_400k"],
            "reference_mae_400k": reference["mae_400k"],
            "reference_rmse_400k": reference["rmse_400k"],
            "training_rows": 400000,
            "evaluation_rows": reference["evaluation_rows_400k"],
            "status": "proposal_not_trained",
        })

    group_proposals.sort(
        key=lambda row: (
            max(
                row["parent_1_mae_400k"],
                row["parent_2_mae_400k"],
            ),
            row["feature_count"],
        )
    )

    for index, proposal in enumerate(
        group_proposals[:MAX_JOINT_PER_GROUP],
        start=1,
    ):

        proposal["joint_variant"] = f"J{index:02d}"

        joint_proposals.append(proposal)


JOINT_COLUMNS = GROUP_COLUMNS + [
    "configuration",
    "joint_variant",
    "parent_variant_1",
    "parent_variant_2",
    "base_features",
    "features",
    "removed_features",
    "feature_count",
    "parent_1_mae_400k",
    "parent_2_mae_400k",
    "reference_mae_400k",
    "reference_rmse_400k",
    "training_rows",
    "evaluation_rows",
    "status",
]

joint_frame = pd.DataFrame(
    joint_proposals,
    columns=JOINT_COLUMNS,
)


# ============================================================
# 12. SELECT PRELIMINARY FULL-DATA CANDIDATES
# ============================================================

full_data_candidates = []

for _, group in comparison.groupby(
    GROUP_COLUMNS,
    sort=True,
):

    reference = group.loc[
        group["variant"].eq("A00")
    ].copy()

    reference["selection_reason"] = (
        "mandatory_full_data_reference"
    )

    full_data_candidates.append(reference)

    eligible = group.loc[
        group["stable_eligible"]
        & group["variant"].ne("A00")
    ].sort_values([
        "mae_400k",
        "rmse_400k",
        "feature_count_400k",
    ])

    if not eligible.empty:

        selected = eligible.head(1).copy()

        selected["selection_reason"] = (
            "best_stable_reduced_candidate"
        )

        full_data_candidates.append(selected)

full_data_frame = pd.concat(
    full_data_candidates,
    ignore_index=True,
)

full_data_frame["selection_status"] = (
    "provisional_pending_joint_results"
)


# ============================================================
# 13. SAVE ALL REPORTS
# ============================================================

verification = pd.concat([
    verification_100k,
    verification_400k,
], ignore_index=True)

verification.to_csv(
    OUTPUT_ROOT / "verification_results.csv",
    index=False,
)

comparison.to_csv(
    OUTPUT_ROOT / "comparison_100k_vs_400k.csv",
    index=False,
)

stable_candidates.to_csv(
    OUTPUT_ROOT / "stable_feature_candidates.csv",
    index=False,
)

best_by_configuration.to_csv(
    OUTPUT_ROOT / "best_by_configuration.csv",
    index=False,
)

best_by_algorithm.to_csv(
    OUTPUT_ROOT / "best_by_algorithm.csv",
    index=False,
)

joint_frame.to_csv(
    OUTPUT_ROOT / "joint_ablation_candidates.csv",
    index=False,
)

full_data_frame.to_csv(
    OUTPUT_ROOT / "preliminary_full_data_candidates.csv",
    index=False,
)

stability_summary = (
    comparison.groupby([
        "configuration",
        "stability_classification",
    ])
    .size()
    .reset_index(name="candidate_count")
)

stability_summary.to_csv(
    OUTPUT_ROOT / "stability_summary.csv",
    index=False,
)


# ============================================================
# 14. FINAL ANALYSIS SUMMARY
# ============================================================

summary = {
    "verified_100k_results": len(results_100k),
    "verified_400k_results": len(results_400k),
    "verified_400k_configurations": 24,
    "exact_shortlist_match": True,
    "stable_eligible_count": int(
        comparison["stable_eligible"].sum()
    ),
    "stable_reduced_candidate_count": int(
        (
            comparison["stable_eligible"]
            & comparison["variant"].ne("A00")
        ).sum()
    ),
    "stable_improvement_count": int(
        comparison["stability_classification"]
        .eq("stable_improvement")
        .sum()
    ),
    "joint_candidate_count": len(joint_frame),
    "preliminary_full_data_candidate_count": (
        len(full_data_frame)
    ),
    "thresholds": {
        "mae_pct": MAE_TOLERANCE,
        "rmse_pct": RMSE_TOLERANCE,
        "high_latency_mae_pct": HIGH_LATENCY_TOLERANCE,
        "subgroup_mae_pct": SUBGROUP_TOLERANCE,
    },
    "maximum_joint_candidates_per_group": (
        MAX_JOINT_PER_GROUP
    ),
    "test_data_used": False,
    "joint_ablation_completed": False,
    "full_data_confirmation_completed": False,
    "hyperparameter_tuning_completed": False,
    "final_features_selected": False,
    "deployment_validated": False,
}

(OUTPUT_ROOT / "confirmation_summary.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8",
)

print()
print("=" * 70)
print("BEST 400K MODELS BY CONFIGURATION")
print("=" * 70)

print(
    best_by_configuration[[
        "configuration",
        "feature_set",
        "model_name",
        "variant",
        "mae_400k",
        "rmse_400k",
        "r2_400k",
    ]].to_string(index=False)
)

print()
print(json.dumps(summary, indent=4))

print()
print("=" * 70)
print("400K FEATURE CONFIRMATION ANALYSIS COMPLETED")
print("=" * 70)

print("Output directory:", OUTPUT_ROOT)
print("No model training was performed.")
print("Test dataset was not used.")
print("Joint candidates are proposals only.")
print("Final features have not been selected.")

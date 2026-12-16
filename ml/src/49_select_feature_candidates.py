
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

# =====================================================
# 1. PATH CONFIGURATION
# =====================================================

ML_ROOT = Path(__file__).resolve().parents[1]

ABLATION_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_optimization"
    / "feature_ablation"
)

OUTPUT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_optimization"
    / "feature_selection"
    / "100000"
)

# =====================================================
# 2. RESEARCH CONFIGURATION
# =====================================================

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

TRAINING_SIZE = 100_000

EXPECTED_TOTAL_RESULTS = 412

GROUP_COLUMNS = [
    "system",
    "method",
    "feature_set",
    "model_name",
]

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

HISTORICAL_FEATURES = {
    "rolling_avg_latency_5s",
    "p95_latency_5s",
    "p99_latency_5s",
}

CPU_FEATURES = {
    "cpu_utilization_pct",
    "rolling_avg_cpu_5s",
}

# =====================================================
# 3. COMMAND-LINE ARGUMENTS
# =====================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--mae-tolerance",
    type=float,
    default=1.0,
)

parser.add_argument(
    "--rmse-tolerance",
    type=float,
    default=3.0,
)

parser.add_argument(
    "--high-latency-tolerance",
    type=float,
    default=3.0,
)

parser.add_argument(
    "--subgroup-tolerance",
    type=float,
    default=1.0,
)

parser.add_argument(
    "--top-k",
    type=int,
    default=2,
)

args = parser.parse_args()

if args.top_k < 1:
    raise ValueError("--top-k must be at least 1.")

for tolerance in [
    args.mae_tolerance,
    args.rmse_tolerance,
    args.high_latency_tolerance,
    args.subgroup_tolerance,
]:
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerances must be finite and non-negative.")

# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )

def parse_feature_list(value):

    if isinstance(value, list):
        return value

    parsed = json.loads(value)

    if not isinstance(parsed, list):
        raise ValueError(
            f"Invalid feature list: {value}"
        )

    return parsed

def percentage_change(current, reference):

    if not np.isfinite(current):
        return np.nan

    if not np.isfinite(reference):
        return np.nan

    if reference == 0:
        return 0.0 if current == 0 else np.nan

    return (
        (current - reference)
        / reference
        * 100.0
    )

def is_false(value):

    return str(value).strip().lower() == "false"

def expected_variants(system, family):

    variants = {
        f"A{i:02d}"
        for i in range(20)
    }

    if family == "F2_v2":

        variants -= {
            "A07",
            "A08",
            "A09",
            "A10",
            "A19",
        }

    if system == "system_a":

        variants.discard("A18")

    return variants

# =====================================================
# 5. LOAD AND VERIFY ALL REPORTS
# =====================================================

frames = []

verification_records = []

for system, method, family, model in itertools.product(
    SYSTEMS,
    METHODS,
    FAMILIES,
    MODELS,
):

    report_dir = (
        ABLATION_ROOT
        / system
        / method
        / str(TRAINING_SIZE)
        / family
        / model
    )

    results_path = (
        report_dir / "ablation_results.csv"
    )

    summary_path = (
        report_dir / "ablation_summary.json"
    )

    reference_path = (
        report_dir
        / "progressive_reference_comparison.json"
    )

    for path in [
        results_path,
        summary_path,
        reference_path,
    ]:

        if not path.is_file():

            raise FileNotFoundError(path)

    frame = pd.read_csv(results_path)

    summary = read_json(summary_path)

    reference = read_json(reference_path)

    expected_count = (
        EXPECTED_VARIANT_COUNTS[system][family]
    )

    configuration = CONFIGURATION_NAMES[
        (system, method)
    ]

    # Verify the number of variants.

    if len(frame) != expected_count:

        raise RuntimeError(
            f"Incorrect result count: {report_dir}"
        )

    if set(frame["variant"]) != expected_variants(
        system,
        family,
    ):

        raise RuntimeError(
            f"Incorrect variant IDs: {report_dir}"
        )

    # Verify configuration identity.

    for column, expected_value in {
        "system": system,
        "method": method,
        "feature_set": family,
        "model_name": model,
    }.items():

        if not frame[column].eq(
            expected_value
        ).all():

            raise RuntimeError(
                f"Configuration mismatch: {column}"
            )

    if frame["variant"].duplicated().any():

        raise RuntimeError(
            f"Duplicate variants: {report_dir}"
        )

    if not frame["training_rows"].eq(
        TRAINING_SIZE
    ).all():

        raise RuntimeError(
            f"Training size mismatch: {report_dir}"
        )

    if not frame["sampling_seed"].eq(42).all():

        raise RuntimeError(
            f"Sampling seed mismatch: {report_dir}"
        )

    if not frame["ablation_version"].eq(2).all():

        raise RuntimeError(
            f"Ablation version mismatch: {report_dir}"
        )

    if not frame["validation_mode"].eq(
        "full"
    ).all():

        raise RuntimeError(
            f"Validation mode mismatch: {report_dir}"
        )

    if not frame["test_data_used"].map(
        is_false
    ).all():

        raise RuntimeError(
            f"Unexpected test usage: {report_dir}"
        )

    if not frame["evaluation_rows"].eq(
        EXPECTED_VALIDATION_ROWS[configuration]
    ).all():

        raise RuntimeError(
            f"Validation row mismatch: {report_dir}"
        )

    # Verify summary and reference comparison.

    if (
        summary["all_applicable_variants_complete"]
        is not True
    ):

        raise RuntimeError(
            f"Incomplete ablation: {report_dir}"
        )

    if summary["completed_count"] != expected_count:

        raise RuntimeError(
            f"Completion count mismatch: {report_dir}"
        )

    if reference["reference_consistent"] is not True:

        raise RuntimeError(
            f"A00 reference mismatch: {report_dir}"
        )

    if summary["reference_consistent"] is not True:

        raise RuntimeError(
            f"Summary reference mismatch: {report_dir}"
        )

    if summary["test_data_used"] is not False:

        raise RuntimeError(
            f"Unexpected test usage: {report_dir}"
        )

    # Verify required metrics.

    required_metrics = [
        "mae",
        "rmse",
        "r2",
        "high_latency_mae",
    ]

    if system == "combined_ab":

        required_metrics += [
            "system_a_mae",
            "system_b_mae",
            "system_a_rmse",
            "system_b_rmse",
            "system_a_high_latency_mae",
            "system_b_high_latency_mae",
        ]

    for metric in required_metrics:

        values = pd.to_numeric(
            frame[metric],
            errors="coerce",
        )

        if not np.isfinite(values).all():

            raise RuntimeError(
                f"Invalid metric {metric}: {report_dir}"
            )

        if metric != "r2" and (values < 0).any():

            raise RuntimeError(
                f"Negative error metric: {metric}"
            )

    if system == "combined_ab":

        for source in ["system_a", "system_b"]:

            source_config = CONFIGURATION_NAMES[
                (source, method)
            ]

            if not frame[
                f"{source}_evaluation_rows"
            ].eq(
                EXPECTED_VALIDATION_ROWS[source_config]
            ).all():

                raise RuntimeError(
                    f"Subgroup row mismatch: {report_dir}"
                )

        total_rows = frame["evaluation_rows"]

        weighted_mae = (
            frame["system_a_mae"]
            * frame["system_a_evaluation_rows"]
            +
            frame["system_b_mae"]
            * frame["system_b_evaluation_rows"]
        ) / total_rows

        weighted_rmse = np.sqrt(
            (
                frame["system_a_rmse"] ** 2
                * frame["system_a_evaluation_rows"]
                +
                frame["system_b_rmse"] ** 2
                * frame["system_b_evaluation_rows"]
            ) / total_rows
        )

        if not np.allclose(
            weighted_mae,
            frame["mae"],
            rtol=1e-6,
            atol=1e-5,
        ):

            raise RuntimeError(
                f"Weighted MAE mismatch: {report_dir}"
            )

        if not np.allclose(
            weighted_rmse,
            frame["rmse"],
            rtol=1e-6,
            atol=1e-5,
        ):

            raise RuntimeError(
                f"Weighted RMSE mismatch: {report_dir}"
            )

    frame["configuration"] = configuration

    frames.append(frame)

    verification_records.append({
        "configuration": configuration,
        "system": system,
        "method": method,
        "feature_set": family,
        "model_name": model,
        "expected_variants": expected_count,
        "completed_variants": len(frame),
        "reference_consistent": True,
        "test_data_used": False,
        "verification_passed": True,
    })

    print(
        f"Verified: {configuration} | "
        f"{family} | {model} | "
        f"{len(frame)} variants"
    )

# =====================================================
# 6. CONSOLIDATE ALL 412 RESULTS
# =====================================================

results = pd.concat(
    frames,
    ignore_index=True,
)

if len(results) != EXPECTED_TOTAL_RESULTS:

    raise RuntimeError(
        f"Expected 412 results, found {len(results)}"
    )

if results.duplicated(
    GROUP_COLUMNS + ["variant"]
).any():

    raise RuntimeError(
        "Duplicate experiment identities detected."
    )

# =====================================================
# 7. RECALCULATE ABLATION PERFORMANCE CHANGES
# =====================================================

analysis_frames = []

for _, group in results.groupby(
    GROUP_COLUMNS,
    sort=False,
):

    group = group.copy()

    baseline = group.loc[
        group["variant"] == "A00"
    ]

    if len(baseline) != 1:

        raise RuntimeError(
            "Exactly one A00 baseline is required."
        )

    baseline = baseline.iloc[0]

    metrics = [
        "mae",
        "rmse",
        "high_latency_mae",
    ]

    if baseline["system"] == "combined_ab":

        metrics += [
            "system_a_mae",
            "system_b_mae",
            "system_a_rmse",
            "system_b_rmse",
            "system_a_high_latency_mae",
            "system_b_high_latency_mae",
        ]

    for metric in metrics:

        group[f"reference_{metric}"] = (
            baseline[metric]
        )

        group[f"{metric}_change_pct"] = (
            group[metric].apply(
                lambda value: percentage_change(
                    value,
                    baseline[metric],
                )
            )
        )

    group["r2_difference"] = (
        group["r2"] - baseline["r2"]
    )

    analysis_frames.append(group)

results = pd.concat(
    analysis_frames,
    ignore_index=True,
)

# =====================================================
# 8. CLASSIFY FEATURE REMOVAL IMPACT
# =====================================================

def classify_impact(change):

    if not np.isfinite(change):
        return "invalid"

    if change < 0:
        return "improved"

    if change <= args.mae_tolerance:
        return "small_degradation"

    if change <= 3:
        return "investigate"

    if change <= 5:
        return "prefer_retention"

    return "strong_retention_candidate"

results["impact_classification"] = (
    results["mae_change_pct"].apply(
        classify_impact
    )
)

# =====================================================
# 9. CHECK SCREENING ELIGIBILITY
# =====================================================

def evaluate_eligibility(row):

    reasons = []

    features = set(
        parse_feature_list(row["features"])
    )

    # Protect the most consistently useful
    # feature identified by ablation.

    if "active_connections" not in features:

        reasons.append(
            "active_connections_removed"
        )

    # Preserve CPU information.

    if not features.intersection(CPU_FEATURES):

        reasons.append(
            "all_cpu_information_removed"
        )

    # Protect historical information for
    # unseen F3 experiments.

    if (
        row["method"] == "unseen_experiments"
        and row["feature_set"] == "F3_v2"
        and not features.intersection(
            HISTORICAL_FEATURES
        )
    ):

        reasons.append(
            "all_historical_latency_removed"
        )

    metric_limits = {
        "mae_change_pct":
            args.mae_tolerance,

        "rmse_change_pct":
            args.rmse_tolerance,

        "high_latency_mae_change_pct":
            args.high_latency_tolerance,
    }

    if row["system"] == "combined_ab":

        metric_limits.update({

            "system_a_mae_change_pct":
                args.subgroup_tolerance,

            "system_b_mae_change_pct":
                args.subgroup_tolerance,

            "system_a_rmse_change_pct":
                args.rmse_tolerance,

            "system_b_rmse_change_pct":
                args.rmse_tolerance,

            "system_a_high_latency_mae_change_pct":
                args.high_latency_tolerance,

            "system_b_high_latency_mae_change_pct":
                args.high_latency_tolerance,
        })

    for metric, tolerance in metric_limits.items():

        value = row[metric]

        if not np.isfinite(value):

            reasons.append(
                f"{metric}_invalid"
            )

        elif value > tolerance:

            reasons.append(
                f"{metric}_above_tolerance"
            )

    return pd.Series({

        "screening_eligible":
            len(reasons) == 0,

        "screening_reasons":
            json.dumps(reasons),
    })

eligibility = results.apply(
    evaluate_eligibility,
    axis=1,
)

results = pd.concat(
    [results, eligibility],
    axis=1,
)

# =====================================================
# 10. RANK ALL CANDIDATES
# =====================================================

results = results.sort_values(
    GROUP_COLUMNS + [
        "mae",
        "rmse",
        "feature_count",
    ]
).reset_index(drop=True)

results["rank_within_group"] = (
    results.groupby(
        GROUP_COLUMNS
    ).cumcount() + 1
)

best_by_algorithm = (
    results.sort_values(
        ["mae", "rmse", "feature_count"]
    )
    .groupby(
        [
            "system",
            "method",
            "model_name",
        ],
        sort=False,
    )
    .head(1)
    .copy()
)

best_by_configuration = (
    results.sort_values(
        ["mae", "rmse", "feature_count"]
    )
    .groupby(
        ["system", "method"],
        sort=False,
    )
    .head(1)
    .copy()
)

# =====================================================
# 11. SELECT 400K CONFIRMATION CANDIDATES
# =====================================================

selected_records = []

for _, group in results.groupby(
    GROUP_COLUMNS,
    sort=False,
):

    group = group.sort_values(
        [
            "mae",
            "rmse",
            "feature_count",
        ]
    )

    baseline = group.loc[
        group["variant"] == "A00"
    ].iloc[0].to_dict()

    baseline["selection_reason"] = (
        "mandatory_reference"
    )

    selected_records.append(baseline)

    eligible = group.loc[
        (group["variant"] != "A00")
        & group["screening_eligible"]
    ]

    selected_ids = {"A00"}

    # Select the best eligible reduced variants.

    for _, row in eligible.head(
        args.top_k
    ).iterrows():

        record = row.to_dict()

        record["selection_reason"] = (
            "best_screening_eligible_candidate"
        )

        selected_records.append(record)

        selected_ids.add(row["variant"])

    # Preserve a limited exploratory candidate
    # if the best observed reduced variant
    # failed one of the screening thresholds.
    #
    # Protected features must still be present.

    reduced = group.loc[
        group["variant"] != "A00"
    ]

    if not reduced.empty:

        best_reduced = reduced.iloc[0]

        features = set(
            parse_feature_list(
                best_reduced["features"]
            )
        )

        protected_ok = (
            "active_connections" in features
            and bool(
                features.intersection(
                    CPU_FEATURES
                )
            )
        )

        if (
            best_reduced["method"]
            == "unseen_experiments"
            and best_reduced["feature_set"]
            == "F3_v2"
        ):

            protected_ok = (
                protected_ok
                and bool(
                    features.intersection(
                        HISTORICAL_FEATURES
                    )
                )
            )

        if (
            best_reduced["variant"]
            not in selected_ids
            and not bool(
                best_reduced["screening_eligible"]
            )
            and protected_ok
            and best_reduced["mae_change_pct"] <= 0
        ):

            record = best_reduced.to_dict()

            record["selection_reason"] = (
                "exploratory_tradeoff_candidate"
            )

            selected_records.append(record)

shortlist = pd.DataFrame(
    selected_records
)

shortlist = shortlist.sort_values(
    GROUP_COLUMNS + ["variant"]
).reset_index(drop=True)

if shortlist.duplicated(
    GROUP_COLUMNS + ["variant"]
).any():

    raise RuntimeError(
        "Duplicate shortlisted variants."
    )

# =====================================================
# 12. FEATURE COMPARISON TABLES
# =====================================================

feature_impact = results.loc[
    results["variant"] != "A00"
].copy()

comparison_tables = {}

for family in FAMILIES:

    for model in MODELS:

        subset = feature_impact.loc[
            (feature_impact["feature_set"] == family)
            &
            (feature_impact["model_name"] == model)
        ]

        comparison = subset.pivot(
            index="variant",
            columns="configuration",
            values="mae_change_pct",
        )

        comparison = comparison.reindex(
            columns=[
                "AW", "AU",
                "BW", "BU",
                "CW", "CU",
            ]
        )

        comparison_tables[
            f"{family}_{model}"
        ] = comparison

# =====================================================
# 13. PREPARE JOINT REMOVAL PROPOSALS
# =====================================================

joint_records = []

for _, group in results.groupby(
    GROUP_COLUMNS,
    sort=False,
):

    baseline = group.loc[
        group["variant"] == "A00"
    ].iloc[0]

    base_features = parse_feature_list(
        baseline["features"]
    )

    eligible_single_removals = group.loc[
        (group["variant"] != "A00")
        & group["screening_eligible"]
        & (group["features_removed_count"] == 1)
    ].sort_values(
        ["mae", "rmse"]
    )

    # Limit initial joint-removal proposals
    # to the three best individual removals.

    eligible_single_removals = (
        eligible_single_removals.head(3)
    )

    existing_feature_sets = {

        tuple(
            parse_feature_list(value)
        )

        for value in group["features"]
    }

    seen_feature_sets = set()

    for count in [2, 3]:

        for combination in itertools.combinations(
            eligible_single_removals.to_dict(
                orient="records"
            ),
            count,
        ):

            removed = set()

            source_variants = []

            for record in combination:

                removed.update(
                    parse_feature_list(
                        record["removed_features"]
                    )
                )

                source_variants.append(
                    record["variant"]
                )

            remaining = [
                feature
                for feature in base_features
                if feature not in removed
            ]

            remaining_set = set(remaining)

            if "active_connections" not in remaining_set:

                continue

            if not remaining_set.intersection(
                CPU_FEATURES
            ):

                continue

            if (
                baseline["method"]
                == "unseen_experiments"
                and baseline["feature_set"] == "F3_v2"
                and not remaining_set.intersection(
                    HISTORICAL_FEATURES
                )
            ):

                continue

            identity = tuple(remaining)

            if (
                identity in existing_feature_sets
                or identity in seen_feature_sets
            ):

                continue

            seen_feature_sets.add(identity)

            joint_records.append({

                "configuration":
                    baseline["configuration"],

                "system":
                    baseline["system"],

                "method":
                    baseline["method"],

                "feature_set":
                    baseline["feature_set"],

                "model_name":
                    baseline["model_name"],

                "source_variants":
                    json.dumps(source_variants),

                "removed_features":
                    json.dumps(sorted(removed)),

                "features":
                    json.dumps(remaining),

                "feature_count":
                    len(remaining),

                "status":
                    "proposal_not_trained",

            })

joint_columns = [
    "configuration",
    "system",
    "method",
    "feature_set",
    "model_name",
    "source_variants",
    "removed_features",
    "features",
    "feature_count",
    "status",
]

joint_proposals = pd.DataFrame(
    joint_records,
    columns=joint_columns,
)

# =====================================================
# 14. SAVE ALL ANALYSIS REPORTS
# =====================================================

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

pd.DataFrame(
    verification_records
).to_csv(
    OUTPUT_ROOT / "verification_results.csv",
    index=False,
)

results.to_csv(
    OUTPUT_ROOT / "all_ablation_results.csv",
    index=False,
)

feature_impact.to_csv(
    OUTPUT_ROOT / "feature_removal_impact.csv",
    index=False,
)

best_by_algorithm.to_csv(
    OUTPUT_ROOT / "best_by_algorithm.csv",
    index=False,
)

best_by_configuration.to_csv(
    OUTPUT_ROOT / "best_by_configuration.csv",
    index=False,
)

results.loc[
    results["screening_eligible"]
].to_csv(
    OUTPUT_ROOT / "eligible_candidates.csv",
    index=False,
)

shortlist.to_csv(
    OUTPUT_ROOT / "shortlisted_400k_candidates.csv",
    index=False,
)

joint_proposals.to_csv(
    OUTPUT_ROOT / "joint_removal_proposals.csv",
    index=False,
)

for name, comparison in comparison_tables.items():

    comparison.to_csv(
        OUTPUT_ROOT / f"comparison_{name}.csv"
    )

# =====================================================
# 15. GENERATE 400K POWERSHELL EXECUTION SCRIPT
# =====================================================

commands = [

    '$ErrorActionPreference = "Stop"',

    (
        "Set-Location "
        "(Resolve-Path "
        "(Join-Path $PSScriptRoot "
        "'..\\..\\..\\..\\..'))"
    ),

    "",

]

for key, group in shortlist.groupby(
    GROUP_COLUMNS,
    sort=False,
):

    system, method, family, model = key

    variants = sorted(
        group["variant"].unique()
    )

    variant_arguments = " ".join(
        variants
    )

    commands.extend([

        (
            'Write-Host '
            f'"Running {system} / {method} / '
            f'{family} / {model}"'
        ),

        (
            "python -u "
            ".\\src\\37_feature_ablation.py "
            f"--system {system} "
            f"--method {method} "
            f"--family {family} "
            f"--model {model} "
            "--size 400000 "
            f"--variant {variant_arguments}"
        ),

        (
            'if ($LASTEXITCODE -ne 0) '
            '{ throw "400K confirmation failed" }'
        ),

        "",

    ])

commands.append(
    'Write-Host "400K CONFIRMATION COMPLETED"'
)

script_path = (
    OUTPUT_ROOT
    / "run_shortlisted_400k.ps1"
)

script_path.write_text(
    "\n".join(commands),
    encoding="utf-8",
)

# =====================================================
# 16. SAVE RESEARCH DECISION SUMMARY
# =====================================================

decision_summary = {

    "verified_configurations":
        len(verification_records),

    "verified_ablation_results":
        len(results),

    "training_size":
        TRAINING_SIZE,

    "screening_eligible_count":
        int(
            results["screening_eligible"].sum()
        ),

    "shortlisted_400k_models":
        len(shortlist),

    "joint_removal_proposals":
        len(joint_proposals),

    "thresholds": {

        "mae_tolerance_pct":
            args.mae_tolerance,

        "rmse_tolerance_pct":
            args.rmse_tolerance,

        "high_latency_tolerance_pct":
            args.high_latency_tolerance,

        "subgroup_tolerance_pct":
            args.subgroup_tolerance,

        "top_k":
            args.top_k,
    },

    "protected_feature":
        "active_connections",

    "preserve_at_least_one_cpu_feature":
        True,

    "preserve_historical_information_in_unseen_f3":
        True,

    "selection_stage":
        "provisional_feature_screening",

    "test_data_used":
        False,

    "final_features_selected":
        False,

    "hyperparameter_tuning_completed":
        False,

    "deployment_validated":
        False,

}

(
    OUTPUT_ROOT / "feature_selection_summary.json"
).write_text(
    json.dumps(
        decision_summary,
        indent=4,
        allow_nan=False,
    ),
    encoding="utf-8",
)

# =====================================================
# 17. FINAL TERMINAL OUTPUT
# =====================================================

print("\n" + "=" * 75)

print("FEATURE CANDIDATE SELECTION COMPLETED")

print("=" * 75)

print(
    "Verified configurations:",
    len(verification_records),
)

print(
    "Verified ablation results:",
    len(results),
)

print(
    "Screening-eligible results:",
    decision_summary["screening_eligible_count"],
)

print(
    "Shortlisted 400K models:",
    len(shortlist),
)

print(
    "Joint removal proposals:",
    len(joint_proposals),
)

print("\nBest observed model per configuration:")

print(
    best_by_configuration[
        [
            "configuration",
            "feature_set",
            "model_name",
            "variant",
            "feature_count",
            "mae",
            "rmse",
            "mae_change_pct",
        ]
    ].to_string(index=False)
)

print("\nOutput directory:")

print(OUTPUT_ROOT)

print("\nGenerated PowerShell script:")

print(script_path)

print("\nTest data used: False")

print("Final features selected: False")

print("Deployment validated: False")

print("=" * 75)
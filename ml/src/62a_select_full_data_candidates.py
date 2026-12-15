
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ML_ROOT = Path(__file__).resolve().parents[1]

ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_optimization"
)

CONFIRMATION_ROOT = (
    ROOT / "feature_confirmation" / "400000"
)

JOINT_ROOT = (
    ROOT / "joint_feature_ablation" / "400000"
)

OUTPUT_ROOT = (
    ROOT / "full_data_selection"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

COMPARISON_PATH = (
    CONFIRMATION_ROOT
    / "comparison_100k_vs_400k.csv"
)

CONFIRMATION_SUMMARY_PATH = (
    CONFIRMATION_ROOT
    / "confirmation_summary.json"
)

JOINT_PROPOSAL_PATH = (
    CONFIRMATION_ROOT
    / "joint_ablation_candidates.csv"
)

JOINT_RESULTS_PATH = (
    JOINT_ROOT
    / "joint_ablation_results.csv"
)

JOINT_SUMMARY_PATH = (
    JOINT_ROOT
    / "joint_ablation_summary.json"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

GROUP_COLUMNS = [
    "system",
    "method",
    "feature_set",
    "model_name",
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

FAMILIES = [
    "F2_v2",
    "F3_v2",
]

ALGORITHMS = [
    "random_forest",
    "xgboost",
]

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

# Prefer fewer features when MAE is within
# 0.1% of the lowest eligible MAE.
NEAR_TIE_MAE_PCT = 0.1


# ============================================================
# 3. HELPER FUNCTIONS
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


def as_bool(value):

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    text = str(value).strip().lower()

    if text == "true":
        return True

    if text == "false":
        return False

    raise ValueError(
        f"Invalid Boolean value: {value}"
    )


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


def group_key(row):

    return tuple(
        row[column]
        for column in GROUP_COLUMNS
    )


def validate_features(
    features,
    base_features,
    removed_features,
    feature_count,
):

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
        len(features) == int(feature_count),
        "Feature count mismatch",
    )

    require(
        "response_time_ms" not in features,
        "Target leakage detected",
    )

    require(
        "active_connections" in features,
        "Protected feature removed",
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


def write_csv(path, frame):

    temporary = path.with_suffix(".csv.tmp")

    frame.to_csv(
        temporary,
        index=False,
    )

    temporary.replace(path)


# ============================================================
# 4. VERIFY INPUT FILES
# ============================================================

for path in [
    COMPARISON_PATH,
    CONFIRMATION_SUMMARY_PATH,
    JOINT_PROPOSAL_PATH,
    JOINT_RESULTS_PATH,
    JOINT_SUMMARY_PATH,
]:

    if not path.is_file():
        raise FileNotFoundError(path)


confirmation = read_json(
    CONFIRMATION_SUMMARY_PATH
)

joint_summary = read_json(
    JOINT_SUMMARY_PATH
)

require(
    confirmation["exact_shortlist_match"] is True,
    "400K shortlist verification failed",
)

require(
    confirmation["verified_100k_results"] == 412,
    "Incorrect 100K result count",
)

require(
    confirmation["verified_400k_results"] == 70,
    "Incorrect 400K result count",
)

require(
    joint_summary["all_joint_runs_complete"] is True,
    "Joint ablation is incomplete",
)

require(
    joint_summary["completed_models"] == 10,
    "Incorrect joint model count",
)

require(
    joint_summary["eligible_joint_models"] == 9,
    "Unexpected eligible joint count",
)

require(
    confirmation["test_data_used"] is False
    and joint_summary["test_data_used"] is False,
    "Unexpected test data usage",
)


# Verify File 61 used the same File 60 inputs.

expected_signature = {
    "candidate_sha256": sha256_file(
        JOINT_PROPOSAL_PATH
    ),
    "comparison_sha256": sha256_file(
        COMPARISON_PATH
    ),
    "confirmation_sha256": sha256_file(
        CONFIRMATION_SUMMARY_PATH
    ),
}

require(
    joint_summary["input_signature"]
    == expected_signature,
    "File 60 input reports have changed",
)


# ============================================================
# 5. LOAD RESULTS
# ============================================================

individual = pd.read_csv(
    COMPARISON_PATH
)

joint = pd.read_csv(
    JOINT_RESULTS_PATH
)

proposals = pd.read_csv(
    JOINT_PROPOSAL_PATH
)

require(
    len(individual) == 70,
    "Expected 70 individual candidates",
)

require(
    len(joint) == 10,
    "Expected 10 joint candidates",
)

require(
    not individual.duplicated(
        GROUP_COLUMNS + ["variant"]
    ).any(),
    "Duplicate individual candidates",
)

require(
    not joint.duplicated(
        GROUP_COLUMNS + ["joint_variant"]
    ).any(),
    "Duplicate joint candidates",
)

joint_keys = GROUP_COLUMNS + ["joint_variant"]

require(
    set(
        joint[joint_keys].itertuples(
            index=False, name=None
        )
    )
    == set(
        proposals[joint_keys].itertuples(
            index=False, name=None
        )
    ),
    "Joint results do not match proposals",
)


# ============================================================
# 6. BUILD COMMON CANDIDATE FORMAT
# ============================================================

records = []

for row in individual.to_dict("records"):

    variant = row["variant"]

    if (
        variant != "A00"
        and not as_bool(row["stable_eligible"])
    ):
        continue

    features = parse_features(
        row["features_400k"]
    )

    base_features = parse_features(
        row["base_features_400k"]
    )

    removed_features = parse_features(
        row["removed_features_400k"]
    )

    validate_features(
        features,
        base_features,
        removed_features,
        row["feature_count_400k"],
    )

    records.append({
        **{
            column: row[column]
            for column in GROUP_COLUMNS
        },

        "configuration": row["configuration"],

        "variant": variant,

        "candidate_type": (
            "reference"
            if variant == "A00"
            else "individual"
        ),

        "features": json.dumps(features),

        "base_features": json.dumps(
            base_features
        ),

        "removed_features": json.dumps(
            removed_features
        ),

        "feature_count": len(features),

        "training_rows_400k": 400000,

        "evaluation_rows": int(
            row["evaluation_rows_400k"]
        ),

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

        "source_stage": "feature_ablation",
    })


for row in joint.to_dict("records"):

    require(
        as_bool(row["model_load_verified"]),
        "Joint model load verification failed",
    )

    require(
        not as_bool(row["test_data_used"]),
        "Unexpected joint test usage",
    )

    require(
        int(row["training_rows"]) == 400000,
        "Incorrect joint training size",
    )

    require(
        int(row["sampling_seed"]) == 42,
        "Incorrect joint sampling seed",
    )

    if not as_bool(row["joint_eligible"]):
        continue

    features = parse_features(
        row["features"]
    )

    base_features = parse_features(
        row["base_features"]
    )

    removed_features = parse_features(
        row["removed_features"]
    )

    validate_features(
        features,
        base_features,
        removed_features,
        row["feature_count"],
    )

    records.append({
        **{
            column: row[column]
            for column in GROUP_COLUMNS
        },

        "configuration": row["configuration"],

        "variant": row["joint_variant"],

        "candidate_type": "joint",

        "features": json.dumps(features),

        "base_features": json.dumps(
            base_features
        ),

        "removed_features": json.dumps(
            removed_features
        ),

        "feature_count": len(features),

        "training_rows_400k": 400000,

        "evaluation_rows": int(
            row["evaluation_rows"]
        ),

        "mae_400k": float(row["mae"]),

        "rmse_400k": float(row["rmse"]),

        "r2_400k": float(row["r2"]),

        "high_latency_mae_400k": float(
            row["high_latency_mae"]
        ),

        "source_stage": "joint_feature_ablation",
    })


pool = pd.DataFrame(records)

require(
    len(pool) == 66,
    "Expected 66 eligible/reference candidates",
)

require(
    not pool.duplicated(
        GROUP_COLUMNS + ["variant"]
    ).any(),
    "Duplicate candidate identities",
)

metric_columns = [
    "mae_400k",
    "rmse_400k",
    "r2_400k",
    "high_latency_mae_400k",
]

require(
    np.isfinite(
        pool[metric_columns].to_numpy(
            dtype=float
        )
    ).all(),
    "Non-finite candidate metrics",
)

for metric in [
    "mae_400k",
    "rmse_400k",
    "high_latency_mae_400k",
]:

    require(
        pool[metric].ge(0).all(),
        f"Negative error metric: {metric}",
    )


# ============================================================
# 7. VERIFY ALL 24 GROUPS
# ============================================================

expected_groups = {
    (system, method, family, algorithm)

    for system in SYSTEMS
    for method in METHODS
    for family in FAMILIES
    for algorithm in ALGORITHMS
}

actual_groups = set(
    pool[GROUP_COLUMNS].itertuples(
        index=False,
        name=None,
    )
)

require(
    actual_groups == expected_groups,
    "Missing or unexpected model groups",
)

for row in pool.to_dict("records"):

    config = row["configuration"]

    require(
        int(row["evaluation_rows"])
        == EXPECTED_VALIDATION_ROWS[config],
        "Validation count mismatch",
    )

    features = parse_features(
        row["features"]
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


# ============================================================
# 8. SELECT FULL-DATA CANDIDATES
# ============================================================

selected = []

for key, group in pool.groupby(
    GROUP_COLUMNS,
    sort=True,
):

    reference = group.loc[
        group["candidate_type"].eq("reference")
    ]

    require(
        len(reference) == 1,
        f"Invalid reference count: {key}",
    )

    reference = reference.iloc[0].to_dict()

    config = reference["configuration"]

    reference["selection_reason"] = (
        "mandatory_full_data_reference"
    )

    reference["full_training_rows"] = (
        EXPECTED_TRAINING_ROWS[config]
    )

    reference["training_action"] = (
        "verify_and_reuse_progressive_reference"
    )

    selected.append(reference)

    reduced = group.loc[
        group["candidate_type"].ne("reference")
    ].copy()

    if reduced.empty:
        continue

    best_mae = reduced["mae_400k"].min()

    near_tie_limit = best_mae * (
        1 + NEAR_TIE_MAE_PCT / 100
    )

    competitive = reduced.loc[
        reduced["mae_400k"].le(
            near_tie_limit
        )
    ]

    # Among near-tied models prefer fewer features,
    # then lower RMSE and high-latency error.

    winner = competitive.sort_values([
        "feature_count",
        "rmse_400k",
        "high_latency_mae_400k",
        "mae_400k",
        "variant",
    ]).iloc[0].to_dict()

    winner["selection_reason"] = (
        "best_competitive_reduced_candidate"
    )

    winner["full_training_rows"] = (
        EXPECTED_TRAINING_ROWS[config]
    )

    winner["training_action"] = (
        "train_on_full_dataset"
    )

    selected.append(winner)


selected = pd.DataFrame(selected)

references = selected.loc[
    selected["candidate_type"].eq("reference")
]

new_training = selected.loc[
    selected["candidate_type"].ne("reference")
]

require(
    len(references) == 24,
    "Expected 24 mandatory references",
)

require(
    len(new_training) <= 24,
    "Reduced candidate budget exceeded",
)

require(
    not new_training.duplicated(
        GROUP_COLUMNS
    ).any(),
    "Multiple reduced candidates in one group",
)


# ============================================================
# 9. SAVE OUTPUT REPORTS
# ============================================================

write_csv(
    OUTPUT_ROOT / "full_data_candidate_pool.csv",
    pool,
)

write_csv(
    OUTPUT_ROOT / "selected_full_data_candidates.csv",
    selected,
)

write_csv(
    OUTPUT_ROOT / "new_full_data_training_candidates.csv",
    new_training,
)

write_csv(
    OUTPUT_ROOT / "reusable_full_data_references.csv",
    references,
)

summary = {
    "candidate_pool_count": len(pool),

    "reference_pool_count": int(
        pool["candidate_type"]
        .eq("reference").sum()
    ),

    "individual_reduced_pool_count": int(
        pool["candidate_type"]
        .eq("individual").sum()
    ),

    "joint_reduced_pool_count": int(
        pool["candidate_type"]
        .eq("joint").sum()
    ),

    "selected_total_count": len(selected),

    "selected_reference_count": len(references),

    "new_training_count": len(new_training),

    "selected_individual_count": int(
        new_training["candidate_type"]
        .eq("individual").sum()
    ),

    "selected_joint_count": int(
        new_training["candidate_type"]
        .eq("joint").sum()
    ),

    "maximum_reduced_candidates_per_group": 1,

    "near_tie_mae_pct": NEAR_TIE_MAE_PCT,

    "test_data_used": False,

    "full_data_training_completed": False,

    "final_features_selected": False,

    "deployment_validated": False,

    "input_signature": {
        **expected_signature,

        "joint_results_sha256": sha256_file(
            JOINT_RESULTS_PATH
        ),
    },
}

summary_path = (
    OUTPUT_ROOT / "full_data_selection_summary.json"
)

summary_path.write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8",
)


# ============================================================
# 10. DISPLAY FINAL RESULTS
# ============================================================

print("=" * 75)
print("FULL-DATA CANDIDATE SELECTION COMPLETED")
print("=" * 75)

print(json.dumps(summary, indent=4))

print("\nNEW FULL-DATA TRAINING CANDIDATES\n")

print(
    new_training[[
        "configuration",
        "feature_set",
        "model_name",
        "variant",
        "candidate_type",
        "feature_count",
        "mae_400k",
        "full_training_rows",
    ]].to_string(index=False)
)

print("\nOutput directory:", OUTPUT_ROOT)

print("No new models were trained.")
print("Test dataset was not used.")
print("Final features have not been selected.")

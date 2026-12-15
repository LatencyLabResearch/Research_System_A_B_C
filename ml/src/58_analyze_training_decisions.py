import json
from pathlib import Path

import pandas as pd


ML_ROOT = Path(__file__).resolve().parents[1]

INPUT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_progressive"
    / "progressive_training"
)

OUTPUT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_optimization"
    / "training_decisions"
)

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)


SYSTEMS = [
    "system_a",
    "system_b",
    "combined_ab",
]

METHODS = [
    "within_experiment",
    "unseen_experiments",
]

CONFIGURATIONS = {
    ("system_a", "within_experiment"): "AW",
    ("system_a", "unseen_experiments"): "AU",
    ("system_b", "within_experiment"): "BW",
    ("system_b", "unseen_experiments"): "BU",
    ("combined_ab", "within_experiment"): "CW",
    ("combined_ab", "unseen_experiments"): "CU",
}

EXPECTED_COUNTS = {
    "AW": 80,
    "AU": 96,
    "BW": 80,
    "BU": 96,
    "CW": 96,
    "CU": 96,
}

OPTIMIZATION_ALGORITHMS = [
    "random_forest",
    "xgboost",
]

OPTIMIZATION_FAMILIES = [
    "F2_v2",
    "F3_v2",
]


def load_results():

    frames = []

    for system in SYSTEMS:

        for method in METHODS:

            path = (
                INPUT_ROOT
                / system
                / method
                / "learning_curve_results.csv"
            )

            if not path.exists():
                raise FileNotFoundError(path)
            
            print(
             f"\nLoading: {system} / {method}",flush=True,
            )

            print(f"File: {path}", flush=True)
            

            df = pd.read_csv(path)
            
            print(
             f"Loaded {len(df)} rows",flush=True,
            )


            configuration = CONFIGURATIONS[
                (system, method)
            ]

            df["configuration"] = configuration

            expected = EXPECTED_COUNTS[
                configuration
            ]

            if len(df) != expected:

                raise ValueError(
                    f"{configuration}: "
                    f"Expected {expected} results, "
                    f"found {len(df)}"
                )

            frames.append(df)

    results = pd.concat(
        frames,
        ignore_index=True,
    )

    keys = [
        "configuration",
        "training_rows",
        "feature_set",
        "model_name",
    ]

    if results.duplicated(keys).any():
        raise ValueError(
            "Duplicate training results found"
        )

    required = [
        "mae",
        "rmse",
        "r2",
        "training_seconds",
    ]

    if results[required].isna().any().any():
        raise ValueError(
            "Missing evaluation metrics found"
        )

    return results


def save_csv(df, name):

    path = OUTPUT_ROOT / name

    df.to_csv(
        path,
        index=False,
    )

    print(f"Saved: {path}")

print("Starting training decision analysis...", flush=True)

results = load_results()

print(
    f"Successfully loaded all results: {len(results)}",
    flush=True,
)

full_results = results[
    results["training_mode"]
    .astype(str)
    .str.lower()
    .eq("full")
].copy()


if len(full_results) != 96:

    raise ValueError(
        f"Expected 96 full-data results, "
        f"found {len(full_results)}"
    )


# -------------------------------------------------
# 1. Preserve all training results
# -------------------------------------------------

save_csv(
    results,
    "all_training_results.csv",
)


# -------------------------------------------------
# 2. Rank full-data models
# -------------------------------------------------

full_results = full_results.sort_values(
    [
        "configuration",
        "mae",
        "rmse",
    ]
)

full_results["mae_rank"] = (
    full_results
    .groupby("configuration")["mae"]
    .rank(method="min")
    .astype(int)
)

save_csv(
    full_results,
    "full_data_model_rankings.csv",
)


# -------------------------------------------------
# 3. Best model per configuration
# -------------------------------------------------

best_full = (
    full_results
    .groupby("configuration")
    .head(1)
)

save_csv(
    best_full,
    "best_full_data_models.csv",
)


# -------------------------------------------------
# 4. Best model across all training sizes
# -------------------------------------------------

best_all_sizes = (
    results
    .sort_values(["mae", "rmse"])
    .groupby("configuration")
    .head(1)
)

save_csv(
    best_all_sizes,
    "best_models_all_training_sizes.csv",
)


# -------------------------------------------------
# 5. Compare each algorithm and feature family
# -------------------------------------------------

comparison = full_results.pivot_table(
    index=[
        "configuration",
        "feature_set",
    ],
    columns="model_name",
    values="mae",
)

comparison.reset_index().to_csv(
    OUTPUT_ROOT
    / "algorithm_feature_family_comparison.csv",
    index=False,
)


# -------------------------------------------------
# 6. Measure improvement from additional features
# -------------------------------------------------

improvement_records = []

for configuration in CONFIGURATIONS.values():

    config_df = full_results[
        full_results["configuration"]
        == configuration
    ]

    for model_name in config_df[
        "model_name"
    ].unique():

        model_df = config_df[
            config_df["model_name"]
            == model_name
        ].set_index("feature_set")

        for previous, current in [
            ("F1_v2", "F2_v2"),
            ("F2_v2", "F3_v2"),
            ("F3_v2", "F4_v2"),
        ]:

            previous_mae = float(
                model_df.loc[previous, "mae"]
            )

            current_mae = float(
                model_df.loc[current, "mae"]
            )

            improvement = (
                (previous_mae - current_mae)
                / previous_mae
                * 100
                if previous_mae != 0
                else None
            )

            improvement_records.append({
                "configuration": configuration,
                "model_name": model_name,
                "previous_family": previous,
                "current_family": current,
                "previous_mae": previous_mae,
                "current_mae": current_mae,
                "mae_improvement_pct": improvement,
            })


save_csv(
    pd.DataFrame(improvement_records),
    "feature_family_improvements.csv",
)


# -------------------------------------------------
# 7. Compare sampled and full-data performance
# -------------------------------------------------

size_records = []

group_columns = [
    "configuration",
    "feature_set",
    "model_name",
]

for keys, group in results.groupby(
    group_columns
):

    best = group.sort_values(
        ["mae", "rmse"]
    ).iloc[0]

    full = group[
        group["training_mode"]
        .astype(str)
        .str.lower()
        .eq("full")
    ].iloc[0]

    size_records.append({
        "configuration": keys[0],
        "feature_set": keys[1],
        "model_name": keys[2],
        "best_training_rows": int(
            best["training_rows"]
        ),
        "best_mae": float(best["mae"]),
        "full_training_rows": int(
            full["training_rows"]
        ),
        "full_mae": float(full["mae"]),
        "full_mae_difference": float(
            full["mae"] - best["mae"]
        ),
    })


save_csv(
    pd.DataFrame(size_records),
    "training_size_decisions.csv",
)


# -------------------------------------------------
# 8. Create optimisation candidate shortlist
# -------------------------------------------------

shortlist = results[
    results["model_name"].isin(
        OPTIMIZATION_ALGORITHMS
    )
    &
    results["feature_set"].isin(
        OPTIMIZATION_FAMILIES
    )
].copy()

shortlist = shortlist.sort_values(
    [
        "configuration",
        "feature_set",
        "model_name",
        "mae",
    ]
)

save_csv(
    shortlist,
    "optimization_candidates.csv",
)


# -------------------------------------------------
# 9. Record provisional research decisions
# -------------------------------------------------

decisions = {
    "training_results": len(results),
    "full_data_results": len(full_results),

    "primary_algorithm": "xgboost",

    "alternative_algorithm": "random_forest",

    "baseline_algorithms": [
        "dummy",
        "linear_regression",
    ],

    "optimization_feature_families": [
        "F2_v2",
        "F3_v2",
    ],

    "experimental_feature_families": [
        "F4_v2",
    ],

    "primary_training_system": "combined_ab",

    "primary_generalization_method":
        "unseen_experiments",

    "supporting_method":
        "within_experiment",

    "final_model_selected": False,

    "final_training_size_selected": False,

    "hyperparameter_tuning_completed": False,

    "deployment_validated": False,

    "decision_status": "provisional",

    "next_stage":
        "combined_model_comparison",
}

with open(
    OUTPUT_ROOT / "research_decisions.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        decisions,
        file,
        indent=4,
    )


print("\n" + "=" * 70)

print("TRAINING DECISION ANALYSIS COMPLETED")

print("=" * 70)

print(f"Training results: {len(results)}")

print(f"Full-data results: {len(full_results)}")

print("\nBest full-data candidates:")

print(
    best_full[
        [
            "configuration",
            "feature_set",
            "model_name",
            "mae",
            "rmse",
            "r2",
        ]
    ].to_string(index=False)
)

print("\nOutput directory:")

print(OUTPUT_ROOT)
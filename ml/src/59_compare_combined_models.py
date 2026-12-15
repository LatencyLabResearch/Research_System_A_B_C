import gc
import json
from pathlib import Path

import joblib
import pandas as pd

from request_ml_utils_v2 import (
    evaluate_full_split,
)


ML_ROOT = Path(__file__).resolve().parents[1]

MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level_progressive"
    / "progressive_training"
)

OUTPUT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_optimization"
    / "combined_model_comparison"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

METHODS = [
    "within_experiment",
    "unseen_experiments",
]

FAMILIES = [
    "F2_v2",
    "F3_v2",
    "F4_v2",
]

ALGORITHMS = [
    "random_forest",
    "xgboost",
]

SYSTEMS = [
    "system_a",
    "system_b",
]


def evaluate_candidate(
    training_system,
    evaluation_system,
    method,
    family,
    algorithm,
):

    model_dir = (
        MODEL_ROOT
        / training_system
        / method
        / "full"
        / family
        / algorithm
    )

    metadata_path = (
        model_dir / "metadata.json"
    )

    model_path = (
        model_dir / "model.joblib"
    )

    if not metadata_path.exists():
        raise FileNotFoundError(
            metadata_path
        )

    if not model_path.exists():
        raise FileNotFoundError(
            model_path
        )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    features = metadata["features"]

    pipeline = joblib.load(
        model_path
    )

    try:

        metrics = evaluate_full_split(
            pipeline,
            evaluation_system,
            method,
            "validation",
            features,
        )

        return {
            "training_system":
                training_system,

            "evaluation_system":
                evaluation_system,

            "method": method,

            "feature_set": family,

            "model_name": algorithm,

            "training_rows":
                metadata["training_rows"],

            "feature_count":
                len(features),

            **metrics,
        }

    finally:

        del pipeline

        gc.collect()


records = []

for method in METHODS:

    for family in FAMILIES:

        for algorithm in ALGORITHMS:

            for evaluation_system in SYSTEMS:

                for training_system in [
                    evaluation_system,
                    "combined_ab",
                ]:

                    print("\n" + "=" * 60)

                    print(
                        f"Training system: "
                        f"{training_system}"
                    )

                    print(
                        f"Evaluation system: "
                        f"{evaluation_system}"
                    )

                    print(
                        method,
                        family,
                        algorithm,
                    )

                    result = evaluate_candidate(
                        training_system,
                        evaluation_system,
                        method,
                        family,
                        algorithm,
                    )

                    records.append(result)

                    print(
                        f"MAE: "
                        f"{result['mae']:.4f}"
                    )

                    pd.DataFrame(
                        records
                    ).to_csv(
                        OUTPUT_ROOT
                        / "system_level_results.csv",
                        index=False,
                    )


results = pd.DataFrame(records)

comparisons = []

for keys, group in results.groupby(
    [
        "evaluation_system",
        "method",
        "feature_set",
        "model_name",
    ]
):

    evaluation_system = keys[0]

    separate = group[
        group["training_system"]
        == evaluation_system
    ].iloc[0]

    combined = group[
        group["training_system"]
        == "combined_ab"
    ].iloc[0]

    if (
        separate["evaluation_rows"]
        != combined["evaluation_rows"]
    ):

        raise ValueError(
            "Validation row counts differ"
        )

    separate_mae = float(
        separate["mae"]
    )

    combined_mae = float(
        combined["mae"]
    )

    improvement = (
        (separate_mae - combined_mae)
        / separate_mae
        * 100
        if separate_mae != 0
        else None
    )

    comparisons.append({

        "evaluation_system":
            evaluation_system,

        "method": keys[1],

        "feature_set": keys[2],

        "model_name": keys[3],

        "validation_rows":
            separate["evaluation_rows"],

        "separate_model_mae":
            separate_mae,

        "combined_model_mae":
            combined_mae,

        "mae_difference":
            combined_mae - separate_mae,

        "combined_improvement_pct":
            improvement,

        "separate_model_rmse":
            separate["rmse"],

        "combined_model_rmse":
            combined["rmse"],

        "separate_model_r2":
            separate["r2"],

        "combined_model_r2":
            combined["r2"],

        "separate_high_latency_mae":
            separate["high_latency_mae"],

        "combined_high_latency_mae":
            combined["high_latency_mae"],
    })


comparison_df = pd.DataFrame(
    comparisons
)

comparison_df.to_csv(
    OUTPUT_ROOT
    / "combined_vs_separate_comparison.csv",
    index=False,
)


# Calculate pooled MAE and RMSE for the
# separate-model and combined-model strategies.

pooled_records = []

for keys, group in comparison_df.groupby(
    [
        "method",
        "feature_set",
        "model_name",
    ]
):

    weights = group[
        "validation_rows"
    ]

    total = weights.sum()

    separate_mae = (
        group["separate_model_mae"]
        * weights
    ).sum() / total

    combined_mae = (
        group["combined_model_mae"]
        * weights
    ).sum() / total

    separate_rmse = (
        (
            group["separate_model_rmse"] ** 2
            * weights
        ).sum() / total
    ) ** 0.5

    combined_rmse = (
        (
            group["combined_model_rmse"] ** 2
            * weights
        ).sum() / total
    ) ** 0.5

    pooled_records.append({

        "method": keys[0],

        "feature_set": keys[1],

        "model_name": keys[2],

        "validation_rows": int(total),

        "separate_strategy_mae":
            separate_mae,

        "combined_strategy_mae":
            combined_mae,

        "separate_strategy_rmse":
            separate_rmse,

        "combined_strategy_rmse":
            combined_rmse,

        "combined_improvement_pct": (
            (separate_mae - combined_mae)
            / separate_mae
            * 100
            if separate_mae != 0
            else None
        ),
    })


pd.DataFrame(
    pooled_records
).to_csv(
    OUTPUT_ROOT
    / "pooled_strategy_comparison.csv",
    index=False,
)


print("\n" + "=" * 70)

print("COMBINED MODEL COMPARISON COMPLETED")

print("=" * 70)

print(
    f"Evaluation runs: {len(results)}"
)

print(
    f"System-level comparisons: "
    f"{len(comparison_df)}"
)

print(OUTPUT_ROOT)
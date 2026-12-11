import json

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from request_ml_config import (
    SYSTEMS,
    METHODS,
    MODEL_ROOT,
    REPORT_ROOT,
    TARGET_COLUMN,
    RANDOM_STATE,
)

from request_data_loader import load_sample


OUTPUT_ROOT = (
    REPORT_ROOT.parent
    / "request_level_phase2"
    / "feature_importance"
)

IMPORTANCE_ROWS = 10_000

N_REPEATS = 5


FEATURE_GROUPS = {

    "request_metadata": [
        "endpoint_id",
        "http_method",
        "complexity_score",
        "db_query_count",
        "payload_size_kb",
    ],

    "cpu_information": [
        "cpu_utilization_pct",
        "rolling_avg_cpu_5s",
    ],

    "historical_latency": [
        "rolling_avg_latency_5s",
        "p95_latency_5s",
        "p99_latency_5s",
    ],

    "system_state": [
        "memory_usage_mb",
        "active_connections",
        "event_loop_lag_ms",
        "req_per_sec",
    ],

    "capacity": [
        "instance_count",
    ],

    "workload": [
        "concurrent_users",
        "traffic_pattern",
        "workload_type",
    ],

}


def calculate_mae(pipeline, X, y):

    predictions = np.maximum(

        pipeline.predict(X),

        0,

    )

    return float(
        np.mean(np.abs(y - predictions))
    )


def permutation_test(
    pipeline,
    X,
    y,
    columns,
    baseline_mae,
):

    rng = np.random.default_rng(RANDOM_STATE)

    differences = []

    for _ in range(N_REPEATS):

        shuffled = X.copy()

        order = rng.permutation(len(X))

        shuffled[columns] = (

            X[columns]

            .iloc[order]

            .to_numpy()

        )

        shuffled_mae = calculate_mae(

            pipeline,

            shuffled,

            y,

        )

        differences.append(
            shuffled_mae - baseline_mae
        )

    return {

        "importance_mean": float(
            np.mean(differences)
        ),

        "importance_std": float(
            np.std(differences)
        ),

    }


for system in SYSTEMS:

    for method in METHODS:

        model_dir = MODEL_ROOT / system / method

        metadata = json.loads(

            (
                model_dir / "model_metadata.json"
            ).read_text(encoding="utf-8")

        )

        pipeline = joblib.load(

            model_dir / "best_model.joblib"

        )

        features = metadata["features"]

        validation = load_sample(

            system,

            method,

            "validation",

            features,

            max_rows=IMPORTANCE_ROWS,

        )

        X = validation[features]

        y = validation[TARGET_COLUMN].to_numpy()

        baseline_mae = calculate_mae(

            pipeline,

            X,

            y,

        )

        individual_results = []

        grouped_results = []

        for feature in features:

            result = permutation_test(

                pipeline,

                X,

                y,

                [feature],

                baseline_mae,

            )

            individual_results.append({

                "feature": feature,

                **result,

            })

        for group, columns in FEATURE_GROUPS.items():

            available_columns = [

                column

                for column in columns

                if column in features

            ]

            if not available_columns:

                continue

            result = permutation_test(

                pipeline,

                X,

                y,

                available_columns,

                baseline_mae,

            )

            grouped_results.append({

                "group": group,

                "features": json.dumps(
                    available_columns
                ),

                **result,

            })

        output = OUTPUT_ROOT / system / method

        output.mkdir(
            parents=True,
            exist_ok=True,
        )

        individual = pd.DataFrame(

            individual_results

        ).sort_values(

            "importance_mean",

            ascending=False,

        )

        grouped = pd.DataFrame(

            grouped_results

        ).sort_values(

            "importance_mean",

            ascending=False,

        )

        individual.to_csv(

            output / "individual_importance.csv",

            index=False,

        )

        grouped.to_csv(

            output / "grouped_importance.csv",

            index=False,

        )

        for frame, label, filename in [

            (
                individual,
                "feature",
                "individual_importance.png",
            ),

            (
                grouped,
                "group",
                "grouped_importance.png",
            ),

        ]:

            plot_data = frame.sort_values(
                "importance_mean"
            )

            plt.figure(figsize=(11, 8))

            plt.barh(

                plot_data[label],

                plot_data["importance_mean"],

                xerr=plot_data["importance_std"],

            )

            plt.xlabel(
                "Increase in validation MAE (ms)"
            )

            plt.title(
                f"{system} - {method}"
            )

            plt.tight_layout()

            plt.savefig(

                output / filename,

                dpi=300,

            )

            plt.close()

        summary = {

            "system": system,

            "method": method,

            "model": metadata["model"],

            "feature_set": metadata["feature_set"],

            "validation_rows": len(validation),

            "baseline_mae": baseline_mae,

            "repeats": N_REPEATS,

        }

        (
            output / "importance_summary.json"
        ).write_text(

            json.dumps(summary, indent=2),

            encoding="utf-8",

        )

        print("\n", system, method)

        print(individual.to_string(index=False))

        print(grouped.to_string(index=False))

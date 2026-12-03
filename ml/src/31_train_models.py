
import argparse # accept command-line arguments when running the python script
import gc
import json
import time

import joblib
import pandas as pd
import numpy as np

from request_ml_config import (
    SYSTEMS,
    METHODS,
    FEATURE_SETS,
    ALL_FEATURES,
    TARGET_COLUMN,
    MAX_TRAIN_ROWS,
    MAX_VALIDATION_ROWS,
    MODEL_ROOT,
    REPORT_ROOT,
)

from request_data_loader import load_sample

from request_model_utils import (
    get_models,
    build_pipeline,
    calculate_metrics,
)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--system",
    choices=SYSTEMS,
)

parser.add_argument(
    "--method",
    choices=METHODS,
)

args = parser.parse_args()

systems = (
    [args.system]
    if args.system else SYSTEMS
)

methods = (
    [args.method]
    if args.method else METHODS
)


for system in systems:# process system

    for method in methods:# splitting method

        print("\n" + "=" * 60)
        print(system, method)
        print("=" * 60)

        output_dir = (
            MODEL_ROOT
            / system
            / method
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_dir = (
            REPORT_ROOT
            / "training"
            / system
            / method
        )

        report_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        train = load_sample(
            system,
            method,
            "train",
            ALL_FEATURES,
            MAX_TRAIN_ROWS,
        )

        validation = load_sample(
            system,
            method,
            "validation",
            ALL_FEATURES,
            MAX_VALIDATION_ROWS,
        )

        y_train = train[TARGET_COLUMN]
        y_val = validation[TARGET_COLUMN]

        results = []

        best_mae = float("inf")

        best_metadata = None

        for feature_set, features in (
            FEATURE_SETS.items()
        ):

            X_train = train[features]
            X_val = validation[features]

            for model_name, model in (
                get_models().items()
            ):

                print(
                    f"\nTraining "
                    f"{feature_set}/{model_name}"
                )

                pipeline = build_pipeline(
                    features,
                    model,
                )

                start = time.perf_counter()

                pipeline.fit(
                    X_train,
                    y_train,
                )

                training_seconds = (
                    time.perf_counter() - start
                )

                predictions = np.maximum(
                    pipeline.predict(X_val),
                    0,
                )

                metrics = calculate_metrics(
                    y_val,
                    predictions,
                )

                result = {
                    "system": system,
                    "method": method,
                    "feature_set": feature_set,
                    "model": model_name,
                    "feature_count": len(features),
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    "training_seconds": training_seconds,
                    **metrics,
                }

                results.append(result)

                print(
                    f"MAE: {metrics['mae']:.4f}"
                )

                print(
                    f"RMSE: {metrics['rmse']:.4f}"
                )

                print(
                    f"R2: {metrics['r2']:.4f}"
                )

                # Save each candidate model.

                model_path = (
                    output_dir
                    / f"{feature_set}_{model_name}.joblib"
                )

                joblib.dump(
                    pipeline,
                    model_path,
                )

                # F3 is experimental only.
                # Select a provisional candidate
                # from F1 and F2.

                if (
                    feature_set in {"F1", "F2"}
                    and metrics["mae"] < best_mae
                ):

                    best_mae = metrics["mae"]

                    joblib.dump(
                        pipeline,
                        output_dir
                        / "best_model.joblib",
                    )

                    best_metadata = {
                        **result,
                        "features": features,
                        "target": TARGET_COLUMN,
                        "selection_metric": "mae",
                        "deployment_validated": False,
                    }

                    (
                        output_dir
                        / "model_metadata.json"
                    ).write_text(
                        json.dumps(
                            best_metadata,
                            indent=4,
                        ),
                        encoding="utf-8",
                    )

                del pipeline
                gc.collect()

        comparison = pd.DataFrame(
            results
        ).sort_values("mae")

        comparison.to_csv(
            report_dir
            / "model_comparison.csv",
            index=False,
        )

        print("\nMODEL COMPARISON")

        print(
            comparison[
                [
                    "feature_set",
                    "model",
                    "mae",
                    "rmse",
                    "r2",
                ]
            ].to_string(index=False)
        )

        print(
            "\nSelected candidate:",
            best_metadata,
        )

        del train
        del validation

        gc.collect()

print("\nMODEL TRAINING COMPLETED")

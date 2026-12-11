import json
import time

import joblib
import numpy as np
import pyarrow.dataset as ds

from request_ml_config import (
    SYSTEMS,
    METHODS,
    SPLIT_ROOT,
    MODEL_ROOT,
    REPORT_ROOT,
    TARGET_COLUMN,
)


for system in SYSTEMS:

    for method in METHODS:

        model_dir = (
            MODEL_ROOT / system / method
        )

        metadata = json.loads(
            (
                model_dir / "model_metadata.json"
            ).read_text(encoding="utf-8")
        )

        model = joblib.load(
            model_dir / "best_model.joblib"
        )

        features = metadata["features"]

        test_path = (
            SPLIT_ROOT
            / system
            / method
            / "test"
        )

        dataset = ds.dataset(
            str(test_path),
            format="parquet",
            partitioning="hive"
        )

        n = 0

        absolute_error = 0.0

        squared_error = 0.0

        target_sum = 0.0

        target_squared_sum = 0.0

        underpredictions = 0

        prediction_seconds = 0.0

        for batch in dataset.to_batches(
            columns=features + [TARGET_COLUMN],
            batch_size=10_000
        ):

            pdf = batch.to_pandas()

            actual = pdf[TARGET_COLUMN].to_numpy(
                dtype=np.float64
            )

            start = time.perf_counter()

            predicted = np.maximum(
                model.predict(pdf[features]),
                0
            )

            prediction_seconds += (
                time.perf_counter() - start
            )

            errors = actual - predicted

            n += len(actual)

            absolute_error += np.abs(errors).sum()

            squared_error += np.square(errors).sum()

            target_sum += actual.sum()

            target_squared_sum += (
                np.square(actual).sum()
            )

            underpredictions += int(
                (predicted < actual).sum()
            )

        if n == 0:
            raise ValueError("Test dataset is empty")

        total_variation = (
            target_squared_sum
            - target_sum ** 2 / n
        )

        metrics = {
            "system": system,
            "method": method,
            "model": metadata["model"],
            "feature_set": metadata["feature_set"],
            "test_rows": n,
            "mae": float(absolute_error / n),
            "rmse": float(
                np.sqrt(squared_error / n)
            ),
            "r2": (
                float(
                    1 - squared_error / total_variation
                )
                if total_variation > 0
                else None
            ),
            "underprediction_rate": (
                underpredictions / n
            ),
            "batch_prediction_ms_per_row": (
                prediction_seconds * 1000 / n
            ),
        }

        output = (
            REPORT_ROOT
            / "evaluation"
            / system
            / method
        )

        output.mkdir(
            parents=True,
            exist_ok=True
        )

        (
            output / "test_metrics.json"
        ).write_text(
            json.dumps(metrics, indent=2),
            encoding="utf-8"
        )

        print(json.dumps(metrics, indent=2))
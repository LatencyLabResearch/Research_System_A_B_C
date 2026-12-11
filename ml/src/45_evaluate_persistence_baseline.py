import json

import joblib
import numpy as np
import pandas as pd

from request_ml_config import (
    SYSTEMS,
    METHODS,
    MODEL_ROOT,
    REPORT_ROOT,
    TARGET_COLUMN,
    ALL_FEATURES,
    MAX_VALIDATION_ROWS,
)

from request_data_loader import load_sample

from request_model_utils import calculate_metrics


OUTPUT_ROOT = (
    REPORT_ROOT.parent
    / "request_level_phase2"
    / "persistence_baseline"
)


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

            ALL_FEATURES,

            max_rows=MAX_VALIDATION_ROWS,

        )

        y_true = validation[TARGET_COLUMN]

        baseline_predictions = validation[
            "rolling_avg_latency_5s"
        ].to_numpy()

        model_predictions = np.maximum(

            pipeline.predict(
                validation[features]
            ),

            0,

        )

        baseline_metrics = calculate_metrics(

            y_true,

            baseline_predictions,

        )

        model_metrics = calculate_metrics(

            y_true,

            model_predictions,

        )

        results = pd.DataFrame([

            {
                "model": "persistence_baseline",
                **baseline_metrics,
            },

            {
                "model": metadata["model"],
                "feature_set": metadata["feature_set"],
                **model_metrics,
            },

        ])

        results["validation_rows"] = len(validation)

        output = OUTPUT_ROOT / system / method

        output.mkdir(
            parents=True,
            exist_ok=True,
        )

        results.to_csv(

            output / "baseline_comparison.csv",

            index=False,

        )

        print("\n", system, method)

        print(results.to_string(index=False))

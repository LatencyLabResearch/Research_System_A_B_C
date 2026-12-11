import json

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.inspection import (
    permutation_importance,
)

from request_ml_config import (
    SYSTEMS,
    METHODS,
    MODEL_ROOT,
    REPORT_ROOT,
    TARGET_COLUMN,
    RANDOM_STATE,
)

from request_data_loader import load_sample

for system in SYSTEMS:

    for method in METHODS:

        model_dir = (
            MODEL_ROOT
            / system
            / method
        )

        metadata = json.loads(
            (
                model_dir
                / "model_metadata.json"
            ).read_text(encoding="utf-8")
        )

        features = metadata["features"]

        pipeline = joblib.load(
            model_dir
            / "best_model.joblib"
        )

        validation = load_sample(
            system,
            method,
            "validation",
            features,
            max_rows=10_000,
        )

        X = validation[features]
        y = validation[TARGET_COLUMN]

        result = permutation_importance(
            pipeline,
            X,
            y,
            scoring="neg_mean_absolute_error",
            n_repeats=5,
            random_state=RANDOM_STATE,
            n_jobs=1,
        )

        importance = pd.DataFrame({
            "feature": features,
            "importance_mean":
                result.importances_mean,
            "importance_std":
                result.importances_std,
        }).sort_values(
            "importance_mean",
            ascending=False,
        )

        output_dir = (
            REPORT_ROOT
            / "feature_importance"
            / system
            / method
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        importance.to_csv(
            output_dir
            / "permutation_importance.csv",
            index=False,
        )

        plot_data = importance.sort_values(
            "importance_mean"
        )

        plt.figure(figsize=(10, 7))

        plt.barh(
            plot_data["feature"],
            plot_data["importance_mean"],
        )

        plt.xlabel(
            "Increase in validation MAE (ms)"
        )

        plt.title(
            f"{system} - {method}"
        )

        plt.tight_layout()

        plt.savefig(
            output_dir
            / "feature_importance.png",
            dpi=150,
        )

        plt.close()

        print(importance.to_string(index=False))
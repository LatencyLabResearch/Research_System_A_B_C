import pandas as pd
import matplotlib.pyplot as plt

from request_ml_config import (
    SYSTEMS,
    METHODS,
    REPORT_ROOT,
)


OUTPUT_ROOT = (
    REPORT_ROOT.parent
    / "request_level_phase2"
    / "phase1_comparison"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


all_results = []


for system in SYSTEMS:

    for method in METHODS:

        input_file = (

            REPORT_ROOT
            / "training"
            / system
            / method
            / "model_comparison.csv"

        )

        if not input_file.exists():

            raise FileNotFoundError(input_file)

        frame = pd.read_csv(input_file)

        required = {
            "feature_set",
            "model",
            "mae",
            "rmse",
            "r2",
        }

        if not required.issubset(frame.columns):

            raise ValueError(
                f"Unexpected columns: {input_file}"
            )

        if (
            len(frame) != 12
            or frame.duplicated(
                ["feature_set", "model"]
            ).any()
        ):

            raise ValueError(
                f"Expected 12 unique model results: {input_file}"
            )

        frame["system"] = system

        frame["method"] = method

        all_results.append(frame)

        output = OUTPUT_ROOT / system / method

        output.mkdir(
            parents=True,
            exist_ok=True,
        )

        ranked = frame.sort_values("mae")

        ranked.to_csv(

            output / "ranked_models.csv",

            index=False,

        )

        best_per_set = (

            ranked.groupby(
                "feature_set",
                as_index=False,
            ).head(1)

        )

        best_per_set.to_csv(

            output / "best_model_per_feature_set.csv",

            index=False,

        )

        for metric in ["mae", "rmse", "r2"]:

            pivot = frame.pivot(

                index="feature_set",

                columns="model",

                values=metric,

            )

            ax = pivot.plot(

                kind="bar",

                figsize=(11, 6),

            )

            ax.set_title(
                f"{system} - {method} - {metric.upper()}"
            )

            ax.set_ylabel(metric.upper())

            plt.xticks(rotation=0)

            plt.tight_layout()

            plt.savefig(

                output / f"{metric}_comparison.png",

                dpi=300,

            )

            plt.close()

        print("\n", system, method)

        print(
            ranked[
                ["feature_set", "model", "mae", "rmse", "r2"]
            ].to_string(index=False)
        )


combined = pd.concat(
    all_results,
    ignore_index=True,
)

combined.to_csv(

    OUTPUT_ROOT / "all_phase1_results.csv",

    index=False,

)

print("\nTotal model results:", len(combined))

print("Reports saved to:", OUTPUT_ROOT)

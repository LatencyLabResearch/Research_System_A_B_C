import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from request_ml_config_v2 import (
    SYSTEMS,
    METHODS,
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    REPORT_ROOT,
)

from request_data_loader import (
    iter_batches,
    load_sample,
)


numeric_features = [
    feature
    for feature in ALL_FEATURES
    if feature not in CATEGORICAL_FEATURES
]

columns = (
    numeric_features
    + [TARGET_COLUMN]
)


def calculate_full_correlation(
    system,
    method,
):

    n = 0

    feature_count = len(columns)

    sums = np.zeros(
        feature_count,
        dtype=np.float64,
    )

    cross_products = np.zeros(
        (feature_count, feature_count),
        dtype=np.float64,
    )

    for batch in iter_batches(
        system,
        method,
        "train",
        columns,
    ):

        values = batch[columns].to_numpy(
            dtype=np.float64
        )

        if not np.isfinite(values).all():

            raise ValueError(
                "Missing or non-finite values "
                "found. Investigate data quality "
                "before correlation analysis."
            )

        n += len(values)

        sums += values.sum(axis=0)

        cross_products += (
            values.T @ values
        )

    if n < 2:
        raise ValueError(
            "Insufficient observations"
        )

    centered_products = (
        cross_products
        - np.outer(sums, sums) / n
    )

    variances = np.diag(
        centered_products
    ).copy()

    variances = np.maximum(
        variances,
        0,
    )

    denominator = np.sqrt(
        np.outer(
            variances,
            variances,
        )
    )

    correlation = np.full(
        centered_products.shape,
        np.nan,
    )

    np.divide(
        centered_products,
        denominator,
        out=correlation,
        where=denominator > 0,
    )

    correlation = np.clip(
        correlation,
        -1,
        1,
    )

    return (
        pd.DataFrame(
            correlation,
            index=columns,
            columns=columns,
        ),
        n,
    )


for system in SYSTEMS:

    for method in METHODS:

        print("\n======================")
        print(system, method)
        print("======================")

        output = (
            REPORT_ROOT
            / "correlation_verification"
            / system
            / method
        )

        output.mkdir(
            parents=True,
            exist_ok=True,
        )

        full_corr, total_rows = (
            calculate_full_correlation(
                system,
                method,
            )
        )

        # Generate a new reproducible 25k sample.
        sample = load_sample(
            system,
            method,
            "train",
            numeric_features,
            max_rows=25_000,
        )

        sample_corr = (
            sample[columns]
            .corr(method="pearson")
        )

        full_corr.to_csv(
            output
            / "full_correlation_matrix.csv"
        )

        sample_corr.to_csv(
            output
            / "sample_correlation_matrix.csv"
        )

        difference = (
            full_corr - sample_corr
        ).abs()

        difference.to_csv(
            output
            / "correlation_difference_matrix.csv"
        )

        comparison = pd.DataFrame({
            "feature": numeric_features,

            "full_correlation": [
                full_corr.loc[
                    f,
                    TARGET_COLUMN
                ]
                for f in numeric_features
            ],

            "sample_correlation": [
                sample_corr.loc[
                    f,
                    TARGET_COLUMN
                ]
                for f in numeric_features
            ],
        })

        comparison["absolute_difference"] = (
            comparison["full_correlation"]
            - comparison["sample_correlation"]
        ).abs()

        comparison = comparison.sort_values(
            "absolute_difference",
            ascending=False,
        )

        comparison.to_csv(
            output
            / "sample_vs_full_correlation.csv",
            index=False,
        )

        plt.figure(figsize=(16, 13))

        sns.heatmap(
            full_corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            vmin=-1,
            vmax=1,
            center=0,
        )

        plt.title(
            f"Full-data Pearson Correlation\n"
            f"{system} | {method}"
        )

        plt.tight_layout()

        plt.savefig(
            output
            / "full_correlation_heatmap.png",
            dpi=300,
        )

        plt.close()

        report = {
            "system": system,
            "method": method,
            "full_training_rows": total_rows,
            "sample_rows": len(sample),
            "correlation_method": "pearson",

            "constant_features": [
                f
                for f in numeric_features
                if pd.isna(
                    full_corr.loc[f, f]
                )
            ],

            "mean_absolute_difference": float(
                comparison[
                    "absolute_difference"
                ].mean()
            ),

            "max_absolute_difference": float(
                comparison[
                    "absolute_difference"
                ].max()
            ),
        }

        (
            output
            / "correlation_verification.json"
        ).write_text(
            json.dumps(
                report,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        print(comparison.to_string(index=False))

        print(
            f"Completed: {total_rows:,} rows"
        )
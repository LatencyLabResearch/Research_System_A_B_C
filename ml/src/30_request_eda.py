import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from spark_config import configure_spark_environment

configure_spark_environment()

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from request_ml_config import (
    SPLIT_ROOT,
    REPORT_ROOT,
    SYSTEMS,
    METHODS,
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    RANDOM_STATE,
)


spark = (
    SparkSession.builder
    .appName("Request_Level_EDA")
    .master("local[2]")
    .config("spark.ui.enabled", "false")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


try:

    numeric = [
        column
        for column in ALL_FEATURES
        if column not in CATEGORICAL_FEATURES
    ]

    for system in SYSTEMS:

        for method in METHODS:

            path = (
                SPLIT_ROOT
                / system
                / method
                / "train"
            )

            output = (
                REPORT_ROOT
                / "eda"
                / system
                / method
            )

            output.mkdir(
                parents=True,
                exist_ok=True
            )

            df = spark.read.parquet(str(path))

            total = df.count()

            # Full training-data statistics.
            (
                df.select(
                    *numeric,
                    TARGET_COLUMN
                )
                .summary()
                .toPandas()
                .to_csv(
                    output / "descriptive_statistics.csv",
                    index=False
                )
            )

            (
                df.groupBy("endpoint_id")
                .agg(
                    F.count("*").alias("requests"),
                    F.avg(TARGET_COLUMN)
                    .alias("mean_latency"),
                    F.expr(
                        "percentile_approx("
                        "response_time_ms, 0.95)"
                    ).alias("p95_latency")
                )
                .toPandas()
                .to_csv(
                    output / "latency_by_endpoint.csv",
                    index=False
                )
            )

            # Bounded sample for visualizations.
            fraction = min(
                1.0,
                25_000 / max(total, 1)
            )

            pdf = (
                df.select(
                    *ALL_FEATURES,
                    TARGET_COLUMN
                )
                .sample(
                    False,
                    fraction,
                    RANDOM_STATE
                )
                .limit(30_000)
                .toPandas()
            )

            if pdf.empty:
                raise ValueError("EDA sample is empty")

            correlation = pdf[
                numeric + [TARGET_COLUMN]
            ].corr()

            correlation.to_csv(
                output / "correlation_matrix.csv"
            )

            plt.figure(figsize=(14, 11))

            sns.heatmap(
                correlation,
                annot=True,
                fmt=".2f",
                cmap="coolwarm"
            )

            plt.tight_layout()

            plt.savefig(
                output / "correlation_heatmap.png",
                dpi=150
            )

            plt.close()

            plt.figure(figsize=(10, 6))

            sns.histplot(
                pdf[TARGET_COLUMN],
                bins=80
            )

            plt.xlabel("Response time (ms)")
            plt.tight_layout()

            plt.savefig(
                output / "target_distribution.png",
                dpi=150
            )

            plt.close()

            for feature in numeric:

                plt.figure(figsize=(8, 5))

                sns.scatterplot(
                    data=pdf,
                    x=feature,
                    y=TARGET_COLUMN,
                    alpha=0.2
                )

                plt.tight_layout()

                plt.savefig(
                    output / f"{feature}_vs_target.png",
                    dpi=150
                )

                plt.close()

            print(f"EDA completed: {system}/{method}")

finally:

    spark.stop()
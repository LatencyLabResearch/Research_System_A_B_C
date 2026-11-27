
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from pyspark.sql import SparkSession

from spark_config import configure_spark_environment

from ml_config import (
    ML_ROOT,
    SPLIT_ROOT,
    SYSTEMS,
    METHODS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
)


configure_spark_environment()


spark = (
    SparkSession.builder
    .appName("K6_ML_Exploratory_Data_Analysis")
    .master("local[2]")
    .config("spark.ui.enabled", "false")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


try:

    for system_name, folder_name in SYSTEMS.items():

        for method in METHODS:

            print("\n================================")
            print(system_name, method)
            print("================================")

            train_path = (
                SPLIT_ROOT
                / folder_name
                / method
                / "train"
            )

            if not train_path.exists():
                raise FileNotFoundError(train_path)

            # Use training data for model-development EDA.
            # Do not use test data to guide feature selection.
            df = spark.read.parquet(str(train_path))

            required = FEATURE_COLUMNS + [TARGET_COLUMN]

            missing = set(required) - set(df.columns)

            if missing:
                raise ValueError(
                    f"Missing columns: {missing}"
                )

            pdf = df.select(*required).toPandas()

            output_dir = (
                ML_ROOT
                / "reports"
                / "ml"
                / "eda"
                / system_name
                / method
            )

            output_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            # --------------------------------------------
            # 1. DESCRIPTIVE STATISTICS
            # --------------------------------------------

            description = pdf.describe(
                percentiles=[0.25, 0.50, 0.75]
            ).transpose()

            description.to_csv(
                output_dir / "descriptive_statistics.csv"
            )

            # --------------------------------------------
            # 2. TARGET DISTRIBUTION
            # --------------------------------------------

            plt.figure(figsize=(9, 5))

            sns.histplot(
                pdf[TARGET_COLUMN],
                kde=True
            )

            plt.title(
                f"{system_name} - {method} - Future Latency"
            )

            plt.xlabel("Future average latency (ms)")
            plt.ylabel("Frequency")

            plt.tight_layout()

            plt.savefig(
                output_dir / "target_distribution.png",
                dpi=150
            )

            plt.close()

            # --------------------------------------------
            # 3. FEATURE CORRELATION
            # --------------------------------------------

            correlation = pdf.corr(
                numeric_only=True
            )

            correlation.to_csv(
                output_dir / "correlation_matrix.csv"
            )

            plt.figure(figsize=(12, 9))

            sns.heatmap(
                correlation,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                center=0
            )

            plt.title(
                f"{system_name} - {method} - Correlation"
            )

            plt.tight_layout()

            plt.savefig(
                output_dir / "correlation_heatmap.png",
                dpi=150
            )

            plt.close()

            # --------------------------------------------
            # 4. FEATURE VS TARGET
            # --------------------------------------------

            for feature in FEATURE_COLUMNS:

                plt.figure(figsize=(8, 5))

                sns.scatterplot(
                    data=pdf,
                    x=feature,
                    y=TARGET_COLUMN,
                    alpha=0.5
                )

                plt.title(
                    f"{system_name}: {feature} vs future latency"
                )

                plt.tight_layout()

                plt.savefig(
                    output_dir / f"{feature}_vs_target.png",
                    dpi=120
                )

                plt.close()

            # --------------------------------------------
            # 5. SAVE BASIC DATA QUALITY REPORT
            # --------------------------------------------

            report = {
                "system": system_name,
                "method": method,
                "rows": len(pdf),
                "feature_columns": FEATURE_COLUMNS,
                "target": TARGET_COLUMN,
                "missing_values": (
                    pdf.isnull()
                    .sum()
                    .to_dict()
                ),
            }

            (output_dir / "eda_report.json").write_text(
                json.dumps(report, indent=4),
                encoding="utf-8"
            )

            print(
                f"EDA completed: {output_dir}"
            )

finally:
    spark.stop()

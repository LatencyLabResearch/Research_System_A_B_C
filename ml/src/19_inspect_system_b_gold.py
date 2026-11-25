from pyspark.sql import SparkSession
from pathlib import Path
from pyspark.sql import functions as F
from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()


ML_ROOT = Path(__file__).resolve().parents[1]

GOLD_PATH = ML_ROOT / "data" / "gold" / "latency_prediction"


def main():

    spark = (
        SparkSession.builder
        .appName("Inspect_System_B_Gold")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    try:

        df = spark.read.parquet(str(GOLD_PATH))

        print("\n========== GOLD SCHEMA ==========")
        df.printSchema()

        print("\n========== SOURCE SYSTEM VALUES ==========")

        df.groupBy("source_system").count().show(
            20, truncate=False
        )

        print("\n========== EXPERIMENT VALUES ==========")

        df.select("source_experiment").distinct().orderBy(
            "source_experiment"
        ).show(30, truncate=False)

        print("\n========== SYSTEM B SAMPLE ==========")

        # Do not assume the actual source_system value yet.
        df.filter(
            F.lower(F.trim(F.col("source_system"))).isin(
                "system_b", "systemb", "b"
            )
        ).select(
            "source_system",
            "source_experiment",
            "instance_id",
            "window_start",
            "future_window_start",
            "future_avg_latency_ms",
        ).show(20, truncate=False)

        print("\n========== SYSTEM B EXPERIMENT COUNTS ==========")

        system_b = df.filter(
            F.lower(F.trim(F.col("source_system"))).isin(
                "system_B", "systemb", "b"
            )
        )

        (
            system_b
            .groupBy("source_experiment")
            .agg(
                F.count("*").alias("records"),
                F.countDistinct("window_start").alias(
                    "distinct_windows"
                ),
                F.countDistinct("instance_id").alias(
                    "instances"
                ),
                F.min("window_start").alias("first_window"),
                F.max("window_start").alias("last_window"),
            )
            .orderBy("source_experiment")
            .show(30, truncate=False)
        )

        print("\n========== SYSTEM B TOTAL ==========")
        print(f"System B rows: {system_b.count():,}")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()

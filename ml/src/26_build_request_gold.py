import json

from spark_config import configure_spark_environment

configure_spark_environment()

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from request_ml_config import (
    SILVER_ROOT,
    GOLD_ROOT,
    REPORT_ROOT,
    ALL_FEATURES,
    METADATA_COLUMNS,
    TARGET_COLUMN,
)

spark = (
    SparkSession.builder
    .appName("Request_Level_Gold")
    .master("local[2]")
    .config("spark.ui.enabled", "false")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:

    print("Reading Silver dataset...")

    df = spark.read.parquet(str(SILVER_ROOT))

    df.printSchema()

    required_columns = (
        METADATA_COLUMNS
        + ALL_FEATURES
        + [TARGET_COLUMN]
    )

    missing_columns = (
        set(required_columns) - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    input_rows = df.count()

    print(f"Silver rows: {input_rows:,}")

    gold = df.select(*required_columns)

    # Approximate request completion timestamp.
    gold = gold.withColumn(
        "estimated_completion_time",
        F.expr(
            """
            timestamp_micros(
                unix_micros(event_time)
                + CAST(
                    ceil(response_time_ms * 1000)
                    AS BIGINT
                )
            )
            """
        )
    )

    # Identify successful responses without
    # deleting failed or aborted requests.
    gold = gold.withColumn(
        "is_successful",
        F.col("status_code").between(200, 299)
    )

    print("Writing request-level Gold...")

    (
        gold.write
        .mode("errorifexists")
        .partitionBy(
            "source_system",
            "source_experiment"
        )
        .parquet(str(GOLD_ROOT))
    )

    saved = spark.read.parquet(str(GOLD_ROOT))

    output_rows = saved.count()

    if input_rows != output_rows:
        raise RuntimeError("Row count mismatch")

    system_counts = [
        row.asDict()
        for row in (
            saved.groupBy("source_system")
            .count()
            .collect()
        )
    ]

    report = {
        "silver_rows": input_rows,
        "gold_rows": output_rows,
        "row_count_preserved": (
            input_rows == output_rows
        ),
        "target": TARGET_COLUMN,
        "candidate_features": ALL_FEATURES,
        "system_counts": system_counts,
        "output": str(GOLD_ROOT),
    }

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_ROOT / "gold_build_report.json"
    )

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("SUCCESS")
    print(f"Gold rows: {output_rows:,}")
    print(f"Output: {GOLD_ROOT}")

finally:

    spark.stop()
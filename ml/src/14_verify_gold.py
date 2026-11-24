import json
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()

# Import PySpark only after configuration
from pyspark.sql import SparkSession

BASE = Path(__file__).resolve().parents[1]

WINDOWS = BASE / "data" / "gold" / "window_metrics"
ML = BASE / "data" / "gold" / "latency_prediction"
REPORT = BASE / "reports" / "gold_quality_report.json"

spark = (
    SparkSession.builder
    .appName("VerifyGoldLayer")
    .master("local[2]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

try:
    for path in [WINDOWS, ML, REPORT]:
        if not path.exists():
            raise FileNotFoundError(path)

    report = json.loads(
        REPORT.read_text(encoding="utf-8")
    )

    windows = spark.read.parquet(str(WINDOWS))
    ml = spark.read.parquet(str(ML))

    print("\nSTEP 1: GOLD DATASET COUNTS")

    window_rows = windows.count()
    ml_rows = ml.count()

    print("Window rows:", window_rows)
    print("ML-ready rows:", ml_rows)

    assert window_rows == report["window_count"]
    assert ml_rows == report["ml_ready_rows"]

    print("\nSTEP 2: VERIFY REQUEST CONSERVATION")

    aggregated_requests = windows.agg(
        F.sum("request_count")
    ).first()[0]

    print("Aggregated requests:", aggregated_requests)

    assert (
        aggregated_requests
        == report["silver_input_rows"]
    )

    print("\nSTEP 3: CHECK SYSTEM COVERAGE")

    windows.groupBy("source_system").agg(
        F.count("*").alias("windows"),
        F.sum("request_count").alias("requests"),
        F.countDistinct("source_experiment").alias(
            "experiments"
        )
    ).show()

    print("\nSTEP 4: CHECK ML EXPERIMENT COVERAGE")

    ml.groupBy("source_system").agg(
        F.count("*").alias("training_rows"),
        F.countDistinct("source_experiment").alias(
            "experiments"
        )
    ).show()

    print("\nSTEP 5: CHECK TARGET ALIGNMENT")

    offset = report[
        "target_offset_from_window_start_seconds"
    ]

    invalid_alignment = ml.filter(
        (
            F.col("future_window_start").cast("long")
            - F.col("window_start").cast("long")
        ) != offset
    ).count()

    print("Incorrect future alignments:", invalid_alignment)

    assert invalid_alignment == 0

    print("\nSTEP 6: CHECK MISSING TARGETS")

    missing_targets = ml.filter(
        F.col("future_avg_latency_ms").isNull()
    ).count()

    print("Missing targets:", missing_targets)

    assert missing_targets == 0

    print("\nSTEP 7: CHECK NEGATIVE LATENCIES")

    negative = ml.filter(
        (F.col("avg_latency_ms") < 0)
        | (F.col("future_avg_latency_ms") < 0)
    ).count()

    print("Negative latencies:", negative)

    assert negative == 0

    print("\nSTEP 8: CHECK DUPLICATE WINDOW KEYS")

    keys = [
        "source_system",
        "source_experiment",
        "instance_id",
        "window_start",
    ]

    duplicates = (
        ml.groupBy(*keys)
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    print("Duplicate window keys:", duplicates)

    assert duplicates == 0

    print("\nSTEP 9: DISPLAY GOLD SAMPLE")

    ml.select(
        "source_system",
        "source_experiment",
        "instance_id",
        "window_start",
        "request_count",
        "avg_cpu_pct",
        "avg_latency_ms",
        "latency_lag_1",
        "future_avg_latency_ms"
    ).show(15, truncate=False)

    print("\nSUCCESS: Gold verification passed!")

finally:
    spark.stop()
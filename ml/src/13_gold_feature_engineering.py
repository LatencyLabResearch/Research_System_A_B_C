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

SILVER = BASE / "data" / "silver" / "clean_requests"
GOLD = BASE / "data" / "gold"

WINDOW_OUTPUT = GOLD / "window_metrics"
ML_OUTPUT = GOLD / "latency_prediction"

REPORT = BASE / "reports" / "gold_quality_report.json"

WINDOW_SECONDS = 10
HORIZON_SECONDS = 30

# The target begins 30 seconds after the
# current window has finished.
TARGET_OFFSET = WINDOW_SECONDS + HORIZON_SECONDS

KEYS = [
    "source_system",
    "source_experiment",
    "instance_id",
]

REQUIRED = set(KEYS) | {
    "event_time",
    "response_time_ms",
    "cpu_utilization_pct",
    "memory_usage_mb",
    "active_connections",
    "req_per_sec",
    "status_code",
}

spark = (
    SparkSession.builder
    .appName("K6GoldFeatureEngineering")
    .master("local[2]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.session.timeZone", "UTC")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

try:
    print("STEP 1: Checking input and output paths...",
          flush=True)

    if not SILVER.exists():
        raise FileNotFoundError(
            f"Silver dataset does not exist: {SILVER}"
        )

    if WINDOW_OUTPUT.exists() or ML_OUTPUT.exists():
        raise FileExistsError(
            "Gold output already exists. "
            "Do not overwrite existing validated data."
        )

    print("STEP 2: Reading Silver dataset...", flush=True)

    df = spark.read.parquet(str(SILVER))

    missing = REQUIRED - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing Silver columns: {sorted(missing)}"
        )

    input_rows = df.count()

    print(f"Silver records: {input_rows:,}", flush=True)

    # Critical fields must be present for grouping
    # and future-label construction.
    invalid_key_condition = (
        F.col("event_time").isNull()
        | F.col("response_time_ms").isNull()
        | F.isnan("response_time_ms")
        | (F.col("response_time_ms") < 0)
    )

    for key in KEYS:
        invalid_key_condition = (
            invalid_key_condition
            | F.col(key).isNull()
            | (F.trim(F.col(key)) == "")
        )

    invalid_critical = df.filter(
        invalid_key_condition
    ).count()

    if invalid_critical:
        raise ValueError(
            f"{invalid_critical} rows have missing or "
            "invalid critical fields. Resolve in Silver."
        )

    print("STEP 3: Creating 10-second windows...",
          flush=True)

    # Group each instance independently within
    # its own system and experiment.
    windows = (
        df.groupBy(
            *KEYS,
            F.window(
                F.col("event_time"),
                f"{WINDOW_SECONDS} seconds"
            ).alias("time_window")
        )
        .agg(
            F.count("*").alias("request_count"),

            F.avg("response_time_ms").alias(
                "avg_latency_ms"
            ),

            F.max("response_time_ms").alias(
                "max_latency_ms"
            ),

            F.percentile_approx(
                "response_time_ms", 0.95, 10000
            ).alias("p95_latency_ms"),

            F.avg("cpu_utilization_pct").alias(
                "avg_cpu_pct"
            ),

            F.avg("memory_usage_mb").alias(
                "avg_memory_mb"
            ),

            F.avg("active_connections").alias(
                "avg_connections"
            ),

            F.avg("req_per_sec").alias(
                "avg_req_per_sec"
            ),

            F.sum(
                F.when(
                    F.col("status_code") >= 400, 1
                ).otherwise(0)
            ).alias("error_count"),

            F.count("cpu_utilization_pct").alias(
                "cpu_observation_count"
            ),

            F.count("memory_usage_mb").alias(
                "memory_observation_count"
            )
        )
        .withColumn(
            "window_start",
            F.col("time_window.start")
        )
        .withColumn(
            "window_end",
            F.col("time_window.end")
        )
        .withColumn(
            "error_rate",
            F.col("error_count")
            / F.col("request_count")
        )
        .drop("time_window")
    )

    # A useful invariant: no requests are dropped
    # during the window aggregation.
    total_aggregated_requests = windows.agg(
        F.sum("request_count").alias("total")
    ).first()["total"]

    if total_aggregated_requests != input_rows:
        raise RuntimeError(
            "Aggregated request counts do not match "
            "the Silver input row count."
        )

    print("STEP 4: Saving window metrics...", flush=True)

    (
        windows.write
        .mode("errorifexists")
        .partitionBy(
            "source_system",
            "source_experiment"
        )
        .parquet(str(WINDOW_OUTPUT))
    )

    saved_windows = spark.read.parquet(
        str(WINDOW_OUTPUT)
    )

    window_count = saved_windows.count()

    print(
        f"Window metrics saved: {window_count:,}",
        flush=True
    )

    print("STEP 5: Creating historical features...",
          flush=True)

    # Exact-time self-joins avoid treating a window
    # 30 seconds ago as the previous 10-second window
    # when intermediate windows are missing.
    current = saved_windows.alias("current")

    previous_1 = saved_windows.select(
        *KEYS,
        F.col("window_start").alias("previous_time_1"),
        F.col("avg_latency_ms").alias("latency_lag_1"),
        F.col("avg_cpu_pct").alias("cpu_lag_1")
    ).alias("previous_1")

    previous_2 = saved_windows.select(
        *KEYS,
        F.col("window_start").alias("previous_time_2"),
        F.col("avg_latency_ms").alias("latency_lag_2")
    ).alias("previous_2")

    def join_condition(left, right, time_column, offset):
        condition = (
            F.col(f"{left}.window_start").cast("long")
            == F.col(f"{right}.{time_column}").cast("long")
            + offset
        )

        for key in KEYS:
            condition = condition & (
                F.col(f"{left}.{key}")
                == F.col(f"{right}.{key}")
            )

        return condition

    features = (
        current
        .join(
            previous_1,
            join_condition(
                "current",
                "previous_1",
                "previous_time_1",
                WINDOW_SECONDS
            ),
            "left"
        )
        .join(
            previous_2,
            join_condition(
                "current",
                "previous_2",
                "previous_time_2",
                2 * WINDOW_SECONDS
            ),
            "left"
        )
        .select(
            "current.*",
            "previous_1.latency_lag_1",
            "previous_1.cpu_lag_1",
            "previous_2.latency_lag_2"
        )
    )

    print("STEP 6: Creating future prediction target...",
          flush=True)

    future = saved_windows.select(
        *KEYS,
        F.col("window_start").alias("future_window_start"),
        F.col("avg_latency_ms").alias(
            "future_avg_latency_ms"
        )
    ).alias("future")

    current_features = features.alias("features")

    condition = (
        F.col("future.future_window_start").cast("long")
        == F.col("features.window_start").cast("long")
        + TARGET_OFFSET
    )

    for key in KEYS:
        condition = condition & (
            F.col(f"features.{key}")
            == F.col(f"future.{key}")
        )

    labeled = (
        current_features
        .join(future, condition, "left")
        .select(
            "features.*",
            "future.future_window_start",
            "future.future_avg_latency_ms"
        )
    )

    # Keep complete, consistently spaced historical
    # windows and a real observed future target.
    # Do not invent labels for inactive instances.
    ml_ready = labeled.filter(
        F.col("latency_lag_1").isNotNull()
        & F.col("latency_lag_2").isNotNull()
        & F.col("cpu_lag_1").isNotNull()
        & F.col("avg_cpu_pct").isNotNull()
        & F.col("avg_memory_mb").isNotNull()
        & F.col("avg_connections").isNotNull()
        & F.col("avg_req_per_sec").isNotNull()
        & F.col("future_avg_latency_ms").isNotNull()
    )

    labeled_count = ml_ready.count()

    print(
        f"ML-ready labeled windows: {labeled_count:,}",
        flush=True
    )

    if labeled_count == 0:
        raise ValueError(
            "No valid ML rows. Check window duration, "
            "timestamp coverage and prediction horizon."
        )

    print("STEP 7: Saving ML-ready Gold dataset...",
          flush=True)

    (
        ml_ready.write
        .mode("errorifexists")
        .partitionBy(
            "source_system",
            "source_experiment"
        )
        .parquet(str(ML_OUTPUT))
    )

    print("STEP 8: Verifying saved Gold output...",
          flush=True)

    verified = spark.read.parquet(str(ML_OUTPUT))

    saved_count = verified.count()

    if saved_count != labeled_count:
        raise RuntimeError(
            f"Gold row mismatch: "
            f"{labeled_count} != {saved_count}"
        )

    report = {
        "silver_input_rows": input_rows,
        "window_duration_seconds": WINDOW_SECONDS,
        "prediction_horizon_seconds": HORIZON_SECONDS,
        "target_offset_from_window_start_seconds": TARGET_OFFSET,
        "window_count": window_count,
        "aggregated_request_count": total_aggregated_requests,
        "ml_ready_rows": saved_count,
        "window_metrics_output": str(WINDOW_OUTPUT),
        "ml_output": str(ML_OUTPUT),
        "target": "future_avg_latency_ms",
        "prediction_unit": "system_experiment_instance_window",
        "note": (
            "ML rows require historical windows, "
            "non-null selected features, and an "
            "observed future window."
        )
    }

    REPORT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\nSUCCESS: Gold Layer created!")
    print(f"Silver input rows: {input_rows:,}")
    print(f"Gold windows: {window_count:,}")
    print(f"ML-ready rows: {saved_count:,}")
    print(f"Quality report: {REPORT}")

finally:
    spark.stop()

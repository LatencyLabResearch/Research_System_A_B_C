
import json
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from spark_config import configure_spark_environment


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

configure_spark_environment()

ML_ROOT = Path(__file__).resolve().parents[1]

SILVER_PATH = (
    ML_ROOT / "data" / "silver" / "clean_requests"
)

GOLD_PATH = (
    ML_ROOT / "data" / "gold" / "latency_prediction"
)

REPORT_PATH = (
    ML_ROOT / "reports" / "ml"
    / "feature_availability_report.json"
)

TARGET = "future_avg_latency_ms"

GROUP_KEYS = [
    "source_system",
    "source_experiment",
    "instance_id",
]

# Existing Gold features.
GOLD_CANDIDATES = [
    "request_count",
    "avg_latency_ms",
    "max_latency_ms",
    "p95_latency_ms",
    "avg_cpu_pct",
    "avg_memory_mb",
    "avg_connections",
    "avg_req_per_sec",
    "error_rate",
    "latency_lag_1",
    "latency_lag_2",
    "cpu_lag_1",
]

# Potential additional Silver features.
SILVER_CANDIDATES = [
    "concurrent_users",
    "endpoint_complexity",
    "complexity_score",
    "db_query_count",
    "payload_size_kb",
    "event_loop_lag_ms",
    "rolling_avg_cpu_5s",
    "rolling_avg_latency_5s",
    "p95_latency_5s",
    "p99_latency_5s",
    "short_term_error_rate",
]


# ============================================================
# 2. CREATE SPARK
# ============================================================

spark = (
    SparkSession.builder
    .appName("K6_Feature_Availability_Audit")
    .master("local[2]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


try:

    # ========================================================
    # 3. CHECK INPUT PATHS
    # ========================================================

    if not SILVER_PATH.exists():
        raise FileNotFoundError(SILVER_PATH)

    if not GOLD_PATH.exists():
        raise FileNotFoundError(GOLD_PATH)

    print("Reading Silver dataset...")
    silver = spark.read.parquet(str(SILVER_PATH))

    print("Reading Gold dataset...")
    gold = spark.read.parquet(str(GOLD_PATH))

    silver_count = silver.count()
    gold_count = gold.count()

    print(f"Silver rows: {silver_count:,}")
    print(f"Gold rows: {gold_count:,}")

    # ========================================================
    # 4. CHECK COLUMN AVAILABILITY
    # ========================================================

    silver_columns = set(silver.columns)
    gold_columns = set(gold.columns)

    feature_report = {}

    for feature in GOLD_CANDIDATES:

        feature_report[feature] = {
            "silver_available": feature in silver_columns,
            "gold_available": feature in gold_columns,
            "category": "existing_gold_feature",
        }

    for feature in SILVER_CANDIDATES:

        feature_report[feature] = {
            "silver_available": feature in silver_columns,
            "gold_available": feature in gold_columns,
            "category": "additional_candidate",
        }

    # ========================================================
    # 5. CHECK GOLD TARGET
    # ========================================================

    required_gold = (
        set(GROUP_KEYS)
        | {
            "window_start",
            "window_end",
            "future_window_start",
            TARGET,
        }
    )

    missing_gold = required_gold - gold_columns

    if missing_gold:
        raise ValueError(
            f"Missing required Gold columns: {missing_gold}"
        )

    # ========================================================
    # 6. CHECK NULL VALUES
    # ========================================================

    print("Checking Gold null values...")

    null_report = {}

    for column in GOLD_CANDIDATES + [TARGET]:

        if column not in gold_columns:
            continue

        null_count = gold.filter(
            F.col(column).isNull()
        ).count()

        null_report[column] = {
            "null_count": null_count,
            "null_percentage": (
                null_count / gold_count * 100
                if gold_count else 0
            ),
        }

    # ========================================================
    # 7. CHECK NUMERIC FEATURE VARIATION
    # ========================================================

    print("Checking feature variation...")

    variation_report = {}

    for column in GOLD_CANDIDATES:

        if column not in gold_columns:
            continue

        result = gold.agg(
            F.countDistinct(column).alias("distinct_count"),
            F.min(column).alias("minimum"),
            F.max(column).alias("maximum"),
            F.avg(column).alias("average"),
        ).first()

        variation_report[column] = {
            "distinct_count": result["distinct_count"],
            "minimum": (
                float(result["minimum"])
                if result["minimum"] is not None else None
            ),
            "maximum": (
                float(result["maximum"])
                if result["maximum"] is not None else None
            ),
            "average": (
                float(result["average"])
                if result["average"] is not None else None
            ),
        }

    # ========================================================
    # 8. CHECK FUTURE TARGET TIMING
    # ========================================================

    print("Checking target timing...")

    timing = gold.withColumn(
        "target_offset_seconds",
        F.col("future_window_start").cast("long")
        - F.col("window_start").cast("long")
    )

    timing_stats = timing.agg(
        F.min("target_offset_seconds").alias("minimum"),
        F.max("target_offset_seconds").alias("maximum"),
        F.countDistinct(
            "target_offset_seconds"
        ).alias("distinct_offsets"),
    ).first()

    timing_report = {
        "minimum_offset_seconds": timing_stats["minimum"],
        "maximum_offset_seconds": timing_stats["maximum"],
        "distinct_offsets": timing_stats["distinct_offsets"],
        "expected_offset_seconds": 40,
        "passed": (
            timing_stats["minimum"] == 40
            and timing_stats["maximum"] == 40
            and timing_stats["distinct_offsets"] == 1
        ),
    }

    # ========================================================
    # 9. CHECK TARGET END
    # ========================================================

    timing = timing.withColumn(
        "target_end",
        F.expr(
            "future_window_start + INTERVAL 10 SECONDS"
        )
    )

    invalid_target_windows = timing.filter(
        F.col("target_end") <= F.col("window_end")
    ).count()

    # ========================================================
    # 10. CHECK DUPLICATE GOLD KEYS
    # ========================================================

    duplicate_count = (
        gold.groupBy(
            *GROUP_KEYS,
            "window_start"
        )
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    # ========================================================
    # 11. GENERATE REPORT
    # ========================================================

    report = {
        "silver_rows": silver_count,
        "gold_rows": gold_count,
        "target": TARGET,
        "features": feature_report,
        "null_values": null_report,
        "feature_variation": variation_report,
        "target_timing": timing_report,
        "invalid_target_windows": invalid_target_windows,
        "duplicate_instance_windows": duplicate_count,
        "manual_review_required": [
            "Verify that current-window metrics are available "
            "before the future target window begins.",
            "Verify the timestamp and calculation behaviour "
            "of rolling Silver features.",
            "Verify workload and endpoint metadata availability "
            "before making a routing decision.",
            "Verify that no feature uses future observations."
        ],
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nFEATURE AUDIT COMPLETED")
    print(f"Silver rows: {silver_count:,}")
    print(f"Gold rows: {gold_count:,}")
    print(f"Duplicate instance windows: {duplicate_count}")
    print(f"Invalid target windows: {invalid_target_windows}")
    print(f"Target timing passed: {timing_report['passed']}")
    print(f"Report: {REPORT_PATH}")

finally:
    spark.stop()

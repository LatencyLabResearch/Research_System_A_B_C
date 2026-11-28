import json

from spark_config import configure_spark_environment

configure_spark_environment()

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from request_ml_config import (
    GOLD_ROOT,
    REPORT_ROOT,
    ALL_FEATURES,
    TARGET_COLUMN,
)


spark = (
    SparkSession.builder
    .appName("Validate_Request_Gold")
    .master("local[2]")
    .config("spark.ui.enabled", "false")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


try:

    df = spark.read.parquet(str(GOLD_ROOT))

    total_rows = df.count()

    target = F.col(TARGET_COLUMN)

    invalid_target = (
        target.isNull()
        | F.isnan(target)
        | (F.abs(target) == float("inf"))
        | (target < 0)
    )

    invalid_targets = df.filter(
        invalid_target
    ).count()

    duplicate_groups = (
        df.groupBy(
            "source_system",
            "request_id"
        )
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    missing_values = df.agg(
        *[
            F.sum(
                F.when(
                    F.col(column).isNull(), 1
                ).otherwise(0)
            ).alias(column)

            for column in ALL_FEATURES
        ]
    ).first().asDict()

    experiment_counts = [
        row.asDict()
        for row in (
            df.groupBy(
                "source_system",
                "source_experiment"
            )
            .count()
            .orderBy(
                "source_system",
                "source_experiment"
            )
            .collect()
        )
    ]

    status_counts = [
        row.asDict()
        for row in (
            df.groupBy(
                "source_system",
                "status_code"
            )
            .count()
            .collect()
        )
    ]

    invalid_cpu = df.filter(
        ~F.col("cpu_utilization_pct")
        .between(0, 100)
    ).count()

    invalid_connections = df.filter(
        F.col("active_connections") < 1
    ).count()

    missing_timestamps = df.filter(
        F.col("event_time").isNull()
    ).count()

    report = {
        "total_rows": total_rows,
        "invalid_targets": invalid_targets,
        "duplicate_request_groups": duplicate_groups,
        "missing_timestamps": missing_timestamps,
        "invalid_cpu": invalid_cpu,
        "invalid_connections": invalid_connections,
        "missing_values": missing_values,
        "experiment_counts": experiment_counts,
        "status_counts": status_counts,
    }

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    path = REPORT_ROOT / "gol  d_validation_report.json"

    path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=2))

    if (
        invalid_targets
        or duplicate_groups
        or missing_timestamps
    ):
        raise ValueError(
            "Critical validation checks failed"
        )

    print("Core Gold validation passed")

finally:

    spark.stop()
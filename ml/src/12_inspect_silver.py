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

spark = (
    SparkSession.builder
    .appName("InspectSilverForGold")
    .master("local[2]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

try:
    if not SILVER.exists():
        raise FileNotFoundError(
            f"Silver dataset not found: {SILVER}"
        )
        
    df = spark.read.parquet(str(SILVER))

    print("\nSTEP 1: SILVER SCHEMA")
    df.printSchema()
    
    print("\nSTEP 2: TOTAL RECORDS")
    print(f"{df.count():,}")
    
    print("\nSTEP 3: RECORDS BY SYSTEM")
    df.groupBy("source_system").count().show()
    
    print("\nSTEP 4: EXPERIMENT COVERAGE")
    df.groupBy("source_system").agg(
        F.countDistinct("source_experiment").alias(
            "experiments"
        )
    ).show()
    
    print("\nSTEP 5: SAMPLE PERFORMANCE DATA")
    df.select(
        "source_system",
        "source_experiment",
        "instance_id",
        "event_time",
        "response_time_ms",
        "cpu_utilization_pct",
        "memory_usage_mb",
        "req_per_sec",
        "active_connections",
        "status_code",
    ).show(15, truncate=False)
    
    print("\nSTEP 6: TIMESTAMP COVERAGE")
    (
        df.groupBy(
            "source_system",
            "source_experiment"
        )
        .agg(
            F.min("event_time").alias("first_time"),
            F.max("event_time").alias("last_time"),
            F.count("*").alias("records")
        )
        .orderBy(
            "source_system",
            "source_experiment"
        )
        .show(46, truncate=False)
    )

    print("\nSTEP 7: CRITICAL NULL COUNTS")
    columns = [
        "event_time",
        "instance_id",
        "response_time_ms",
        "cpu_utilization_pct",
        "memory_usage_mb",
        "req_per_sec",
    ]
    
    df.select([
        F.sum(
            F.col(c).isNull().cast("long")
        ).alias(c)
        for c in columns
    ]).show(truncate=False)

finally:
    spark.stop()
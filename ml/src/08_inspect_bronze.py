from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()

# Import PySpark only after configuration
from pyspark.sql import SparkSession
BASE = Path(__file__).resolve().parents[1]
BRONZE = BASE / "data" / "bronze_combined"

spark = (
    SparkSession.builder
    .appName("InspectBronzeData")
    .master("local[2]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

try:
    files = [
        str(BRONZE / system / f"exp{i}.parquet")
        for system in ("system_a", "system_b")
        for i in range(1, 24)
    ]

    df = spark.read.parquet(*files)

    print("\nSTEP 1: Schema")
    df.printSchema()

    print("\nSTEP 2: Total records")
    print(df.count())

    print("\nSTEP 3: Sample records")
    df.select(
        "source_system",
        "source_experiment",
        "instance_id",
        "timestamp",
        "response_time_ms",
        "cpu_utilization_pct",
        "status_code",
    ).show(10, truncate=False)

    print("\nSTEP 4: Missing/empty values")
    missing = df.select([
        F.sum(
            F.when(
                F.col(c).isNull() |
                (F.trim(F.col(c).cast("string")) == ""),
                1
            ).otherwise(0)
        ).alias(c)
        for c in df.columns
    ])

    missing.show(truncate=False, vertical=True)

    print("\nSTEP 5: System counts")
    df.groupBy("source_system").count().show()

    print("\nSTEP 6: Response time examples")
    df.select("response_time_ms").show(20)

    print("\nSTEP 7: Duplicate request ID groups")
    duplicate_groups = (
        df.groupBy(
            "source_system",
            "source_experiment",
            "request_id"
        )
        .count()
        .filter(
            F.col("request_id").isNotNull() &
            (F.col("count") > 1)
        )
    )

    duplicate_groups.show(20, truncate=False)
    print("Duplicate ID groups:", duplicate_groups.count())

finally:
    spark.stop()

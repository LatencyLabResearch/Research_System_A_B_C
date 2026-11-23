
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
    .appName("VerifySilverLayer")
    .master("local[2]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

try:
    df = spark.read.parquet(str(SILVER))

    print("\nSILVER SCHEMA")
    df.printSchema()

    print("\nTOTAL RECORDS")
    total = df.count()
    print(f"{total:,}")

    assert total == 2_679_156

    print("\nRECORDS BY SYSTEM")
    df.groupBy("source_system").count().show()

    print("\nEXPERIMENT COVERAGE")
    df.groupBy("source_system").agg(
        F.countDistinct("source_experiment").alias(
            "experiments"
        )
    ).show()

    print("\nMISSING TIMESTAMPS")
    missing = df.filter(
        F.col("event_time").isNull()
    ).count()

    print(missing)
    assert missing == 0

    print("\nDATA TYPES")
    for name, dtype in df.dtypes:
        print(f"{name}: {dtype}")

    print("\nSUCCESS: Silver verification passed!")

finally:
    spark.stop()
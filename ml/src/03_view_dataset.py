from pathlib import Path
from pyspark.sql import SparkSession, functions as F

from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()

# Import PySpark only after configuration
from pyspark.sql import SparkSession
ROOT = Path(__file__).resolve().parents[1]
BRONZE = ROOT / "data" / "bronze"

spark = (
    SparkSession.builder
    .appName("ViewCompleteBronzeDataset")
    .master("local[2]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

try:
    print("Reading System A and System B...", flush=True)

    # Read all Parquet files from both systems.
    # The schema is expected to be consistent.
    df = spark.read.option(
        "recursiveFileLookup", "true"
    ).parquet(
        str(BRONZE / "system_a"),
        str(BRONZE / "system_b")
    )

    print("\nDATASET SCHEMA")
    df.printSchema()

    print("\nFIRST 20 RECORDS")
    df.show(20, truncate=False)

    print("\nTOTAL RECORDS")
    total = df.count()
    print(f"Total records: {total:,}")

    print("\nRECORDS BY SYSTEM")
    df.groupBy("source_system").count().show()

    print("\nRECORDS BY SYSTEM AND EXPERIMENT")
    df.groupBy(
        "source_system", "source_experiment"
    ).count().orderBy(
        "source_system", "source_experiment"
    ).show(50, truncate=False)

    print("\nSOURCE FILE COUNT")
    print(
        "Distinct non-empty source files:",
        df.select("source_file").distinct().count()
    )

finally:
    spark.stop()

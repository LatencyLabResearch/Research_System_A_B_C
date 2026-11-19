
from pathlib import Path
from pyspark.sql import SparkSession

print("STEP 0: Starting Spark...",flush=True)

spark = (
    SparkSession.builder
    .appName("ParquetWriteTest")
    .master("local[2]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

print("STEP 0: Spark started successfully!", flush=True)

try:
    print("STEP 1: Creating sample data...", flush=True)

    df = spark.createDataFrame(
        [
            ("exp1", 120),
            ("exp2", 250),
            ("exp3", 480)
        ],
        ["experiment", "response_time_ms"]
    )

    output = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "parquet_test"
    )

    if output.exists():
        raise RuntimeError(
            f"Test output already exists: {output}"
        )

    print("STEP 2: Writing Parquet...", flush=True)

    df.write.mode("errorifexists").parquet(str(output))

    print("STEP 3: Reading Parquet...", flush=True)

    saved = spark.read.parquet(str(output))
    saved.show()

    assert saved.count() == 3

    print("SUCCESS: Parquet writing works!", flush=True)

finally:
    spark.stop()

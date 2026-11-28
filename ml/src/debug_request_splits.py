import traceback

print("[STEP 1] Starting debugging...", flush=True)

from spark_config import configure_spark_environment

configure_spark_environment()

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from request_ml_config import (
    GOLD_ROOT,
    SYSTEMS,
)

spark = None

try:

    print("[STEP 2] Creating Spark session...", flush=True)

    spark = (
        SparkSession.builder
        .appName("Debug_Request_Splits")
        .master("local[1]")
        .config("spark.driver.memory", "1g")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    print("[STEP 3] Spark started successfully", flush=True)

    print(f"Gold path: {GOLD_ROOT}", flush=True)

    print(f"Gold exists: {GOLD_ROOT.exists()}", flush=True)

    print(f"Configured systems: {SYSTEMS}", flush=True)

    print("[STEP 4] Reading Gold dataset...", flush=True)

    df = spark.read.parquet(str(GOLD_ROOT))

    print("[STEP 5] Gold dataset loaded", flush=True)

    df.printSchema()

    print("[STEP 6] Reading sample records...", flush=True)

    df.select(
        "source_system",
        "source_experiment",
        "event_time",
        "response_time_ms",
        "is_successful"
    ).show(5, truncate=False)

    print("[STEP 7] Counting records...", flush=True)

    total = df.count()

    print(f"Total Gold records: {total:,}", flush=True)

    print("[STEP 8] Checking system counts...", flush=True)

    df.groupBy("source_system").count().show()

    print("[STEP 9] Checking successful requests...", flush=True)

    (
        df.filter(F.col("is_successful") == True)
        .groupBy("source_system")
        .count()
        .show()
    )

    print("[SUCCESS] All debugging checks passed", flush=True)

except Exception:

    print("[ERROR] Debugging failed", flush=True)

    traceback.print_exc()

    raise

finally:

    if spark is not None:

        print("Stopping Spark...", flush=True)

        spark.stop()
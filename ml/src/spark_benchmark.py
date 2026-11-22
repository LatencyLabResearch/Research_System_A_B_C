
import time
from pathlib import Path

from pyspark.sql import SparkSession

# Find the project directory
BASE = Path(__file__).resolve().parents[1]

# Bronze dataset location
BRONZE = BASE / "data" / "bronze_combined"

# Start measuring time
start_time = time.perf_counter()

spark = (
    SparkSession.builder
    .appName("SparkBenchmark")
    .master("local[*]")  # Change this for each test
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

try:
    spark.sparkContext.setLogLevel("ERROR")

    print("STEP 1: Preparing Bronze dataset paths...", flush=True)

    files = [
        str(BRONZE / system / f"exp{i}.parquet")
        for system in ("system_a", "system_b")
        for i in range(1, 24)
    ]

    # Check whether all 46 dataset paths exist
    missing = [path for path in files if not Path(path).exists()]

    if missing:
        raise FileNotFoundError(
            f"Missing Bronze datasets: {missing}"
        )

    print("STEP 2: Reading Bronze datasets...", flush=True)

    df = spark.read.parquet(*files)

    print("STEP 3: Counting records...", flush=True)

    total_rows = df.count()

    end_time = time.perf_counter()

    execution_time = end_time - start_time

    print("\n========== BENCHMARK RESULTS ==========")
    print("Spark configuration:", spark.sparkContext.master)
    print("Total records:", total_rows)
    print("Execution time:", round(execution_time, 2), "seconds")
    print("=======================================")

finally:
    spark.stop()

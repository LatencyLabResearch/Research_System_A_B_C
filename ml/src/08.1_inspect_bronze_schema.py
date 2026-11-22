
from pathlib import Path
from pyspark.sql import SparkSession

BASE = Path(__file__).resolve().parents[1]
BRONZE = BASE / "data" / "bronze_combined"

spark = (
    SparkSession.builder
    .appName("BronzeSchemaInspection")
    .master("local[2]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

try:
    print("STEP 1: Reading Bronze datasets...", flush=True)

    files = [
        str(BRONZE / system / f"exp{i}.parquet")
        for system in ("system_a", "system_b")
        for i in range(1, 24)
    ]

    df = spark.read.parquet(*files)

    print("\nSTEP 2: Checking column names and data types",
          flush=True)

    df.printSchema()

    print("\nSTEP 3: Checking column names only",
          flush=True)

    print(df.columns)

    print("\nSTEP 4: Checking detailed schema information",
          flush=True)

    for field in df.schema.fields:
        print(
            f"Column: {field.name:<30} "
            f"Data Type: {field.dataType} "
            f"Nullable: {field.nullable}"
        )

finally:
    spark.stop()

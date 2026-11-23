from pathlib import Path
from pyspark.sql import SparkSession

from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()

# Import PySpark only after configuration
from pyspark.sql import SparkSession
BASE_DIR = Path(__file__).resolve().parents[1]
BRONZE_DIR = BASE_DIR / "data" / "bronze"
OUTPUT_DIR = BASE_DIR / "data" / "bronze_combined"

spark = (
    SparkSession.builder
    .appName("CombineBronzeExperiments")
    .master("local[2]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .getOrCreate()
)

try:
    for system in ["system_a", "system_b"]:
        for exp_num in range(1, 24):
            experiment = f"exp{exp_num}"

            source_dir = BRONZE_DIR / system / experiment
            output_file = OUTPUT_DIR / system / f"{experiment}.parquet"

            print(f"Combining {system}/{experiment}...", flush=True)

            # Read all instance-level Parquet datasets.
            df = (
                spark.read
                .option("recursiveFileLookup", "true")
                .parquet(str(source_dir))
            )

            expected_rows = df.count()

            # Spark writes a directory containing part files.
            # Write to a temporary directory first.
            temp_dir = output_file.parent / f"{experiment}_temp"

            if output_file.exists() or temp_dir.exists():
                raise FileExistsError(
                    f"Output already exists: {output_file} or {temp_dir}"
                )

            temp_dir.parent.mkdir(parents=True, exist_ok=True)

            df.coalesce(1).write.mode("errorifexists").parquet(
                str(temp_dir)
            )

            part_files = list(temp_dir.glob("part-*.parquet"))

            if len(part_files) != 1:
                raise RuntimeError(
                    f"Expected one Parquet part, found {len(part_files)}"
                )

            # Validate the temporary output before moving it.
            saved_rows = spark.read.parquet(str(temp_dir)).count()

            if saved_rows != expected_rows:
                raise RuntimeError(
                    f"Row mismatch: {expected_rows} != {saved_rows}"
                )

            # Move the actual Parquet part to its final filename.
            part_files[0].replace(output_file)

            # Remove Spark metadata and the empty temp directory.
            import shutil
            shutil.rmtree(temp_dir)

            print(
                f"SUCCESS: {system}/{experiment} "
                f"saved {saved_rows} rows",
                flush=True,
            )

    print("All experiments combined successfully!")

finally:
    spark.stop()

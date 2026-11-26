import shutil
from pathlib import Path

from spark_config import configure_spark_environment

# Configure Java and Hadoop before importing PySpark
configure_spark_environment()

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

BASE = Path(__file__).resolve().parents[1]

WINDOW_INPUT = BASE / "data" / "gold" / "window_metrics"
LATENCY_INPUT = BASE / "data" / "gold" / "latency_prediction"

OUTPUT = BASE / "data" / "full_csv" / "gold-excel"

for system in ["system_a", "system_b"]:
    (OUTPUT / system).mkdir(parents=True, exist_ok=True)
    
spark = (
    SparkSession.builder
    .appName("ExportGoldDatasetsToCSV")
    .master("local[2]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)    

def export_to_csv(df, output_folder, filename):
    
    temp_folder = output_folder / f"_temp_{filename}"

    # Remove previous temporary folder
    if temp_folder.exists():
        shutil.rmtree(temp_folder)

    # Write one CSV part file
    df.coalesce(1).write \
        .mode("overwrite") \
        .option("header", "true") \
        .option("encoding", "UTF-8") \
        .csv(str(temp_folder))

    # Locate generated CSV file
    csv_files = list(temp_folder.glob("part-*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV file generated: {filename}"
        )

    # Final CSV path
    final_file = output_folder / filename

    if final_file.exists():
        final_file.unlink()

    # Rename Spark output file
    shutil.move(str(csv_files[0]), str(final_file))

    # Remove temporary folder
    shutil.rmtree(temp_folder)

    print(f"Saved: {final_file}")

try:

    print("\nReading Gold window_metrics...")
    window_df = spark.read.parquet(str(WINDOW_INPUT))

    print("\nReading Gold latency_prediction...")
    latency_df = spark.read.parquet(str(LATENCY_INPUT))

    systems = {
        "A": "system_a",
        "B": "system_b"
    }

    for system_code, folder_name in systems.items():

        print(f"\n{'=' * 45}")
        print(f"Exporting System {system_code}")
        print(f"{'=' * 45}")

        output_folder = OUTPUT / folder_name

        # ------------------------------------------
        # Export window_metrics
        # ------------------------------------------

        system_window_df = window_df.filter(
            F.col("source_system") == system_code
        )

        window_count = system_window_df.count()

        print(f"Window metrics records: {window_count:,}")

        export_to_csv(
            system_window_df,
            output_folder,
            "window_metrics.csv"
        )

        system_latency_df = latency_df.filter(
            F.col("source_system") == system_code
        )

        latency_count = system_latency_df.count()

        print(f"Latency prediction records: {latency_count:,}")

        export_to_csv(
            system_latency_df,
            output_folder,
            "latency_prediction.csv"
        )

    print("\nAll Gold CSV exports completed successfully!")
    
finally:
    spark.stop()





# import shutil
# from pathlib import Path

# from spark_config import configure_spark_environment

# # Configure Java and Hadoop before importing PySpark
# configure_spark_environment()

# from pyspark.sql import SparkSession
# from pyspark.sql import functions as F

# # Project paths
# BASE = Path(__file__).resolve().parents[1]

# INPUT = BASE / "data" / "gold" / "window_metrics"
# OUTPUT = BASE / "data" / "full_csv" / "gold-excel"

# # Create output folders
# for system in ["system_a", "system_b"]:
#     (OUTPUT / system).mkdir(parents=True, exist_ok=True)

# # Create Spark session
# spark = (
#     SparkSession.builder
#     .appName("ExportGoldToCSV")
#     .master("local[2]")
#     .config("spark.driver.host", "127.0.0.1")
#     .config("spark.driver.bindAddress", "127.0.0.1")
#     .config("spark.ui.enabled", "false")
#     .config("spark.sql.shuffle.partitions", "4")
#     .config("spark.sql.session.timeZone", "UTC")
#     .getOrCreate()
# )

# try:
#     print("Reading Gold window_metrics dataset...")

#     df = spark.read.parquet(str(INPUT))

#     # Export separately for System A and System B
#     systems = {
#         "A": "system_a",
#         "B": "system_b"
#     }

#     for system_code, folder_name in systems.items():

#         print(f"\nExporting System {system_code}...")

#         system_df = df.filter(
#             F.col("source_system") == system_code
#         )

#         row_count = system_df.count()

#         print(f"Total records: {row_count:,}")

#         # Select the output folder
#         output_folder = OUTPUT / folder_name

#         # Temporary Spark output directory
#         temp_folder = output_folder / "_temp_export"

#         if temp_folder.exists():
#             shutil.rmtree(temp_folder)

#         # Write one CSV part file
#         system_df.coalesce(1).write \
#             .mode("overwrite") \
#             .option("header", "true") \
#             .option("encoding", "UTF-8") \
#             .csv(str(temp_folder))

#         # Locate the generated CSV file
#         csv_files = list(temp_folder.glob("part-*.csv"))

#         if not csv_files:
#             raise FileNotFoundError(
#                 f"No CSV file generated for System {system_code}"
#             )

#         # Final CSV filename
#         final_file = output_folder / "window_metrics.csv"

#         if final_file.exists():
#             final_file.unlink()

#         # Rename Spark output to a readable filename
#         shutil.move(str(csv_files[0]), str(final_file))

#         # Remove temporary Spark output folder
#         shutil.rmtree(temp_folder)

#         print(f"Saved: {final_file}")

#     print("\nGold CSV export completed successfully!")

# finally:
#     spark.stop()

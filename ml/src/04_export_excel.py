from pathlib import Path
from openpyxl import Workbook
from pyspark.sql import SparkSession

from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()

# Import PySpark only after configuration
from pyspark.sql import SparkSession
ROOT = Path(__file__).resolve().parents[1]
BRONZE = ROOT / "data" / "bronze"
OUTPUT = ROOT / "data" / "excel"

OUTPUT.mkdir(parents=True, exist_ok=True)

spark = (
    SparkSession.builder
    .appName("K6ExcelPreview")
    .master("local[2]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.ui.enabled", "false")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)

try:
    wb = Workbook()
    wb.remove(wb.active)

    for system in ["a", "b"]:
        print(
            f"Reading System {system.upper()}...",
            flush=True
        )

        df = (
            spark.read
            .option("recursiveFileLookup", "true")
            .parquet(str(BRONZE / f"system_{system}"))
        )

        # Only collect 1000 records into Python.
        rows = df.limit(1000).collect()

        ws = wb.create_sheet(f"System_{system.upper()}")
        ws.append(df.columns)

        for row in rows:
            ws.append(list(row))

        print(
            f"Exported {len(rows)} sample rows.",
            flush=True
        )

    output_file = OUTPUT / "K6_Dataset_Preview.xlsx"
    wb.save(output_file)

    print(f"\nSUCCESS: Excel file saved at {output_file}")

finally:
    try:
        spark.stop()
    except Exception:
        pass



# from pathlib import Path
# from openpyxl import Workbook
# from pyspark.sql import SparkSession

# ROOT = Path(__file__).resolve().parents[1]
# BRONZE = ROOT / "data" / "bronze"
# OUTPUT = ROOT / "data" / "excel"

# OUTPUT.mkdir(parents=True, exist_ok=True)

# ROWS_PER_SHEET = 1_000_000

# spark = (
#     SparkSession.builder
#     .appName("ExportBronzeToExcel")
#     .master("local[2]")
#     .config("spark.driver.host", "127.0.0.1")
#     .config("spark.driver.bindAddress", "127.0.0.1")
#     .config("spark.ui.enabled", "false")
#     .getOrCreate()
# )

# try:
#     for system in ["a", "b"]:
#         print(f"\nExporting System {system.upper()}...")

#         df = (
#             spark.read
#             .option("recursiveFileLookup", "true")
#             .parquet(str(BRONZE / f"system_{system}"))
#         )

#         # Stream rows instead of loading all data into RAM.
#         wb = Workbook(write_only=True)
#         headers = df.columns

#         sheet_number = 1
#         rows_in_sheet = 0
#         total_rows = 0

#         ws = wb.create_sheet(f"Part_{sheet_number}")
#         ws.append(headers)

#         for row in df.toLocalIterator():
#             if rows_in_sheet >= ROWS_PER_SHEET:
#                 sheet_number += 1
#                 ws = wb.create_sheet(f"Part_{sheet_number}")
#                 ws.append(headers)
#                 rows_in_sheet = 0

#             ws.append(list(row))
#             rows_in_sheet += 1
#             total_rows += 1

#             if total_rows % 100_000 == 0:
#                 print(
#                     f"Exported {total_rows:,} rows...",
#                     flush=True
#                 )

#         output_file = OUTPUT / f"System_{system.upper()}.xlsx"
#         wb.save(output_file)

#         print(f"Saved: {output_file}")
#         print(f"Total rows: {total_rows:,}")

# finally:
#     spark.stop()

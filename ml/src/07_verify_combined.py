from pathlib import Path
import pyarrow.parquet as pq

from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()

# Import PySpark only after configuration
from pyspark.sql import SparkSession

base = Path("data/bronze_combined")
expected = {
    "system_a": 1284409,
    "system_b": 1394747,
}

grand_total = 0

for system, expected_rows in expected.items():
    total = 0

    for exp_num in range(1, 24):
        path = base / system / f"exp{exp_num}.parquet"

        if not path.is_file():
            raise FileNotFoundError(path)

        rows = pq.ParquetFile(path).metadata.num_rows
        total += rows

        print(f"{system}/exp{exp_num}: {rows:,} rows")

    print(f"{system} total: {total:,}")
    assert total == expected_rows, (
        f"{system}: expected {expected_rows}, got {total}"
    )

    grand_total += total

assert grand_total == 2679156

print(f"\nSUCCESS: {grand_total:,} records validated!")
print("All 46 experiment files are present.")

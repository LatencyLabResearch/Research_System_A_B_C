from pathlib import Path
import csv
import json

from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()

# Import PySpark only after configuration
from pyspark.sql import SparkSession

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BRONZE = ROOT / "data" / "bronze"
OUTPUT = ROOT / "data" / "full_csv"

OUTPUT.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 5000
total_records = 0
summary = []

for system in ["a", "b"]:
    print(f"\nStarting System {system.upper()}...", flush=True)

    system_input = BRONZE / f"system_{system}"
    system_output = OUTPUT / f"system_{system}"
    system_output.mkdir(parents=True, exist_ok=True)

    for exp_num in range(1, 24):
        experiment = f"exp{exp_num}"
        input_dir = system_input / experiment
        output_file = system_output / f"{experiment}.csv"

        parquet_files = sorted(
            input_dir.rglob("*.parquet")
        )

        if not parquet_files:
            raise FileNotFoundError(
                f"No Parquet files found in {input_dir}"
            )

        print(
            f"Exporting System {system.upper()} - {experiment}",
            flush=True
        )

        row_count = 0
        headers = None

        # Create a temporary file first.
        temp_file = output_file.with_suffix(".csv.tmp")

        with open(
            temp_file,
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as csv_file:

            writer = None

            for parquet_path in parquet_files:
                parquet = pq.ParquetFile(parquet_path)

                current_headers = parquet.schema_arrow.names

                if headers is None:
                    headers = current_headers
                    writer = csv.writer(csv_file)
                    writer.writerow(headers)

                elif current_headers != headers:
                    raise ValueError(
                        f"Schema mismatch: {parquet_path}"
                    )

                for batch in parquet.iter_batches(
                    batch_size=BATCH_SIZE
                ):
                    writer.writerows(batch.to_pylist_as_rows()
                        if hasattr(batch, "to_pylist_as_rows")
                        else (
                            list(row.values())
                            for row in batch.to_pylist()
                        )
                    )

                    row_count += batch.num_rows

        # Rename only after the export succeeds.
        temp_file.replace(output_file)

        total_records += row_count

        summary.append({
            "system": system.upper(),
            "experiment": experiment,
            "rows": row_count,
            "file": str(output_file)
        })

        print(
            f"SUCCESS: {row_count:,} rows saved",
            flush=True
        )

report_file = OUTPUT / "export_report.json"

with open(report_file, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\nEXPORT COMPLETED")
print(f"Total records exported: {total_records:,}")

if total_records != 2679156:
    raise ValueError(
        "Exported row count does not match "
        "the validated Bronze dataset!"
    )

print("SUCCESS: All 2,679,156 records exported.")

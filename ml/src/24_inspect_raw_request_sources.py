import json
from pathlib import Path

import pandas as pd

from pyspark.sql import functions as F
from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()



# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ML_ROOT = Path(__file__).resolve().parents[1]

PROJECT_ROOT = ML_ROOT.parent

RAW_ROOT = PROJECT_ROOT / "raw-data" / "logfiles"

OUTPUT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_source_inspection"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# 2. INSPECTION SETTINGS
# --------------------------------------------------

SYSTEM_FOLDERS = {
    "system_a": "a",
    "system_b": "b",
}

SAMPLE_ROWS = 5


TIMESTAMP_KEYWORDS = [
    "timestamp",
    "datetime",
    "date",
    "time",
    "created_at",
    "started_at",
    "completed_at",
    "finished_at",
]

REQUEST_ID_KEYWORDS = [
    "request_id",
    "req_id",
    "trace_id",
    "correlation_id",
]

TARGET_KEYWORDS = [
    "response_time_ms",
    "latency",
    "duration",
]


# --------------------------------------------------
# 3. HELPER FUNCTION
# --------------------------------------------------

def find_matching_columns(columns, keywords):

    matches = []

    for column in columns:

        name = str(column).lower()

        if any(
            keyword in name
            for keyword in keywords
        ):
            matches.append(str(column))

    return matches


def read_sample(path):

    try:

        return pd.read_csv(
            path,
            nrows=SAMPLE_ROWS,
            encoding="utf-8-sig",
            low_memory=False
        )

    except UnicodeDecodeError:

        return pd.read_csv(
            path,
            nrows=SAMPLE_ROWS,
            encoding="latin1",
            low_memory=False
        )


# --------------------------------------------------
# 4. INSPECT ALL CSV FILES
# --------------------------------------------------

inventory = []

sample_records = []

for system_name, folder_name in SYSTEM_FOLDERS.items():

    system_root = RAW_ROOT / folder_name

    if not system_root.exists():

        print(
            f"WARNING: Folder not found: {system_root}"
        )

        continue

    csv_files = sorted(
        system_root.rglob("*.csv")
    )

    print("\n===================================")
    print(system_name)
    print("CSV files:", len(csv_files))
    print("===================================")

    for csv_path in csv_files:

        relative_path = csv_path.relative_to(
            RAW_ROOT
        )

        experiment_name = csv_path.parent.name

        try:

            pdf = read_sample(csv_path)

            columns = list(pdf.columns)

            timestamp_columns = find_matching_columns(
                columns,
                TIMESTAMP_KEYWORDS
            )

            request_id_columns = find_matching_columns(
                columns,
                REQUEST_ID_KEYWORDS
            )

            target_columns = find_matching_columns(
                columns,
                TARGET_KEYWORDS
            )

            sample_rows = pdf.head(
                SAMPLE_ROWS
            ).to_dict(
                orient="records"
            )

            record = {
                "system": system_name,
                "experiment": experiment_name,
                "file_name": csv_path.name,
                "relative_path": str(relative_path),
                "file_size_mb": round(
                    csv_path.stat().st_size / (1024 * 1024),
                    3
                ),
                "columns": columns,
                "timestamp_candidates": timestamp_columns,
                "request_id_candidates": request_id_columns,
                "latency_candidates": target_columns,
                "sample_rows": sample_rows,
            }

            inventory.append({
                "system": system_name,
                "experiment": experiment_name,
                "file_name": csv_path.name,
                "relative_path": str(relative_path),
                "file_size_mb": record["file_size_mb"],
                "column_count": len(columns),
                "columns": " | ".join(
                    map(str, columns)
                ),
                "timestamp_candidates": " | ".join(
                    timestamp_columns
                ),
                "request_id_candidates": " | ".join(
                    request_id_columns
                ),
                "latency_candidates": " | ".join(
                    target_columns
                ),
                "sample_rows_read": len(pdf),
            })

            sample_records.append(record)

            print("\nFile:", relative_path)

            print("Columns:")

            for column in columns:

                print("  -", column)

            print(
                "Timestamp candidates:",
                timestamp_columns
            )

            print(
                "Request ID candidates:",
                request_id_columns
            )

            print(
                "Latency candidates:",
                target_columns
            )

        except Exception as error:

            inventory.append({
                "system": system_name,
                "experiment": experiment_name,
                "file_name": csv_path.name,
                "relative_path": str(relative_path),
                "file_size_mb": round(
                    csv_path.stat().st_size / (1024 * 1024),
                    3
                ),
                "column_count": None,
                "columns": None,
                "timestamp_candidates": None,
                "request_id_candidates": None,
                "latency_candidates": None,
                "sample_rows_read": None,
                "error": str(error),
            })

            print(
                "ERROR:",
                relative_path,
                error
            )


# --------------------------------------------------
# 5. SAVE INVENTORY CSV
# --------------------------------------------------

inventory_df = pd.DataFrame(inventory)

inventory_path = (
    OUTPUT_ROOT
    / "raw_data_source_inventory.csv"
)

inventory_df.to_csv(
    inventory_path,
    index=False
)


# --------------------------------------------------
# 6. SAVE SAMPLE ROWS JSON
# --------------------------------------------------

sample_path = (
    OUTPUT_ROOT
    / "raw_data_sample_rows.json"
)

sample_path.write_text(
    json.dumps(
        sample_records,
        indent=4,
        default=str
    ),
    encoding="utf-8"
)


# --------------------------------------------------
# 7. SAVE SUMMARY
# --------------------------------------------------

summary = {
    "raw_root": str(RAW_ROOT),
    "total_csv_files": len(inventory),
    "system_a_files": sum(
        row["system"] == "system_a"
        for row in inventory
    ),
    "system_b_files": sum(
        row["system"] == "system_b"
        for row in inventory
    ),
    "files_with_errors": sum(
        "error" in row
        for row in inventory
    ),
    "inventory_csv": str(inventory_path),
    "sample_json": str(sample_path),
}

summary_path = OUTPUT_ROOT / "inspection_summary.json"

summary_path.write_text(
    json.dumps(
        summary,
        indent=4
    ),
    encoding="utf-8"
)


# --------------------------------------------------
# 8. FINAL OUTPUT
# --------------------------------------------------

print("\n===================================")
print("RAW DATA INSPECTION COMPLETED")
print("===================================")

print(
    json.dumps(
        summary,
        indent=4
    )
)

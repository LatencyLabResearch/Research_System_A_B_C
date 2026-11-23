from pathlib import Path
import pandas as pd
import json

from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()

# Import PySpark only after configuration
from pyspark.sql import SparkSession

# STEP 1: Identify the main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# STEP 2: Locate System A's original CSV files
INPUT_PATH = (
    PROJECT_ROOT / "raw-data" / "logfiles" / "a"
)

# STEP 3: Set output location
OUTPUT_PATH = PROJECT_ROOT / "ml" / "data"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_PATH / "system_a_combined.csv"
REPORT_FILE = OUTPUT_PATH / "system_a_validation.json"

# STEP 4: Find CSV files in exp1 to exp23
expected_experiments = {
    f"exp{i}" for i in range(1, 24)
}

csv_files = sorted(
    file
    for file in INPUT_PATH.rglob("*")
    if file.is_file()
    and file.suffix.lower() == ".csv"
    and file.parent.name.lower() in expected_experiments
)

print("CSV files found:", len(csv_files))

if not csv_files:
    raise RuntimeError("No CSV files found!")

# STEP 5: Read each CSV file
all_data = []
file_reports = []
errors = []

for file in csv_files:
    try:
        df = pd.read_csv(
            file,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
            on_bad_lines="error"
        )

        # Protect original columns
        if (
            "source_experiment" in df.columns
            or "source_file" in df.columns
        ):
            raise ValueError("Metadata column conflict")

        # Add source information
        df["source_experiment"] = file.parent.name
        df["source_file"] = str(
            file.relative_to(INPUT_PATH)
        )

        all_data.append(df)

        file_reports.append({
            "file": str(file.relative_to(INPUT_PATH)),
            "rows": len(df)
        })

        print(
            f"Loaded: {file.name} "
            f"| Experiment: {file.parent.name} "
            f"| Rows: {len(df)}"
        )

    except Exception as error:
        errors.append({
            "file": str(file),
            "error": str(error)
        })

# STEP 6: Stop if any file failed
if errors:
    print("File errors:", errors)
    raise RuntimeError(
        "Some CSV files could not be processed."
    )

# STEP 7: Combine all data
combined_df = pd.concat(
    all_data,
    ignore_index=True,
    join="outer"
)

# STEP 8: Save the combined CSV
combined_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

# STEP 9: Validate saved dataset
saved_df = pd.read_csv(
    OUTPUT_FILE,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

original_rows = sum(
    item["rows"] for item in file_reports
)

saved_rows = len(saved_df)

source_counts = (
    saved_df["source_file"]
    .value_counts()
    .to_dict()
)

per_file_valid = all(
    source_counts.get(item["file"], 0) == item["rows"]
    for item in file_reports
)

# Verify experiment folders
found_experiments = {
    file.parent.name.lower()
    for file in csv_files
}

missing_experiments = sorted(
    expected_experiments - found_experiments
)

# STEP 10: Generate validation report
report = {
    "csv_files_found": len(csv_files),
    "original_rows": original_rows,
    "saved_rows": saved_rows,
    "per_file_validation": per_file_valid,
    "missing_experiments": missing_experiments,
    "files": file_reports
}

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)

# STEP 11: Display results
print("\n========== VALIDATION ==========")
print("Total CSV files:", len(csv_files))
print("Original rows:", original_rows)
print("Combined rows:", saved_rows)
print("Missing experiments:", missing_experiments)

if original_rows == saved_rows and per_file_valid:
    print("SUCCESS: Row counts match!")
else:
    raise RuntimeError("Row count validation failed!")

if missing_experiments:
    print("WARNING: Some experiment folders have no CSV files.")

print("Combined dataset:", OUTPUT_FILE)
print("Validation report:", REPORT_FILE)

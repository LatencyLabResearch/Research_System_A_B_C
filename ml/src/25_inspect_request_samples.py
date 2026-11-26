from pathlib import Path

import pandas as pd


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_ROOT = PROJECT_ROOT / "raw-data" / "logfiles"

OUTPUT_ROOT = (
    PROJECT_ROOT
    / "ml"
    / "reports"
    / "ml"
    / "request_source_inspection"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# 2. SAMPLE FILES
# --------------------------------------------------

FILES = {
    "system_a": (
        RAW_ROOT
        / "a"
        / "exp1"
        / "request-instance-1.csv"
    ),

    "system_b": (
        RAW_ROOT
        / "b"
        / "exp1"
        / "request-instance-1.csv"
    ),
}


# --------------------------------------------------
# 3. READ COMPLETE ROWS
# --------------------------------------------------

samples = []

for system_name, file_path in FILES.items():

    print("\n================================")
    print(system_name)
    print("================================")

    if not file_path.exists():

        print("File not found:", file_path)
        continue

    df = pd.read_csv(
        file_path,
        nrows=5,
        encoding="utf-8-sig"
    )

    print("\nColumns:")

    print(df.columns.tolist())

    print("\nFirst five complete rows:")

    print(
        df.to_string(index=False)
    )

    samples.append({
        "system": system_name,
        "file": str(file_path),
        "columns": df.columns.tolist(),
        "rows": df.to_dict(orient="records"),
    })


# --------------------------------------------------
# 4. SAVE OUTPUT
# --------------------------------------------------

output_file = (
    OUTPUT_ROOT
    / "request_samples_system_a_system_b.json"
)

import json

output_file.write_text(
    json.dumps(
        samples,
        indent=4,
        default=str
    ),
    encoding="utf-8"
)

print("\n================================")
print("SAMPLE INSPECTION COMPLETED")
print("================================")

print("Saved:", output_file)

from pathlib import Path
from collections import Counter
import csv
import hashlib
import json

from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()

# Import PySpark only after configuration
from pyspark.sql import SparkSession

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "raw-data" / "logfiles"
REPORT_DIR = ROOT / "ml" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED = {f"exp{i}" for i in range(1, 24)}

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def inspect_file(path, system):
    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:
        reader = csv.reader(f, strict=True)
        header = next(reader)

        if not header or len(header) != len(set(header)):
            raise ValueError("Empty or duplicate headers")

        rows = 0
        for row in reader:
            if len(row) != len(header):
                raise ValueError(
                    f"Invalid column count at record {rows + 1}"
                )
            rows += 1

    return {
        "system": system,
        "experiment": path.parent.name,
        "relative_path": str(path.relative_to(RAW_DIR)),
        "size_bytes": path.stat().st_size,
        "row_count": rows,
        "columns": header,
        "sha256": sha256_file(path)
    }

inventory = []
errors = []

for system in ("a", "b"):
    folder = RAW_DIR / system

    if not folder.is_dir():
        errors.append(f"Missing system folder: {folder}")
        continue

    files = sorted(
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() == ".csv"
        and p.parent.name.lower() in EXPECTED
    )

    print(f"\nSystem {system.upper()}: {len(files)} CSV files")

    for file in files:
        try:
            info = inspect_file(file, system)
            inventory.append(info)
            print(
                info["relative_path"],
                "rows =", info["row_count"]
            )
        except Exception as e:
            errors.append(f"{file}: {e}")

    found = {
        item["experiment"].lower()
        for item in inventory
        if item["system"] == system
    }

    missing = sorted(EXPECTED - found)
    print("Missing experiments:", missing)

    if missing:
        errors.append(
            f"System {system}: missing experiments {missing}"
        )

# Check schema consistency within each system
for system in ("a", "b"):
    schemas = {
        tuple(item["columns"])
        for item in inventory
        if item["system"] == system
    }

    print(
        f"System {system.upper()} schema variants:",
        len(schemas)
    )

    if len(schemas) > 1:
        errors.append(
            f"System {system}: inconsistent CSV schemas"
        )

summary = {
    "total_files": len(inventory),
    "total_rows": sum(x["row_count"] for x in inventory),
    "systems": dict(Counter(x["system"] for x in inventory)),
    "files": inventory,
    "errors": errors
}

report_file = REPORT_DIR / "inventory.json"

with report_file.open("w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\nTotal files:", summary["total_files"])
print("Total rows:", summary["total_rows"])
print("Report:", report_file)

if errors:
    raise RuntimeError(
        "Inventory validation failed. Check inventory.json."
    )

print("Inventory completed successfully.")

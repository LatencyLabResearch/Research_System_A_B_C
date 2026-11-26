from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()

# Import PySpark only after configuration
from pyspark.sql import SparkSession

ML_ROOT = Path(__file__).resolve().parents[1]

SPLIT_ROOT = ML_ROOT / "data" / "ml_splits" / "system_b"

EXPECTED_EXPERIMENTS = {
    f"exp{i}" for i in range(1, 24)
}


def create_spark():

    spark = (
        SparkSession.builder
        .appName("Verify_system_b_ML_Splits")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    return spark


def inspect_split(spark, method, split):

    path = SPLIT_ROOT / method / split

    print(f"\n{method} - {split}")
    print(f"Path: {path}")

    df = spark.read.parquet(str(path))

    total = df.count()

    print(f"Total records: {total:,}")

    systems = [
        row["source_system"]
        for row in df.select("source_system").distinct().collect()
    ]

    print(f"Source systems: {systems}")

    if len(systems) != 1:
        raise ValueError(
            f"{method}/{split} does not contain only one system."
        )

    experiment_values = [
        row["source_experiment"]
        for row in (
            df.select("source_experiment")
            .distinct()
            .collect()
        )
    ]

    print(f"Experiment values: {sorted(experiment_values)}")

    if method == "unseen_experiments":

        normalised = {
            "exp" + "".join(
                character for character in str(value)
                if character.isdigit()
            ).lstrip("0")
            for value in experiment_values
        }

        if normalised != EXPECTED_FOR_SPLIT[split]:
            raise ValueError(
                f"Unexpected experiment assignments in "
                f"{method}/{split}: {normalised}"
            )

    return df


EXPECTED_FOR_SPLIT = {
    "train": {
        "exp1", "exp2", "exp4", "exp5",
        "exp7", "exp8", "exp10", "exp11",
        "exp13", "exp14", "exp16", "exp17",
        "exp19", "exp20", "exp21", "exp22",
    },
    "validation": {"exp3", "exp9", "exp15"},
    "test": {"exp6", "exp12", "exp18", "exp23"},
}


def main():

    spark = create_spark()

    try:

        method_a = {}
        method_b = {}

        for split in ["train", "validation", "test"]:

            method_a[split] = inspect_split(
                spark,
                "within_experiment",
                split,
            )

            method_b[split] = inspect_split(
                spark,
                "unseen_experiments",
                split,
            )

        print("\n========== METHOD A CHECKS ==========")

        for split, df in method_a.items():

            print(
                split,
                f"{df.count():,} records"
            )

            if df.filter(
                ~F.lower(F.trim(F.col("source_system")))
                .isin("system_b", "systemb", "b")
            ).limit(1).count() > 0:

                raise ValueError(
                    "System A or unexpected system data found "
                    "in System B split."
                )

            # Every experiment must be represented in each
            # Method A split after temporal purging.
            experiment_count = (
                df.select("source_experiment")
                .distinct()
                .count()
            )

            if experiment_count != 23:
                raise ValueError(
                    f"Method A {split} contains "
                    f"{experiment_count} experiments, not 23."
                )

        print("\n========== METHOD B CHECKS ==========")

        experiment_sets = {}

        for split, df in method_b.items():

            ids = {
                row["source_experiment"]
                for row in (
                    df.select("source_experiment")
                    .distinct()
                    .collect()
                )
            }

            experiment_sets[split] = ids

        if experiment_sets["train"] & experiment_sets["validation"]:
            raise ValueError("Train/validation overlap found.")

        if experiment_sets["train"] & experiment_sets["test"]:
            raise ValueError("Train/test overlap found.")

        if experiment_sets["validation"] & experiment_sets["test"]:
            raise ValueError("Validation/test overlap found.")

        print("\nNo experiment overlap found in Method B.")

        print("\nSYSTEM B SPLIT VERIFICATION PASSED.")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()

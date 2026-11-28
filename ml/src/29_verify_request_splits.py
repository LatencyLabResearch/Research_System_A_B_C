
from itertools import combinations

from spark_config import configure_spark_environment

configure_spark_environment()

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from request_ml_config import (
    SPLIT_ROOT,
    SYSTEMS,
    METHODS,
    TRAIN_EXPERIMENTS,
    VALIDATION_EXPERIMENTS,
    TEST_EXPERIMENTS,
)


# ==================================================
# 1. CREATE SPARK SESSION
# ==================================================

spark = (
    SparkSession.builder
    .appName("Verify_Request_Splits")
    .master("local[2]")
    .config("spark.ui.enabled", "false")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

print("\nSTEP 1: Spark session created successfully", flush=True)


try:

    # ==================================================
    # 2. EXPECTED EXPERIMENT ASSIGNMENTS
    # ==================================================

    expected = {
        "train": TRAIN_EXPERIMENTS,
        "validation": VALIDATION_EXPERIMENTS,
        "test": TEST_EXPERIMENTS,
    }

    print("\nSTEP 2: Expected experiment assignments loaded", flush=True)


    # ==================================================
    # 3. VERIFY SYSTEMS AND METHODS
    # ==================================================

    for system in SYSTEMS:

        for method in METHODS:

            print(
                f"\nVERIFYING: {system} | {method}",
                flush=True
            )

            datasets = {}


            # ==================================================
            # 4. READ TRAIN, VALIDATION AND TEST DATASETS
            # ==================================================

            for split in ("train", "validation", "test"):

                path = (
                    SPLIT_ROOT
                    / system
                    / method
                    / split
                )

                print(
                    f"\nReading: {system} | {method} | {split}",
                    flush=True
                )

                df = spark.read.parquet(str(path))

                datasets[split] = df


                # ==================================================
                # 5. COUNT RECORDS AND FIND EXPERIMENTS
                # ==================================================

                print(
                    "Calculating record counts and experiments...",
                    flush=True
                )

                summary = (
                    df.groupBy("source_experiment")
                    .count()
                    .collect()
                )

                record_count = sum(
                    row["count"] for row in summary
                )

                experiments = {
                    row["source_experiment"]
                    for row in summary
                }

                print(
                    system,
                    method,
                    split,
                    f"Records: {record_count:,}",
                    f"Experiments: {sorted(experiments)}",
                    flush=True
                )


                # ==================================================
                # 6. VERIFY METHOD B EXPERIMENT ASSIGNMENTS
                # ==================================================

                if method == "unseen_experiments":

                    assert experiments == expected[split], (
                        f"Incorrect experiment assignment: "
                        f"{system} / {split}\n"
                        f"Expected: {sorted(expected[split])}\n"
                        f"Actual: {sorted(experiments)}"
                    )

                    print(
                        f"Experiment assignment PASSED: {split}",
                        flush=True
                    )


            # ==================================================
            # 7. CHECK REQUEST ID OVERLAP
            # ==================================================

            print(
                f"\nChecking request ID overlap: {system} | {method}",
                flush=True
            )

            for a, b in combinations(datasets, 2):

                print(
                    f"Comparing {a} vs {b}...",
                    flush=True
                )

                overlap = (
                    datasets[a]
                    .select("request_id")
                    .join(
                        datasets[b].select("request_id"),
                        "request_id",
                        "inner"
                    )
                    .limit(1)
                    .count()
                )

                assert overlap == 0, (
                    f"Request overlap: {system} | {method} | {a} | {b}"
                )

            print(
                "Request ID overlap check PASSED",
                flush=True
            )


            # ==================================================
            # 8. TEMPORAL VERIFICATION FOR METHOD A
            # ==================================================

            if method == "within_experiment":

                print(
                    f"\nChecking temporal separation: {system}",
                    flush=True
                )

                for a, b in [
                    ("train", "validation"),
                    ("validation", "test"),
                ]:

                    print(
                        f"Checking {a} vs {b}...",
                        flush=True
                    )

                    previous = (
                        datasets[a]
                        .groupBy("source_experiment")
                        .agg(
                            F.max(
                                "estimated_completion_time"
                            ).alias("last_completion")
                        )
                    )

                    following = (
                        datasets[b]
                        .groupBy("source_experiment")
                        .agg(
                            F.min("event_time")
                            .alias("first_arrival")
                        )
                    )

                    violations = (
                        previous.join(
                            following,
                            "source_experiment"
                        )
                        .filter(
                            F.col("last_completion").isNull()
                            | F.col("first_arrival").isNull()
                            | (
                                F.col("last_completion")
                                >= F.col("first_arrival")
                            )
                        )
                        .count()
                    )

                    assert violations == 0, (
                        f"Temporal overlap detected: "
                        f"{system} | {a} | {b} | "
                        f"Violations: {violations}"
                    )

                    print(
                        f"Temporal check PASSED: {a} vs {b}",
                        flush=True
                    )


            # ==================================================
            # 9. FINAL RESULT
            # ==================================================

            print(
                f"\nPASSED: {system} / {method}",
                flush=True
            )


    print(
        "\nALL REQUEST SPLIT VERIFICATIONS PASSED!",
        flush=True
    )


finally:

    spark.stop()

    print(
        "\nSpark session stopped.",
        flush=True
    )

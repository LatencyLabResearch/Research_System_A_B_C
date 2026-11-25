from pathlib import Path
import json

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

from spark_config import configure_spark_environment

# Configure Java, Hadoop and PySpark
configure_spark_environment()

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ML_ROOT = Path(__file__).resolve().parents[1]

GOLD_PATH = ML_ROOT / "data" / "gold" / "latency_prediction"

OUTPUT_ROOT = ML_ROOT / "data" / "ml_splits" / "System_b"

METHOD_A_ROOT = OUTPUT_ROOT / "within_experiment"
METHOD_B_ROOT = OUTPUT_ROOT / "unseen_experiments"

REPORT_PATH = (
    ML_ROOT / "reports" / "ml" / "System_b"
    / "System_b_split_report.json"
)

# Change this list only if Gold inspection shows a different value.
SYSTEM_B_VALUES = ["system_b", "systemb", "b"]

EXPECTED_EXPERIMENTS = [f"exp{i}" for i in range(1, 24)]

# These ratios produce 55% train, 25% validation, 20% test.
TRAIN_RATIO = 0.55
VALIDATION_RATIO = 0.25

EXPECTED_TARGET_OFFSET_SECONDS = 40
TARGET_WINDOW_SECONDS = 10

# ============================================================
# 2. SPARK SESSION
# ============================================================

def create_spark():
    spark = (
        SparkSession.builder
        .appName("System_B_ML_Dataset_Splitting")
        .master("local[2]")
        .config("spark.ui.enabled", "false")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.adaptive.enabled", "true")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")
    return spark


# ============================================================
# 3. NORMALISE EXPERIMENT IDENTIFIERS
# ============================================================

def normalise_experiment(df):
    return df.withColumn(
        "_experiment_id",
        F.concat(
            F.lit("exp"),
            F.regexp_extract(
                F.lower(F.trim(F.col("source_experiment"))),
                r"exp_?0*(\d+)",
                1,
            ),
        ),
    )


# ============================================================
# 4. LOAD ONLY SYSTEM B FROM GOLD
# ============================================================

def load_system_b(spark):
    print("\nReading Gold dataset...")

    if not GOLD_PATH.exists():
        raise FileNotFoundError(
            f"Gold dataset does not exist: {GOLD_PATH}"
        )

    gold = spark.read.parquet(str(GOLD_PATH))

    required_columns = [
        "source_system",
        "source_experiment",
        "instance_id",
        "window_start",
        "future_window_start",
        "future_avg_latency_ms",
    ]

    missing = [column for column in required_columns if column not in gold.columns]
    if missing:
        raise ValueError(f"Gold dataset is missing columns: {missing}")

    # Filter SYSTEM B only.
    system_b = gold.filter(
        F.lower(F.trim(F.col("source_system"))).isin(SYSTEM_B_VALUES)
    )

    if system_b.limit(1).count() == 0:
        raise ValueError(
            "No SYSTEM B records found. "
            "Check SYSTEM_B_VALUES against the values in Gold."
        )

    # Normalise experiment identifiers.
    system_b = normalise_experiment(system_b)

    # Convert time columns and target to usable types.
    # IMPORTANT: use the lowercase system_b variable consistently.
    system_b = (
        system_b
        .withColumn("_window_start", F.to_timestamp("window_start"))
        .withColumn("_future_start", F.to_timestamp("future_window_start"))
        .withColumn("_target", F.col("future_avg_latency_ms").cast("double"))
    )

    invalid = system_b.filter(
        (F.col("_experiment_id") == "exp")
        | F.col("_window_start").isNull()
        | F.col("_future_start").isNull()
        | F.col("_target").isNull()
        | F.isnan("_target")
        | (F.col("_target") < 0)
    )

    if invalid.limit(1).count() > 0:
        invalid.select(
            "source_system",
            "source_experiment",
            "window_start",
            "future_window_start",
            "future_avg_latency_ms",
            "_experiment_id",
        ).show(20, truncate=False)

        raise ValueError(
            "Invalid experiment IDs, timestamps, or target values "
            "exist in SYSTEM B. Inspect Gold quality before splitting."
        )

    # Check the actual target-window start offset.
    system_b = system_b.withColumn(
        "_target_offset_seconds",
        F.col("_future_start").cast("long")
        - F.col("_window_start").cast("long"),
    )

    offset_stats = system_b.agg(
        F.min("_target_offset_seconds").alias("min_offset"),
        F.max("_target_offset_seconds").alias("max_offset"),
    ).first()

    print(
        "\nTarget-window start offset:",
        offset_stats["min_offset"],
        "to",
        offset_stats["max_offset"],
        "seconds",
    )

    if (
        offset_stats["min_offset"] != EXPECTED_TARGET_OFFSET_SECONDS
        or offset_stats["max_offset"] != EXPECTED_TARGET_OFFSET_SECONDS
    ):
        raise ValueError(
            f"The Gold target offset is not consistently "
            f"{EXPECTED_TARGET_OFFSET_SECONDS} seconds. Check Gold "
            "feature engineering before proceeding."
        )

    # Verify that all expected experiments exist.
    actual_experiments = {
        row["_experiment_id"]
        for row in system_b.select("_experiment_id").distinct().collect()
    }

    expected = set(EXPECTED_EXPERIMENTS)
    missing_experiments = sorted(expected - actual_experiments)
    unexpected_experiments = sorted(actual_experiments - expected)

    if missing_experiments or unexpected_experiments:
        raise ValueError(
            "SYSTEM B experiment coverage mismatch. "
            f"Missing: {missing_experiments}; "
            f"Unexpected: {unexpected_experiments}"
        )

    print("\nSYSTEM B Gold data loaded successfully.")
    print(f"SYSTEM B records: {system_b.count():,}")
    print(f"All {len(EXPECTED_EXPERIMENTS)} expected experiments are present.")

    return system_b


# ============================================================
# 5. SAVE PARQUET SPLIT
# ============================================================

def save_split(df, output_path):
    output_path = Path(output_path)
    output_path.mkdir(parents=True, exist_ok=True)

    helper_columns = [
        "_experiment_id",
        "_window_start",
        "_future_start",
        "_target",
        "_target_offset_seconds",
        "_future_end",
        "_time_rank",
        "_total_times",
        "_train_end",
        "_validation_end",
        "_split",
        "_validation_start",
        "_test_start",
    ]

    existing_helpers = [column for column in helper_columns if column in df.columns]
    output = df.drop(*existing_helpers)

    (
        output.write
        .mode("overwrite")
        .partitionBy("source_system")
        .parquet(str(output_path))
    )

    print(f"Saved: {output_path}")


# ============================================================
# 6. METHOD A: CHRONOLOGICAL SPLITTING
# ============================================================

def create_method_a(system_b):
    print("\n========================================")
    print("METHOD A: CHRONOLOGICAL SPLITTING")
    print("========================================")

    # Split each experiment independently in chronological order.
    # All instance records sharing an experiment timestamp get
    # the same split assignment.

    unique_times = system_b.select(
        "_experiment_id", "_window_start"
    ).distinct()

    time_window = (
        Window
        .partitionBy("_experiment_id")
        .orderBy("_window_start")
    )

    complete_window = Window.partitionBy("_experiment_id")

    ranked = (
        unique_times
        .withColumn("_time_rank", F.row_number().over(time_window))
        .withColumn("_total_times", F.count("*").over(complete_window))
        .withColumn(
            "_train_end",
            F.floor(F.col("_total_times") * TRAIN_RATIO),
        )
        .withColumn(
            "_validation_end",
            F.floor(
                F.col("_total_times") * (TRAIN_RATIO + VALIDATION_RATIO)
            ),
        )
    )

    insufficient = (
        ranked.groupBy("_experiment_id")
        .agg(
            F.max("_total_times").alias("total_times"),
            F.max("_train_end").alias("train_end"),
            F.max("_validation_end").alias("validation_end"),
        )
        .filter(
            (F.col("total_times") < 7)
            | (F.col("train_end") < 1)
            | (F.col("validation_end") <= F.col("train_end"))
            | (F.col("validation_end") >= F.col("total_times"))
        )
    )

    if insufficient.limit(1).count() > 0:
        insufficient.show(30, truncate=False)
        raise ValueError(
            "Some experiments do not have enough distinct timestamps "
            "for the configured 55/25/20 chronological split."
        )

    ranked = ranked.withColumn(
        "_split",
        F.when(F.col("_time_rank") <= F.col("_train_end"), "train")
        .when(F.col("_time_rank") <= F.col("_validation_end"), "validation")
        .otherwise("test"),
    )

    boundaries = (
        ranked.groupBy("_experiment_id")
        .agg(
            F.min(
                F.when(
                    F.col("_split") == "validation",
                    F.col("_window_start"),
                )
            ).alias("_validation_start"),
            F.min(
                F.when(
                    F.col("_split") == "test",
                    F.col("_window_start"),
                )
            ).alias("_test_start"),
        )
    )

    prepared = (
        system_b
        .join(
            ranked.select("_experiment_id", "_window_start", "_split"),
            on=["_experiment_id", "_window_start"],
            how="inner",
        )
        .join(boundaries, on="_experiment_id", how="inner")
        .withColumn(
            "_future_end",
            F.expr(
                f"_future_start + INTERVAL {TARGET_WINDOW_SECONDS} SECONDS"
            ),
        )
    )

    # Keep training rows only when their target window ends on or
    # before the first validation input timestamp.
    train = prepared.filter(
        (F.col("_split") == "train")
        & (F.col("_future_end") <= F.col("_validation_start"))
    )

    # Keep validation rows only when their target window ends on or
    # before the first test input timestamp.
    validation = prepared.filter(
        (F.col("_split") == "validation")
        & (F.col("_future_end") <= F.col("_test_start"))
    )

    test = prepared.filter(F.col("_split") == "test")

    # Print pre-purge and post-purge validation counts for diagnosis.
    print("\nValidation purge diagnostic:")
    (
        prepared.groupBy("_experiment_id")
        .agg(
            F.sum(
                F.when(F.col("_split") == "validation", 1).otherwise(0)
            ).alias("validation_before_purge"),
            F.sum(
                F.when(
                    (F.col("_split") == "validation")
                    & (F.col("_future_end") <= F.col("_test_start")),
                    1,
                ).otherwise(0)
            ).alias("validation_after_purge"),
            F.min(
                F.when(
                    F.col("_split") == "validation",
                    F.col("_window_start"),
                )
            ).alias("validation_start"),
            F.min("_test_start").alias("test_start"),
        )
        .orderBy("_experiment_id")
        .show(30, truncate=False)
    )

    # Every expected experiment must retain rows in every split.
    for split_name, split_df in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        present = {
            row["_experiment_id"]
            for row in split_df.select("_experiment_id").distinct().collect()
        }
        missing = set(EXPECTED_EXPERIMENTS) - present

        if missing:
            raise ValueError(
                f"Method A {split_name} has no retained records for "
                f"these experiments after purging: {sorted(missing)}. "
                "Review the purge diagnostic and split ratios; do not "
                "silently continue with missing experiment coverage."
            )

    # Verify temporal leakage boundaries.
    train_violation = train.filter(
        F.col("_future_end") > F.col("_validation_start")
    ).limit(1).count()

    validation_violation = validation.filter(
        F.col("_future_end") > F.col("_test_start")
    ).limit(1).count()

    if train_violation or validation_violation:
        raise ValueError("Temporal leakage detected after purging.")

    save_split(train, METHOD_A_ROOT / "train")
    save_split(validation, METHOD_A_ROOT / "validation")
    save_split(test, METHOD_A_ROOT / "test")

    return {"train": train, "validation": validation, "test": test}


# ============================================================
# 7. METHOD B: UNSEEN-EXPERIMENT SPLITTING
# ============================================================

def create_method_b(system_b):
    print("\n========================================")
    print("METHOD B: UNSEEN-EXPERIMENT SPLITTING")
    print("========================================")

    # IMPORTANT:
    # Confirm that these experiment assignments are the approved
    # System B assignments for your thesis before using the results.
    train_experiments = [
        "exp1", "exp2", "exp4", "exp5",
        "exp7", "exp8", "exp10", "exp11",
        "exp13", "exp14", "exp16", "exp17",
        "exp19", "exp20", "exp21", "exp22",
    ]

    validation_experiments = ["exp3", "exp9", "exp15"]
    test_experiments = ["exp6", "exp12", "exp18", "exp23"]

    all_assigned = (
        train_experiments + validation_experiments + test_experiments
    )

    if (
        len(all_assigned) != len(EXPECTED_EXPERIMENTS)
        or len(set(all_assigned)) != len(EXPECTED_EXPERIMENTS)
        or set(all_assigned) != set(EXPECTED_EXPERIMENTS)
    ):
        raise ValueError(
            "Method B assignments are incomplete, duplicated, "
            "or do not match the expected experiments."
        )

    assignments = (
        [(experiment, "train") for experiment in train_experiments]
        + [(experiment, "validation") for experiment in validation_experiments]
        + [(experiment, "test") for experiment in test_experiments]
    )

    mapping = system_b.sparkSession.createDataFrame(
        assignments,
        ["_experiment_id", "_split"],
    )

    prepared = system_b.join(mapping, on="_experiment_id", how="inner")

    train = prepared.filter(F.col("_split") == "train")
    validation = prepared.filter(F.col("_split") == "validation")
    test = prepared.filter(F.col("_split") == "test")

    train_ids = {
        row["_experiment_id"]
        for row in train.select("_experiment_id").distinct().collect()
    }
    validation_ids = {
        row["_experiment_id"]
        for row in validation.select("_experiment_id").distinct().collect()
    }
    test_ids = {
        row["_experiment_id"]
        for row in test.select("_experiment_id").distinct().collect()
    }

    if (
        train_ids & validation_ids
        or train_ids & test_ids
        or validation_ids & test_ids
    ):
        raise ValueError("Experiment-level leakage detected in Method B.")

    if (
        train_ids != set(train_experiments)
        or validation_ids != set(validation_experiments)
        or test_ids != set(test_experiments)
    ):
        raise ValueError(
            "Method B output experiment assignments do not match "
            "the configured assignments."
        )

    save_split(train, METHOD_B_ROOT / "train")
    save_split(validation, METHOD_B_ROOT / "validation")
    save_split(test, METHOD_B_ROOT / "test")

    return {"train": train, "validation": validation, "test": test}


# ============================================================
# 8. GENERATE REPORT
# ============================================================

def make_summary(method_name, splits):
    result = {"method": method_name, "splits": {}}

    for split_name, split_df in splits.items():
        print(f"\n{method_name} - {split_name.upper()}")

        counts = (
            split_df.groupBy("_experiment_id")
            .count()
            .orderBy("_experiment_id")
            .collect()
        )

        experiment_details = [
            {"experiment": row["_experiment_id"], "records": row["count"]}
            for row in counts
        ]

        total_records = sum(item["records"] for item in experiment_details)
        print(f"Total records: {total_records:,}")

        for item in experiment_details:
            print(f"  {item['experiment']}: {item['records']:,}")

        result["splits"][split_name] = {
            "total_records": total_records,
            "experiments": experiment_details,
        }

    return result


# ============================================================
# 9. MAIN
# ============================================================

def main():
    spark = create_spark()

    try:
        print("\nStarting SYSTEM B splitting workflow...")

        system_b = load_system_b(spark)
        original_count = system_b.count()

        method_a = create_method_a(system_b)
        method_b = create_method_b(system_b)

        report = {
            "system": "System_b",
            "gold_path": str(GOLD_PATH),
            "original_records": original_count,
            "method_a": make_summary("within_experiment", method_a),
            "method_b": make_summary("unseen_experiments", method_b),
        }

        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

        with open(REPORT_PATH, "w", encoding="utf-8") as file:
            json.dump(report, file, indent=4)

        print("\n========================================")
        print("SYSTEM B SPLITTING COMPLETED")
        print("========================================")
        print(f"Method A: {METHOD_A_ROOT}")
        print(f"Method B: {METHOD_B_ROOT}")
        print(f"Report: {REPORT_PATH}")

    finally:
        spark.stop()


if __name__ == "__main__":
    main()

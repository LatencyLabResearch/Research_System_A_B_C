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

OUTPUT_ROOT = (
    ML_ROOT / "data" / "ml_splits" / "system_a"
)

METHOD_A_ROOT = OUTPUT_ROOT / "within_experiment"
METHOD_B_ROOT = OUTPUT_ROOT / "unseen_experiments"

REPORT_PATH = (
    ML_ROOT / "reports" / "ml" / "system_a"
    / "system_a_split_report.json"
)

# Change this list if Step 3 shows a different System A value.
SYSTEM_A_VALUES = ["system_a", "systema", "a"]

EXPECTED_EXPERIMENTS = [
    f"exp{i}" for i in range(1, 24)
]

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
        .appName("System_A_ML_Dataset_Splitting")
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
                1
            )
        )
    )

# ============================================================
# 4. LOAD ONLY SYSTEM A FROM GOLD
# ============================================================

def load_system_a(spark):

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

    missing = [
        column for column in required_columns
        if column not in gold.columns
    ]

    if missing:
        raise ValueError(
            f"Gold dataset is missing columns: {missing}"
        )

    # Filter System A only.
    system_a = gold.filter(
        F.lower(F.trim(F.col("source_system"))).isin(
            SYSTEM_A_VALUES
        )
    )

    if system_a.limit(1).count() == 0:
        raise ValueError(
            "No System A records found. "
            "Check SYSTEM_A_VALUES using Step 3 inspection."
        )

    # Normalise experiment identifiers.
    system_a = normalise_experiment(system_a)

    # Convert time columns to Spark timestamps.
    system_a = (
        system_a
        .withColumn(
            "_window_start",
            F.to_timestamp("window_start")
        )
        .withColumn(
            "_future_start",
            F.to_timestamp("future_window_start")
        )
        .withColumn(
            "_target",
            F.col("future_avg_latency_ms").cast("double")
        )
    )

    # Check timestamp and target validity.
    invalid = system_a.filter(
        F.col("_experiment_id").isin("exp")
        | F.col("_window_start").isNull()
        | F.col("_future_start").isNull()
        | F.col("_target").isNull()
        | F.isnan("_target")
        | (F.col("_target") < 0)
    )

    if invalid.limit(1).count() > 0:
        raise ValueError(
            "Invalid experiment IDs, timestamps, or target values "
            "exist in System A. Inspect Gold quality before splitting."
        )

    # Check the actual target-window offset.
    system_a = system_a.withColumn(
        "_target_offset_seconds",
        F.col("_future_start").cast("long")
        - F.col("_window_start").cast("long")
    )

    offset_stats = system_a.agg(
        F.min("_target_offset_seconds").alias("min_offset"),
        F.max("_target_offset_seconds").alias("max_offset"),
    ).first()

    print(
        "\nTarget-window start offset:",
        offset_stats["min_offset"],
        "to",
        offset_stats["max_offset"],
        "seconds"
    )

    if (
        offset_stats["min_offset"]
        != EXPECTED_TARGET_OFFSET_SECONDS
        or offset_stats["max_offset"]
        != EXPECTED_TARGET_OFFSET_SECONDS
    ):
        raise ValueError(
            "The Gold target offset is not consistently 40 seconds. "
            "Check the Gold feature-engineering logic and update "
            "the expected offset before proceeding."
        )

    # Verify all 23 experiments exist.
    actual_experiments = {
        row["_experiment_id"]
        for row in (
            system_a
            .select("_experiment_id")
            .distinct()
            .collect()
        )
    }

    expected = set(EXPECTED_EXPERIMENTS)

    missing_experiments = sorted(expected - actual_experiments)
    unexpected_experiments = sorted(actual_experiments - expected)

    if missing_experiments or unexpected_experiments:
        raise ValueError(
            f"System A experiment coverage mismatch. "
            f"Missing: {missing_experiments}; "
            f"Unexpected: {unexpected_experiments}"
        )

    print("\nSystem A Gold data loaded successfully.")
    print(f"System A records: {system_a.count():,}")
    print("All 23 experiments are present.")

    return system_a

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

    existing_helpers = [
        column for column in helper_columns
        if column in df.columns
    ]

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

def create_method_a(system_a):

    print("\n========================================")
    print("METHOD A: CHRONOLOGICAL SPLITTING")
    print("========================================")

    # Each experiment is split independently.
    # All instance records with the same experiment timestamp
    # receive the same split assignment.

    unique_times = (
        system_a
        .select("_experiment_id", "_window_start")
        .distinct()
    )

    time_window = (
        Window
        .partitionBy("_experiment_id")
        .orderBy("_window_start")
    )

    complete_window = (
        Window
        .partitionBy("_experiment_id")
    )

    ranked = (
        unique_times
        .withColumn(
            "_time_rank",
            F.row_number().over(time_window)
        )
        .withColumn(
            "_total_times",
            F.count("*").over(complete_window)
        )
        .withColumn(
            "_train_end",
            F.floor(
                F.col("_total_times") * TRAIN_RATIO
            )
        )
        .withColumn(
            "_validation_end",
            F.floor(
                F.col("_total_times")
                * (TRAIN_RATIO + VALIDATION_RATIO)
            )
        )
    )

    # Do not silently create empty initial splits.
    insufficient = ranked.groupBy("_experiment_id").agg(
        F.max("_total_times").alias("total_times"),
        F.max("_train_end").alias("train_end"),
        F.max("_validation_end").alias("validation_end"),
    ).filter(
        (F.col("total_times") < 7)
        | (F.col("train_end") < 1)
        | (F.col("validation_end") <= F.col("train_end"))
        | (F.col("validation_end") >= F.col("total_times"))
    )

    if insufficient.limit(1).count() > 0:
        insufficient.show(30, truncate=False)
        raise ValueError(
            "Some experiments do not have enough distinct windows "
            "for a 70/15/15 chronological split."
        )

    ranked = ranked.withColumn(
        "_split",
        F.when(
            F.col("_time_rank") <= F.col("_train_end"),
            "train"
        )
        .when(
            F.col("_time_rank") <= F.col("_validation_end"),
            "validation"
        )
        .otherwise("test")
    )

    # Find the first timestamp of validation and test
    # for each experiment.
    boundaries = (
        ranked
        .groupBy("_experiment_id")
        .agg(
            F.min(
                F.when(
                    F.col("_split") == "validation",
                    F.col("_window_start")
                )
            ).alias("_validation_start"),

            F.min(
                F.when(
                    F.col("_split") == "test",
                    F.col("_window_start")
                )
            ).alias("_test_start"),
        )
    )

    prepared = (
        system_a
        .join(
            ranked.select(
                "_experiment_id",
                "_window_start",
                "_split",
            ),
            on=["_experiment_id", "_window_start"],
            how="inner",
        )
        .join(
            boundaries,
            on="_experiment_id",
            how="inner",
        )
        .withColumn(
            "_future_end",
            F.expr(
                "_future_start + INTERVAL 10 SECONDS"
            )
        )
    )

    # Purge training rows whose target windows overlap validation.
    train = prepared.filter(
        (F.col("_split") == "train")
        & (F.col("_future_end") <= F.col("_validation_start"))
    )

    # Purge validation rows whose target windows overlap testing.
    validation = prepared.filter(
        (F.col("_split") == "validation")
        & (F.col("_future_end") <= F.col("_test_start"))
    )

    test = prepared.filter(
        F.col("_split") == "test"
    )

    # Ensure all three splits have records for every experiment.
    for name, split_df in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:

        counts = (
            split_df
            .groupBy("_experiment_id")
            .count()
        )

        missing = (
            set(EXPECTED_EXPERIMENTS)
            - {
                row["_experiment_id"]
                for row in counts.select("_experiment_id").collect()
            }
        )

        if missing:
            raise ValueError(
                f"Method A {name} has no retained records for "
                f"these experiments after purging: {sorted(missing)}. "
                "Do not proceed with this 70/15/15 configuration."
            )

    # Verify temporal boundary conditions.
    train_violation = train.filter(
        F.col("_future_end") > F.col("_validation_start")
    ).limit(1).count()

    validation_violation = validation.filter(
        F.col("_future_end") > F.col("_test_start")
    ).limit(1).count()

    if train_violation or validation_violation:
        raise ValueError(
            "Temporal leakage detected after purging."
        )

    save_split(train, METHOD_A_ROOT / "train")
    save_split(validation, METHOD_A_ROOT / "validation")
    save_split(test, METHOD_A_ROOT / "test")

    return {
        "train": train,
        "validation": validation,
        "test": test,
    }

# ============================================================
# 7. METHOD B: UNSEEN-EXPERIMENT SPLITTING
# ============================================================

def create_method_b(system_a):

    print("\n========================================")
    print("METHOD B: UNSEEN-EXPERIMENT SPLITTING")
    print("========================================")

    train_experiments = [
        "exp1", "exp2", "exp4", "exp5",
        "exp7", "exp8", "exp10", "exp11",
        "exp13", "exp14", "exp16", "exp17",
        "exp19", "exp20", "exp21", "exp22",
    ]

    validation_experiments = [
        "exp3", "exp9", "exp15",
    ]

    test_experiments = [
        "exp6", "exp12", "exp18", "exp23",
    ]

    all_assigned = (
        train_experiments
        + validation_experiments
        + test_experiments
    )

    if (
        len(all_assigned) != 23
        or len(set(all_assigned)) != 23
        or set(all_assigned) != set(EXPECTED_EXPERIMENTS)
    ):
        raise ValueError(
            "Method B assignments are incomplete or duplicated."
        )

    assignments = (
        [(experiment, "train") for experiment in train_experiments]
        + [
            (experiment, "validation")
            for experiment in validation_experiments
        ]
        + [(experiment, "test") for experiment in test_experiments]
    )

    mapping = system_a.sparkSession.createDataFrame(
        assignments,
        ["_experiment_id", "_split"],
    )

    prepared = system_a.join(
        mapping,
        on="_experiment_id",
        how="inner",
    )

    train = prepared.filter(F.col("_split") == "train")
    validation = prepared.filter(F.col("_split") == "validation")
    test = prepared.filter(F.col("_split") == "test")

    # Check that no experiment occurs in more than one split.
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
        raise ValueError(
            "Experiment-level leakage detected in Method B."
        )

    # Confirm exact expected assignments.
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

    return {
        "train": train,
        "validation": validation,
        "test": test,
    }

# ============================================================
# 8. GENERATE REPORT
# ============================================================

def make_summary(method_name, splits):

    result = {
        "method": method_name,
        "splits": {},
    }

    for split_name, split_df in splits.items():

        print(f"\n{method_name} - {split_name.upper()}")

        counts = (
            split_df
            .groupBy("_experiment_id")
            .count()
            .orderBy("_experiment_id")
            .collect()
        )

        experiment_details = [
            {
                "experiment": row["_experiment_id"],
                "records": row["count"],
            }
            for row in counts
        ]

        total_records = sum(
            row["records"] for row in experiment_details
        )

        print(f"Total records: {total_records:,}")

        for item in experiment_details:
            print(
                f"  {item['experiment']}: "
                f"{item['records']:,}"
            )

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

        print("\nStarting System A splitting workflow...")

        system_a = load_system_a(spark)

        original_count = system_a.count()

        # Method A
        method_a = create_method_a(system_a)

        # Method B
        method_b = create_method_b(system_a)

        report = {
            "system": "system_a",
            "gold_path": str(GOLD_PATH),
            "original_records": original_count,
            "method_a": make_summary(
                "within_experiment",
                method_a,
            ),
            "method_b": make_summary(
                "unseen_experiments",
                method_b,
            ),
        }

        REPORT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            REPORT_PATH,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(report, file, indent=4)

        print("\n========================================")
        print("SYSTEM A SPLITTING COMPLETED")
        print("========================================")

        print(f"Method A: {METHOD_A_ROOT}")
        print(f"Method B: {METHOD_B_ROOT}")
        print(f"Report: {REPORT_PATH}")

    finally:
        spark.stop()

if __name__ == "__main__":
    main()
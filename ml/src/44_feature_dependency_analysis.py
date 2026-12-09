
import json
import gc
from pathlib import Path

import duckdb
import pandas as pd

from request_ml_config import (
    SYSTEMS,
    METHODS,
    SPLIT_ROOT,
    REPORT_ROOT,
    ALL_FEATURES,
)


# ============================================================
# 1. OUTPUT LOCATION
# ============================================================

PHASE2_REPORT_ROOT = (
    REPORT_ROOT.parent / "request_level_phase2"
)

OUTPUT_ROOT = (
    PHASE2_REPORT_ROOT / "feature_dependency_analysis"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. DEFINE NON-OVERLAPPING FEATURE GROUPS
# ============================================================

FEATURE_GROUPS = {

    "G1_request_capacity": [
        "http_method",
        "endpoint_id",
        "complexity_score",
        "db_query_count",
        "payload_size_kb",
        "instance_count",
    ],

    "G2_telemetry": [
        "cpu_utilization_pct",
        "memory_usage_mb",
        "active_connections",
        "event_loop_lag_ms",
        "rolling_avg_cpu_5s",
        "rolling_avg_latency_5s",
        "p95_latency_5s",
        "p99_latency_5s",
        "req_per_sec",
    ],

    "G3_workload": [
        "concurrent_users",
        "traffic_pattern",
        "workload_type",
    ],
}


FEATURE_TO_GROUP = {
    feature: group
    for group, features in FEATURE_GROUPS.items()
    for feature in features
}


FEATURES = list(dict.fromkeys(ALL_FEATURES))


# Verify that all configured input features
# are covered by the analytical groups.

if set(FEATURES) != set(FEATURE_TO_GROUP):
    raise ValueError(
        "Feature groups do not match ALL_FEATURES"
    )


# ============================================================
# 3. DETERMINANT CANDIDATES
# ============================================================

DETERMINANTS = [
    "endpoint_id",
    "http_method",
    "complexity_score",
    "db_query_count",
    "instance_count",
    "concurrent_users",
    "traffic_pattern",
    "workload_type",
]


# ============================================================
# 4. ANALYSIS SETTINGS
# ============================================================

# These are screening settings, not universal
# statistical rules.

MIN_REPEATED_ROW_COVERAGE = 0.95

MAX_DETERMINANT_CARDINALITY = 10_000

DUCKDB_MEMORY_LIMIT = "512MB"

DUCKDB_THREADS = 2


# ============================================================
# 5. SQL IDENTIFIER HELPER
# ============================================================

def quote_identifier(name):

    return '"' + name.replace('"', '""') + '"'


# ============================================================
# 6. FEATURE PROFILING
# ============================================================

def profile_features(connection, total_rows):

    expressions = []

    for index, feature in enumerate(FEATURES):

        column = quote_identifier(feature)

        expressions.extend([

            f"""
            COUNT({column})
            AS non_null_{index}
            """,

            f"""
            COUNT(DISTINCT {column})
            AS unique_{index}
            """,

        ])

    query = (
        "SELECT "
        + ", ".join(expressions)
        + " FROM training_data"
    )

    result = connection.execute(
        query
    ).fetchone()

    records = []

    for index, feature in enumerate(FEATURES):

        non_null_rows = int(
            result[index * 2]
        )

        unique_values = int(
            result[index * 2 + 1]
        )

        missing_rows = (
            total_rows - non_null_rows
        )

        if non_null_rows == 0:

            status = "all_missing"

        elif unique_values == 1:

            status = "constant_non_null_values"

        else:

            status = "variable"

        records.append({

            "feature": feature,

            "feature_group": (
                FEATURE_TO_GROUP[feature]
            ),

            "total_rows": total_rows,

            "non_null_rows": non_null_rows,

            "missing_rows": missing_rows,

            "missing_percentage": (
                missing_rows / total_rows * 100
            ),

            "unique_values": unique_values,

            "unique_ratio": (
                unique_values / non_null_rows
                if non_null_rows > 0
                else None
            ),

            "feature_status": status,

        })

    return pd.DataFrame(records)


# ============================================================
# 7. FUNCTIONAL DEPENDENCY ANALYSIS
# ============================================================

def analyse_determinant(
    connection,
    determinant,
    profile_lookup,
    total_rows,
):

    determinant_column = quote_identifier(
        determinant
    )

    determinant_unique = int(
        profile_lookup[determinant][
            "unique_values"
        ]
    )

    dependent_features = [

        feature

        for feature in FEATURES

        if feature != determinant

    ]

    records = []

    # Avoid excessive grouping of
    # high-cardinality determinant columns.

    if determinant_unique > MAX_DETERMINANT_CARDINALITY:

        for dependent in dependent_features:

            records.append({

                "determinant": determinant,

                "dependent": dependent,

                "determinant_group": (
                    FEATURE_TO_GROUP[determinant]
                ),

                "dependent_group": (
                    FEATURE_TO_GROUP[dependent]
                ),

                "relationship_scope": (
                    "within_group"
                    if FEATURE_TO_GROUP[determinant]
                    == FEATURE_TO_GROUP[dependent]
                    else "between_groups"
                ),

                "determinant_unique_values": (
                    determinant_unique
                ),

                "status": (
                    "skipped_high_cardinality"
                ),

            })

        return records

    # --------------------------------------------------------
    # Build grouped aggregations.
    #
    # For each determinant value:
    # - count valid dependent observations
    # - find minimum dependent value
    # - find maximum dependent value
    #
    # If minimum != maximum,
    # the determinant has multiple dependent values.
    # --------------------------------------------------------

    group_expressions = []

    summary_expressions = []

    for index, dependent in enumerate(
        dependent_features
    ):

        column = quote_identifier(dependent)

        group_expressions.extend([

            f"""
            COUNT({column})
            AS n_{index}
            """,

            f"""
            MIN({column})
            AS min_{index}
            """,

            f"""
            MAX({column})
            AS max_{index}
            """,

        ])

        summary_expressions.extend([

            f"""
            COALESCE(SUM(n_{index}), 0)
            AS valid_rows_{index}
            """,

            f"""
            COUNT(*) FILTER (
                WHERE n_{index} > 0
            )
            AS observed_groups_{index}
            """,

            f"""
            COUNT(*) FILTER (
                WHERE n_{index} >= 2
            )
            AS repeated_groups_{index}
            """,

            f"""
            COALESCE(
                SUM(n_{index}) FILTER (
                    WHERE n_{index} >= 2
                ),
                0
            )
            AS repeated_rows_{index}
            """,

            f"""
            COUNT(*) FILTER (
                WHERE n_{index} >= 2
                AND min_{index} <> max_{index}
            )
            AS violating_groups_{index}
            """,

            f"""
            COALESCE(
                SUM(n_{index}) FILTER (
                    WHERE n_{index} >= 2
                    AND min_{index} <> max_{index}
                ),
                0
            )
            AS conflicting_group_rows_{index}
            """,

        ])

    query = f"""
        WITH grouped_data AS (

            SELECT

                {determinant_column},

                {", ".join(group_expressions)}

            FROM training_data

            WHERE {determinant_column}
                IS NOT NULL

            GROUP BY {determinant_column}

        )

        SELECT

            {", ".join(summary_expressions)}

        FROM grouped_data
    """

    result = connection.execute(
        query
    ).fetchone()

    # --------------------------------------------------------
    # Convert aggregated results into report records.
    # --------------------------------------------------------

    for index, dependent in enumerate(
        dependent_features
    ):

        offset = index * 6

        valid_rows = int(
            result[offset]
        )

        observed_groups = int(
            result[offset + 1]
        )

        repeated_groups = int(
            result[offset + 2]
        )

        repeated_rows = int(
            result[offset + 3]
        )

        violating_groups = int(
            result[offset + 4]
        )

        conflicting_group_rows = int(
            result[offset + 5]
        )

        dependent_unique = int(
            profile_lookup[dependent][
                "unique_values"
            ]
        )

        repeated_coverage = (

            repeated_rows / valid_rows

            if valid_rows > 0

            else 0.0

        )

        valid_pair_coverage = (
            valid_rows / total_rows
        )

        violation_group_rate = (

            violating_groups / repeated_groups

            if repeated_groups > 0

            else None

        )

        conflicting_group_row_rate = (

            conflicting_group_rows / repeated_rows

            if repeated_rows > 0

            else None

        )

        # ----------------------------------------------------
        # Classify the observed relationship.
        # ----------------------------------------------------

        if valid_rows == 0:

            status = "no_valid_observations"

        elif dependent_unique == 1:

            status = "trivial_constant_dependent"

        elif determinant_unique <= 1:

            status = "constant_determinant"

        elif violating_groups > 0:

            status = "not_exact_dependency"

        elif repeated_groups == 0:

            status = "insufficient_repeated_groups"

        elif (
            repeated_coverage
            < MIN_REPEATED_ROW_COVERAGE
        ):

            status = "insufficient_repeated_coverage"

        elif valid_pair_coverage < 1.0:

            status = (
                "exact_on_complete_cases_only"
            )

        else:

            status = "observed_exact_dependency"

        records.append({

            "determinant": determinant,

            "dependent": dependent,

            "determinant_group": (
                FEATURE_TO_GROUP[determinant]
            ),

            "dependent_group": (
                FEATURE_TO_GROUP[dependent]
            ),

            "relationship_scope": (

                "within_group"

                if FEATURE_TO_GROUP[determinant]
                == FEATURE_TO_GROUP[dependent]

                else "between_groups"

            ),

            "determinant_unique_values": (
                determinant_unique
            ),

            "dependent_unique_values": (
                dependent_unique
            ),

            "valid_rows": valid_rows,

            "excluded_rows": (
                total_rows - valid_rows
            ),

            "valid_pair_coverage": (
                valid_pair_coverage
            ),

            "observed_groups": observed_groups,

            "repeated_groups": repeated_groups,

            "repeated_rows": repeated_rows,

            "repeated_row_coverage": (
                repeated_coverage
            ),

            "violating_groups": violating_groups,

            "violation_group_rate": (
                violation_group_rate
            ),

            "conflicting_group_rows": (
                conflicting_group_rows
            ),

            "conflicting_group_row_rate": (
                conflicting_group_row_rate
            ),

            "status": status,

        })

    return records


# ============================================================
# 8. PROCESS ALL FOUR CONFIGURATIONS
# ============================================================

all_profiles = []

all_dependencies = []

all_summaries = []


for system in SYSTEMS:

    for method in METHODS:

        print("\n" + "=" * 65)

        print("System:", system)

        print("Method:", method)

        print("=" * 65)

        train_path = (

            SPLIT_ROOT
            / system
            / method
            / "train"

        )

        if not train_path.exists():

            raise FileNotFoundError(
                train_path
            )

        parquet_files = sorted(
            train_path.rglob("*.parquet")
        )

        if not parquet_files:

            raise FileNotFoundError(
                f"No Parquet files: {train_path}"
            )

        output = (

            OUTPUT_ROOT
            / system
            / method

        )

        output.mkdir(
            parents=True,
            exist_ok=True,
        )

        temp_path = (
            output / "duckdb_temp"
        )

        temp_path.mkdir(
            parents=True,
            exist_ok=True,
        )

        connection = duckdb.connect(
            database=":memory:"
        )

        try:

            connection.execute(
                f"SET memory_limit = "
                f"'{DUCKDB_MEMORY_LIMIT}'"
            )

            connection.execute(
                f"SET threads = "
                f"{DUCKDB_THREADS}"
            )

            connection.execute(
                "SET preserve_insertion_order = false"
            )

            temp_sql = (
                temp_path.resolve()
                .as_posix()
                .replace("'", "''")
            )

            connection.execute(
                f"SET temp_directory = "
                f"'{temp_sql}'"
            )

            # Read all training Parquet files.

            relation = connection.from_parquet(

                [
                    str(path)
                    for path in parquet_files
                ],

                hive_partitioning=True,

            )

            relation.create_view(
                "training_data"
            )

            # Verify expected columns.

            available_columns = set(
                relation.columns
            )

            missing_columns = (

                set(FEATURES)
                - available_columns

            )

            if missing_columns:

                raise ValueError(

                    "Missing feature columns: "
                    + str(missing_columns)

                )

            total_rows = int(

                connection.execute(
                    """
                    SELECT COUNT(*)
                    FROM training_data
                    """
                ).fetchone()[0]

            )

            if total_rows == 0:

                raise ValueError(
                    "Training dataset is empty"
                )

            print(
                "Complete training rows:",
                total_rows,
            )

            # ================================================
            # A. PROFILE ALL 18 FEATURES
            # ================================================

            print(
                "\nProfiling all input features..."
            )

            profile = profile_features(

                connection,

                total_rows,

            )

            profile.insert(
                0, "method", method
            )

            profile.insert(
                0, "system", system
            )

            profile.to_csv(

                output / "feature_profile.csv",

                index=False,

            )

            profile_lookup = (

                profile
                .set_index("feature")
                .to_dict(orient="index")

            )

            constant_features = profile.loc[

                profile["feature_status"]
                == "constant_non_null_values",

                "feature",

            ].tolist()

            profile.loc[

                profile["feature_status"]
                != "variable"

            ].to_csv(

                output / "constant_features.csv",

                index=False,

            )

            # ================================================
            # B. ANALYSE FUNCTIONAL DEPENDENCIES
            # ================================================

            dependency_records = []

            for determinant in DETERMINANTS:

                print(

                    "Analysing determinant:",

                    determinant,

                )

                records = analyse_determinant(

                    connection,

                    determinant,

                    profile_lookup,

                    total_rows,

                )

                dependency_records.extend(
                    records
                )

            dependencies = pd.DataFrame(
                dependency_records
            )

            dependencies.insert(
                0, "method", method
            )

            dependencies.insert(
                0, "system", system
            )

            expected_checks = (

                len(DETERMINANTS)
                * (len(FEATURES) - 1)

            )

            if len(dependencies) != expected_checks:

                raise RuntimeError(
                    "Unexpected dependency count"
                )

            dependencies.to_csv(

                output
                / "all_functional_dependencies.csv",

                index=False,

            )

            # ================================================
            # C. WITHIN-GROUP RELATIONSHIPS
            # ================================================

            within_group = dependencies.loc[

                dependencies["relationship_scope"]
                == "within_group"

            ].copy()

            within_group.to_csv(

                output
                / "within_group_dependencies.csv",

                index=False,

            )

            # ================================================
            # D. BETWEEN-GROUP RELATIONSHIPS
            # ================================================

            between_groups = dependencies.loc[

                dependencies["relationship_scope"]
                == "between_groups"

            ].copy()

            between_groups.to_csv(

                output
                / "between_group_dependencies.csv",

                index=False,

            )

            # ================================================
            # E. EXACT DEPENDENCY CANDIDATES
            # ================================================

            exact_dependencies = dependencies.loc[

                dependencies["status"].isin([

                    "observed_exact_dependency",

                    "exact_on_complete_cases_only",

                ])

            ].copy()

            exact_dependencies.to_csv(

                output
                / "exact_dependency_candidates.csv",

                index=False,

            )

            # ================================================
            # F. GROUP COVERAGE SUMMARY
            # ================================================

            group_summary = (

                dependencies.groupby([

                    "determinant_group",

                    "dependent_group",

                    "status",

                ])

                .size()

                .reset_index(
                    name="relationship_count"
                )

            )

            group_summary.to_csv(

                output
                / "dependency_group_summary.csv",

                index=False,

            )

            # ================================================
            # G. JSON SUMMARY
            # ================================================

            status_counts = {

                str(key): int(value)

                for key, value in (

                    dependencies["status"]
                    .value_counts()
                    .items()

                )

            }

            summary = {

                "system": system,

                "method": method,

                "dataset": "train",

                "full_training_rows": total_rows,

                "feature_count": len(FEATURES),

                "determinant_count": len(
                    DETERMINANTS
                ),

                "determinants": DETERMINANTS,

                "dependency_candidates": len(
                    dependencies
                ),

                "within_group_candidates": len(
                    within_group
                ),

                "between_group_candidates": len(
                    between_groups
                ),

                "constant_features": (
                    constant_features
                ),

                "exact_dependency_candidates": len(
                    exact_dependencies
                ),

                "status_counts": status_counts,

                "minimum_repeated_row_coverage": (
                    MIN_REPEATED_ROW_COVERAGE
                ),

                "maximum_determinant_cardinality": (
                    MAX_DETERMINANT_CARDINALITY
                ),

            }

            (
                output / "dependency_summary.json"
            ).write_text(

                json.dumps(
                    summary,
                    indent=2,
                ),

                encoding="utf-8",

            )

            all_profiles.append(profile)

            all_dependencies.append(
                dependencies
            )

            all_summaries.append(summary)

            print(
                json.dumps(
                    summary,
                    indent=2,
                )
            )

        finally:

            connection.close()

            gc.collect()


# ============================================================
# 9. COMBINED REPORTS
# ============================================================

pd.concat(

    all_profiles,

    ignore_index=True,

).to_csv(

    OUTPUT_ROOT
    / "all_feature_profiles.csv",

    index=False,

)


pd.concat(

    all_dependencies,

    ignore_index=True,

).to_csv(

    OUTPUT_ROOT
    / "all_system_dependency_results.csv",

    index=False,

)


(
    OUTPUT_ROOT / "overall_dependency_summary.json"
).write_text(

    json.dumps(
        all_summaries,
        indent=2,
    ),

    encoding="utf-8",

)


print("\n" + "=" * 65)

print("FEATURE DEPENDENCY ANALYSIS COMPLETED")

print("Reports saved to:")

print(OUTPUT_ROOT)

print("=" * 65)

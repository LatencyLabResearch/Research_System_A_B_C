import gc
import json
import argparse

from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency

from sklearn.feature_selection import (
    mutual_info_regression,
)

from request_ml_config import (
    SYSTEMS,
    METHODS,
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_COLUMN,
    RANDOM_STATE,
    REPORT_ROOT,
)

from request_data_loader import load_sample

# ============================================================
# 1. CONFIGURATION
# ============================================================

PHASE2_REPORT_ROOT = (
    REPORT_ROOT.parent
    / "request_level_phase2"
)

OUTPUT_ROOT = (
    PHASE2_REPORT_ROOT
    / "feature_association_analysis"
)

DEFAULT_SAMPLE_ROWS = 25_000

# ============================================================
# 2. FEATURE GROUPS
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

    for group, features
    in FEATURE_GROUPS.items()

    for feature in features
}


FEATURES = list(
    dict.fromkeys(ALL_FEATURES)
)


CATEGORICAL = [

    feature

    for feature in FEATURES

    if feature in CATEGORICAL_FEATURES
]


NUMERICAL = [

    feature

    for feature in FEATURES

    if feature not in CATEGORICAL
]


if set(FEATURES) != set(FEATURE_TO_GROUP):

    raise ValueError(
        "Feature groups do not match ALL_FEATURES"
    )


# ============================================================
# 3. COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--system",
    choices=SYSTEMS,
)

parser.add_argument(
    "--method",
    choices=METHODS,
)

parser.add_argument(
    "--sample-rows",
    type=int,
    default=DEFAULT_SAMPLE_ROWS,
)

args = parser.parse_args()


if args.sample_rows < 100:

    parser.error(
        "--sample-rows must be at least 100"
    )


systems = (
    [args.system]
    if args.system
    else SYSTEMS
)


methods = (
    [args.method]
    if args.method
    else METHODS
)


# ============================================================
# 4. CRAMER'S V
# ============================================================

def cramers_v(x, y):

    table = pd.crosstab(x, y)

    n = table.to_numpy().sum()

    rows, columns = table.shape

    if (
        n <= 1
        or rows <= 1
        or columns <= 1
    ):

        return np.nan

    chi2 = chi2_contingency(
        table,
        correction=False,
    )[0]

    phi2 = chi2 / n

    # Bias correction

    phi2_corrected = max(

        0.0,

        phi2
        - (
            (columns - 1)
            * (rows - 1)
        ) / (n - 1),

    )

    rows_corrected = (

        rows
        - (rows - 1) ** 2
        / (n - 1)

    )

    columns_corrected = (

        columns
        - (columns - 1) ** 2
        / (n - 1)

    )

    denominator = min(

        rows_corrected - 1,

        columns_corrected - 1,

    )

    if denominator <= 0:

        return np.nan

    return float(

        np.clip(

            np.sqrt(
                phi2_corrected
                / denominator
            ),

            0.0,

            1.0,

        )

    )


# ============================================================
# 5. CORRELATION RATIO
# ============================================================

def correlation_ratio(categories, values):

    frame = pd.DataFrame({

        "category": categories,

        "value": values,

    }).dropna()

    if frame.empty:

        return np.nan

    if frame["category"].nunique() <= 1:

        return np.nan

    overall_mean = frame[
        "value"
    ].mean()

    total_variation = (

        (
            frame["value"]
            - overall_mean
        ) ** 2

    ).sum()

    if total_variation <= 0:

        return np.nan

    grouped = (

        frame.groupby(
            "category",
            observed=True,
        )["value"]

        .agg(["count", "mean"])

    )

    between_group_variation = (

        grouped["count"]

        * (
            grouped["mean"]
            - overall_mean
        ) ** 2

    ).sum()

    return float(

        np.sqrt(

            np.clip(

                between_group_variation
                / total_variation,

                0.0,

                1.0,

            )

        )

    )


# ============================================================
# 6. RELATIONSHIP SCOPE
# ============================================================

def relationship_scope(feature_1, feature_2):

    if (
        FEATURE_TO_GROUP[feature_1]
        == FEATURE_TO_GROUP[feature_2]
    ):

        return "within_group"

    return "between_groups"


# ============================================================
# 7. SAVE HEATMAP
# ============================================================

def save_heatmap(
    matrix,
    title,
    output_file,
    signed=False,
):

    plt.figure(
        figsize=(15, 11)
    )

    sns.heatmap(

        matrix,

        annot=True,

        fmt=".2f",

        cmap=(
            "coolwarm"
            if signed
            else "YlGnBu"
        ),

        vmin=-1 if signed else 0,

        vmax=1,

        center=0 if signed else None,

        mask=matrix.isna(),

        linewidths=0.3,

        annot_kws={"size": 8},

    )

    plt.title(title)

    plt.xticks(
        rotation=45,
        ha="right",
    )

    plt.yticks(
        rotation=0
    )

    plt.tight_layout()

    plt.savefig(

        output_file,

        dpi=300,

        bbox_inches="tight",

    )

    plt.close()


# ============================================================
# 8. PROCESS EACH CONFIGURATION
# ============================================================

for system in systems:

    for method in methods:

        print("\n" + "=" * 65)

        print("System:", system)

        print("Method:", method)

        print("=" * 65)

        output = (

            OUTPUT_ROOT
            / system
            / method

        )

        output.mkdir(

            parents=True,

            exist_ok=True,

        )

        # ----------------------------------------------------
        # A. LOAD TRAINING SAMPLE
        # ----------------------------------------------------

        frame = load_sample(

            system,

            method,

            "train",

            FEATURES,

            max_rows=args.sample_rows,

        )

        if frame.empty:

            raise ValueError(
                "Training sample is empty"
            )

        print(
            "Sample rows:",
            len(frame),
        )

        # Validate missing values.

        required = FEATURES + [
            TARGET_COLUMN
        ]

        if frame[required].isna().any().any():

            raise ValueError(
                "Missing values detected"
            )

        # Validate numerical values.

        numeric_values = frame[
            NUMERICAL + [TARGET_COLUMN]
        ].to_numpy(dtype=np.float64)

        if not np.isfinite(
            numeric_values
        ).all():

            raise ValueError(
                "Non-finite numerical values detected"
            )

        del numeric_values

        constant_features = [

            feature

            for feature in FEATURES

            if frame[feature].nunique() <= 1

        ]

        print(
            "Constant features:",
            constant_features,
        )

        records = []

        # ----------------------------------------------------
        # B. SPEARMAN CORRELATION
        # ----------------------------------------------------

        print(
            "Calculating Spearman correlations..."
        )

        spearman = frame[
            NUMERICAL + [TARGET_COLUMN]
        ].corr(method="spearman")

        spearman.to_csv(

            output
            / "spearman_correlation_matrix.csv"

        )

        for feature_1, feature_2 in combinations(
            NUMERICAL,
            2,
        ):

            score = spearman.loc[
                feature_1,
                feature_2,
            ]

            records.append({

                "feature_1": feature_1,

                "feature_2": feature_2,

                "group_1": FEATURE_TO_GROUP[
                    feature_1
                ],

                "group_2": FEATURE_TO_GROUP[
                    feature_2
                ],

                "scope": relationship_scope(
                    feature_1,
                    feature_2,
                ),

                "method": "spearman",

                "association_score": score,

                "association_strength": (
                    abs(score)
                    if pd.notna(score)
                    else np.nan
                ),

            })

        save_heatmap(

            spearman,

            f"Spearman Correlation\n"
            f"{system} - {method}",

            output
            / "spearman_heatmap.png",

            signed=True,

        )

        # ----------------------------------------------------
        # C. CATEGORICAL VS CATEGORICAL
        # ----------------------------------------------------

        print(
            "Calculating Cramer's V..."
        )

        for feature_1, feature_2 in combinations(
            CATEGORICAL,
            2,
        ):

            score = cramers_v(

                frame[feature_1],

                frame[feature_2],

            )

            records.append({

                "feature_1": feature_1,

                "feature_2": feature_2,

                "group_1": FEATURE_TO_GROUP[
                    feature_1
                ],

                "group_2": FEATURE_TO_GROUP[
                    feature_2
                ],

                "scope": relationship_scope(
                    feature_1,
                    feature_2,
                ),

                "method": "cramers_v",

                "association_score": score,

                "association_strength": score,

            })

        # ----------------------------------------------------
        # D. CATEGORICAL VS NUMERICAL
        # ----------------------------------------------------

        print(
            "Calculating correlation ratios..."
        )

        for category in CATEGORICAL:

            for numerical in NUMERICAL:

                score = correlation_ratio(

                    frame[category],

                    frame[numerical],

                )

                records.append({

                    "feature_1": category,

                    "feature_2": numerical,

                    "group_1": FEATURE_TO_GROUP[
                        category
                    ],

                    "group_2": FEATURE_TO_GROUP[
                        numerical
                    ],

                    "scope": relationship_scope(
                        category,
                        numerical,
                    ),

                    "method": "correlation_ratio",

                    "association_score": score,

                    "association_strength": score,

                })

        # ----------------------------------------------------
        # E. SAVE ALL FEATURE PAIRS
        # ----------------------------------------------------

        associations = pd.DataFrame(
            records
        )

        expected_pairs = (

            len(FEATURES)
            * (len(FEATURES) - 1)
            // 2

        )

        if len(associations) != expected_pairs:

            raise RuntimeError(
                "Unexpected association pair count"
            )

        associations = associations.sort_values(

            "association_strength",

            ascending=False,

            na_position="last",

        )

        associations.to_csv(

            output
            / "all_feature_associations.csv",

            index=False,

        )

        within = associations.loc[

            associations["scope"]
            == "within_group"

        ]

        between = associations.loc[

            associations["scope"]
            == "between_groups"

        ]

        within.to_csv(

            output
            / "within_group_associations.csv",

            index=False,

        )

        between.to_csv(

            output
            / "between_group_associations.csv",

            index=False,

        )

        # ----------------------------------------------------
        # F. METHOD-SPECIFIC REPORTS
        # ----------------------------------------------------

        for association_method in [

            "spearman",

            "cramers_v",

            "correlation_ratio",

        ]:

            subset = associations.loc[

                associations["method"]
                == association_method

            ]

            subset.to_csv(

                output
                / f"{association_method}_pairs.csv",

                index=False,

            )

        # ----------------------------------------------------
        # G. MIXED ASSOCIATION MATRIX
        # ----------------------------------------------------

        matrix = pd.DataFrame(

            np.nan,

            index=FEATURES,

            columns=FEATURES,

        )

        for feature in FEATURES:

            if feature not in constant_features:

                matrix.loc[
                    feature,
                    feature,
                ] = 1.0

        for row in associations.itertuples():

            matrix.loc[

                row.feature_1,

                row.feature_2,

            ] = row.association_strength

            matrix.loc[

                row.feature_2,

                row.feature_1,

            ] = row.association_strength

        matrix.to_csv(

            output
            / "mixed_association_matrix.csv"

        )

        save_heatmap(

            matrix,

            f"Mixed Feature Associations\n"
            f"{system} - {method}",

            output
            / "mixed_association_heatmap.png",

        )

        # ----------------------------------------------------
        # H. FEATURE-TO-TARGET ASSOCIATION
        # ----------------------------------------------------

        target_records = []

        for feature in NUMERICAL:

            target_records.append({

                "feature": feature,

                "feature_type": "numerical",

                "method": "spearman",

                "score": spearman.loc[

                    feature,

                    TARGET_COLUMN,

                ],

            })

        for feature in CATEGORICAL:

            target_records.append({

                "feature": feature,

                "feature_type": "categorical",

                "method": "correlation_ratio",

                "score": correlation_ratio(

                    frame[feature],

                    frame[TARGET_COLUMN],

                ),

            })

        target_associations = pd.DataFrame(
            target_records
        )

        target_associations.to_csv(

            output
            / "feature_target_associations.csv",

            index=False,

        )

        # ----------------------------------------------------
        # I. MUTUAL INFORMATION
        # ----------------------------------------------------

        print(
            "Calculating mutual information..."
        )

        variable_features = [

            feature

            for feature in FEATURES

            if feature not in constant_features

        ]

        X = pd.DataFrame(
            index=frame.index
        )

        discrete_mask = []

        for feature in variable_features:

            if feature in CATEGORICAL:

                X[feature] = pd.factorize(

                    frame[feature],

                    sort=True,

                )[0]

                discrete_mask.append(True)

            else:

                X[feature] = frame[
                    feature
                ].astype(float)

                # Treat known discrete counts and
                # ordinal configuration features
                # as discrete for this MI estimator.

                discrete_mask.append(

                    feature in {

                        "complexity_score",

                        "db_query_count",

                        "instance_count",

                        "concurrent_users",

                        "active_connections",

                    }

                )

        y = frame[
            TARGET_COLUMN
        ].to_numpy(dtype=float)

        scores = mutual_info_regression(

            X,

            y,

            discrete_features=discrete_mask,

            n_neighbors=3,

            random_state=RANDOM_STATE,

        )

        score_lookup = dict(
            zip(variable_features, scores)
        )

        mi = pd.DataFrame([

            {

                "feature": feature,

                "feature_group": FEATURE_TO_GROUP[
                    feature
                ],

                "mutual_information": float(
                    score_lookup.get(feature, 0.0)
                ),

                "constant_feature": (
                    feature in constant_features
                ),

            }

            for feature in FEATURES

        ]).sort_values(

            "mutual_information",

            ascending=False,

        )

        mi.to_csv(

            output
            / "mutual_information.csv",

            index=False,

        )

        plt.figure(
            figsize=(11, 8)
        )

        plot_data = mi.sort_values(

            "mutual_information",

            ascending=True,

        )

        plt.barh(

            plot_data["feature"],

            plot_data["mutual_information"],

        )

        plt.xlabel(
            "Estimated mutual information (nats)"
        )

        plt.title(

            f"Feature-to-Target Mutual Information\n"
            f"{system} - {method}"

        )

        plt.tight_layout()

        plt.savefig(

            output
            / "mutual_information.png",

            dpi=300,

            bbox_inches="tight",

        )

        plt.close()

        # ----------------------------------------------------
        # J. PAYLOAD VARIATION BY ENDPOINT
        # ----------------------------------------------------

        payload_summary = (

            frame.groupby("endpoint_id")

            .agg(

                request_count=(
                    "payload_size_kb",
                    "size",
                ),

                unique_payload_sizes=(
                    "payload_size_kb",
                    "nunique",
                ),

                minimum_payload_kb=(
                    "payload_size_kb",
                    "min",
                ),

                maximum_payload_kb=(
                    "payload_size_kb",
                    "max",
                ),

            )

            .reset_index()

        )

        payload_summary.to_csv(

            output
            / "sample_payload_by_endpoint.csv",

            index=False,

        )

        # ----------------------------------------------------
        # K. SUMMARY
        # ----------------------------------------------------

        summary = {

            "system": system,

            "method": method,

            "dataset": "train",

            "sample_rows": len(frame),

            "random_state": RANDOM_STATE,

            "feature_count": len(FEATURES),

            "numerical_features": len(
                NUMERICAL
            ),

            "categorical_features": len(
                CATEGORICAL
            ),

            "constant_features": (
                constant_features
            ),

            "total_feature_pairs": len(
                associations
            ),

            "within_group_pairs": len(
                within
            ),

            "between_group_pairs": len(
                between
            ),

            "defined_association_scores": int(

                associations[
                    "association_score"
                ].notna().sum()

            ),

            "undefined_association_scores": int(

                associations[
                    "association_score"
                ].isna().sum()

            ),

            "method_counts": {

                str(key): int(value)

                for key, value in (

                    associations["method"]

                    .value_counts()

                    .items()

                )

            },

        }

        (
            output
            / "association_summary.json"
        ).write_text(

            json.dumps(

                summary,

                indent=2,

            ),

            encoding="utf-8",

        )

        print(

            json.dumps(

                summary,

                indent=2,

            )

        )

        del frame
        del X
        del y
        del associations

        gc.collect()


print("\n" + "=" * 65)

print("FEATURE ASSOCIATION ANALYSIS COMPLETED")

print("Reports saved to:")

print(OUTPUT_ROOT)

print("=" * 65)

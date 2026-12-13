# 48_analyze_revised_feature_sets.py

import argparse
import json

import numpy as np
import pandas as pd

import matplotlib

# Generate graphs without opening GUI windows
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from request_ml_training_config import (
    SYSTEMS,
    METHODS,
    MODEL_NAMES,
    REPORT_ROOT,
    get_feature_sets,
    get_training_sizes,
)

from request_training_data_loader import (
    count_rows,
)


# ==========================================================
# 1. Command-line arguments
# ==========================================================

parser = argparse.ArgumentParser(
    description="Analyse progressive ML training results"
)

parser.add_argument(
    "--system",
    choices=SYSTEMS,
)

parser.add_argument(
    "--method",
    choices=METHODS,
)

args = parser.parse_args()


selected_systems = (
    [args.system]
    if args.system
    else SYSTEMS
)

selected_methods = (
    [args.method]
    if args.method
    else METHODS
)


# ==========================================================
# 2. Configuration
# ==========================================================

FAMILIES = [
    "F1_v2",
    "F2_v2",
    "F3_v2",
    "F4_v2",
]

CONFIGURATION_NAMES = {
    ("system_a", "within_experiment"): "AW",
    ("system_a", "unseen_experiments"): "AU",
    ("system_b", "within_experiment"): "BW",
    ("system_b", "unseen_experiments"): "BU",
    ("combined_ab", "within_experiment"): "CW",
    ("combined_ab", "unseen_experiments"): "CU",
}

MODEL_LABELS = {
    "dummy": "Dummy Regressor",
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}

METRICS = {
    "mae": "MAE (ms)",
    "rmse": "RMSE (ms)",
    "r2": "R-squared",
    "training_seconds": "Training time (seconds)",
}

ANALYSIS_ROOT = (
    REPORT_ROOT
    / "learning_curve_analysis"
)

ANALYSIS_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)

all_results = []

all_completeness = []

all_family_improvements = []

all_size_comparisons = []


# ==========================================================
# 3. Helper functions
# ==========================================================

def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def save_figure(path):

    plt.tight_layout()

    plt.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close()


def format_size(size, total_rows):

    if size == total_rows:

        return f"Full\n({size:,})"

    return f"{size / 1000:g}k"


def percentage_improvement(old_value, new_value):

    if old_value == 0:

        return None

    return (
        (old_value - new_value)
        / old_value
        * 100
    )


# ==========================================================
# 4. Verify result columns and values
# ==========================================================

def validate_results(
    frame,
    system,
    method,
    total_train,
    total_validation,
):

    required_columns = {
        "system",
        "method",
        "feature_set",
        "model_name",
        "training_rows",
        "full_training_rows",
        "training_mode",
        "feature_count",
        "evaluation_rows",
        "validation_mode",
        "mae",
        "rmse",
        "r2",
        "training_seconds",
        "sampling_seed",
    }

    missing_columns = (
        required_columns
        - set(frame.columns)
    )

    if missing_columns:

        raise ValueError(
            f"{system}/{method}: "
            f"Missing columns: {missing_columns}"
        )

    if frame.empty:

        raise ValueError(
            f"{system}/{method}: Empty results file"
        )

    numeric_columns = [
        "training_rows",
        "full_training_rows",
        "feature_count",
        "evaluation_rows",
        "mae",
        "rmse",
        "r2",
        "training_seconds",
        "sampling_seed",
    ]

    for column in numeric_columns:

        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise",
        )

    # Verify numeric values

    if not np.isfinite(
        frame[numeric_columns].to_numpy(
            dtype=np.float64
        )
    ).all():

        raise ValueError(
            f"{system}/{method}: "
            "Missing or non-finite numeric results"
        )

    integer_columns = [
        "training_rows",
        "full_training_rows",
        "feature_count",
        "evaluation_rows",
        "sampling_seed",
    ]

    for column in integer_columns:

        if not (
            frame[column] % 1 == 0
        ).all():

            raise ValueError(
                f"Non-integer values in {column}"
            )

    # Verify configuration identity

    if not (frame["system"] == system).all():

        raise ValueError(
            "Incorrect system in results"
        )

    if not (frame["method"] == method).all():

        raise ValueError(
            "Incorrect methodology in results"
        )

    # Verify training sizes

    expected_sizes = get_training_sizes(
        total_train
    )

    if not frame["training_rows"].isin(
        expected_sizes
    ).all():

        raise ValueError(
            "Unexpected training dataset size"
        )

    if not (
        frame["full_training_rows"] == total_train
    ).all():

        raise ValueError(
            "Incorrect full training row count"
        )

    # Verify full-data labels

    full_rows = (
        frame["training_rows"] == total_train
    )

    full_labels = (
        frame["training_mode"].astype(str) == "full"
    )

    if not (full_rows == full_labels).all():

        raise ValueError(
            "Incorrect full-training labels"
        )

    # Verify complete validation

    if not (
        frame["evaluation_rows"] == total_validation
    ).all():

        raise ValueError(
            "Validation row count mismatch"
        )

    if not (
        frame["validation_mode"] == "full"
    ).all():

        raise ValueError(
            "Some models did not use full validation"
        )

    # Verify sampling consistency

    if frame["sampling_seed"].nunique() != 1:

        raise ValueError(
            "Multiple sampling seeds detected"
        )

    # Verify feature families

    feature_sets = get_feature_sets(system)

    if not frame["feature_set"].isin(
        feature_sets.keys()
    ).all():

        raise ValueError(
            "Unknown feature family"
        )

    for family, features in feature_sets.items():

        family_rows = frame[
            frame["feature_set"] == family
        ]

        if not (
            family_rows["feature_count"]
            == len(features)
        ).all():

            raise ValueError(
                f"Incorrect feature count: {family}"
            )

    # Verify algorithms

    if not frame["model_name"].isin(
        MODEL_NAMES
    ).all():

        raise ValueError(
            "Unknown ML algorithm"
        )

    # Verify duplicate results

    duplicate_columns = [
        "training_rows",
        "feature_set",
        "model_name",
    ]

    if frame.duplicated(
        duplicate_columns
    ).any():

        raise ValueError(
            "Duplicate model results detected"
        )

    # Verify metric ranges

    if (frame["mae"] < 0).any():

        raise ValueError("Negative MAE detected")

    if (frame["rmse"] < 0).any():

        raise ValueError("Negative RMSE detected")

    if (frame["r2"] > 1.000001).any():

        raise ValueError("Invalid R-squared detected")

    if (
        frame["rmse"] + 1e-8
        < frame["mae"]
    ).any():

        raise ValueError(
            "RMSE is unexpectedly smaller than MAE"
        )

    if (frame["training_seconds"] < 0).any():

        raise ValueError(
            "Negative training duration detected"
        )

    return frame


# ==========================================================
# 5. Verify training completeness
# ==========================================================

def check_training_completeness(
    frame,
    system,
    method,
    total_train,
):

    expected_sizes = get_training_sizes(
        total_train
    )

    observed = set(
        zip(
            frame["training_rows"],
            frame["feature_set"],
            frame["model_name"],
        )
    )

    results = []

    for size in expected_sizes:

        for family in get_feature_sets(system):

            for model in MODEL_NAMES:

                completed = (
                    size,
                    family,
                    model,
                ) in observed

                results.append({
                    "system": system,
                    "method": method,
                    "training_rows": size,
                    "training_mode": (
                        "full"
                        if size == total_train
                        else str(size)
                    ),
                    "feature_set": family,
                    "model_name": model,
                    "status": (
                        "completed"
                        if completed
                        else "missing"
                    ),
                })

    return pd.DataFrame(results)


# ==========================================================
# 6. Learning curves by feature family
# ==========================================================

def plot_family_learning_curves(
    frame,
    output_dir,
    configuration,
    total_train,
):

    graph_dir = (
        output_dir
        / "learning_curves"
    )

    graph_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for family in FAMILIES:

        family_data = frame[
            frame["feature_set"] == family
        ]

        if family_data.empty:

            continue

        sizes = sorted(
            family_data[
                "training_rows"
            ].unique()
        )

        for metric, ylabel in METRICS.items():

            plt.figure(
                figsize=(11, 6)
            )

            for model_name in MODEL_NAMES:

                model_data = family_data[
                    family_data["model_name"]
                    == model_name
                ].sort_values(
                    "training_rows"
                )

                if model_data.empty:

                    continue

                plt.plot(
                    model_data["training_rows"],
                    model_data[metric],
                    marker="o",
                    linewidth=2,
                    label=MODEL_LABELS.get(
                        model_name,
                        model_name,
                    ),
                )

            plt.xticks(
                sizes,
                [
                    format_size(
                        size,
                        total_train,
                    )
                    for size in sizes
                ],
                rotation=25,
            )

            plt.xlabel(
                "Training dataset size"
            )

            plt.ylabel(ylabel)

            plt.title(
                f"{configuration} | "
                f"{family} | "
                f"{ylabel}"
            )

            plt.legend()

            plt.grid(
                alpha=0.3
            )

            save_figure(
                graph_dir
                / f"{family}_{metric}.png"
            )


# ==========================================================
# 7. Compare feature families for each algorithm
# ==========================================================

def plot_model_feature_comparison(
    frame,
    output_dir,
    configuration,
    total_train,
):

    graph_dir = (
        output_dir
        / "feature_family_comparison"
    )

    graph_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for model_name in MODEL_NAMES:

        model_data = frame[
            frame["model_name"] == model_name
        ]

        if model_data.empty:

            continue

        sizes = sorted(
            model_data[
                "training_rows"
            ].unique()
        )

        for metric in [
            "mae",
            "rmse",
            "r2",
        ]:

            plt.figure(
                figsize=(11, 6)
            )

            for family in FAMILIES:

                family_data = model_data[
                    model_data["feature_set"]
                    == family
                ].sort_values(
                    "training_rows"
                )

                if family_data.empty:

                    continue

                plt.plot(
                    family_data["training_rows"],
                    family_data[metric],
                    marker="o",
                    linewidth=2,
                    label=family,
                )

            plt.xticks(
                sizes,
                [
                    format_size(
                        size,
                        total_train,
                    )
                    for size in sizes
                ],
                rotation=25,
            )

            plt.xlabel(
                "Training dataset size"
            )

            plt.ylabel(
                METRICS[metric]
            )

            plt.title(
                f"{configuration} | "
                f"{MODEL_LABELS[model_name]} | "
                "Feature family comparison"
            )

            plt.legend()

            plt.grid(alpha=0.3)

            save_figure(
                graph_dir
                / f"{model_name}_{metric}.png"
            )


# ==========================================================
# 8. Model rankings at each training level
# ==========================================================

def calculate_model_rankings(frame):

    rankings = frame.copy()

    # Compare algorithms within the same feature family

    groups = [
        "training_rows",
        "feature_set",
    ]

    rankings["mae_rank"] = (
        rankings.groupby(groups)["mae"]
        .rank(
            method="min",
            ascending=True,
        )
    )

    rankings["rmse_rank"] = (
        rankings.groupby(groups)["rmse"]
        .rank(
            method="min",
            ascending=True,
        )
    )

    rankings["r2_rank"] = (
        rankings.groupby(groups)["r2"]
        .rank(
            method="min",
            ascending=False,
        )
    )

    # Compare all algorithms and feature families
    # at the same training size

    rankings["overall_mae_rank"] = (
        rankings.groupby(
            "training_rows"
        )["mae"]
        .rank(
            method="min",
            ascending=True,
        )
    )

    return rankings.sort_values([
        "training_rows",
        "overall_mae_rank",
        "rmse",
    ])


# ==========================================================
# 9. Feature-family improvement analysis
# ==========================================================

def calculate_family_improvements(frame):

    results = []

    transitions = [
        ("F1_v2", "F2_v2"),
        ("F2_v2", "F3_v2"),
        ("F3_v2", "F4_v2"),
        ("F1_v2", "F3_v2"),
        ("F1_v2", "F4_v2"),
    ]

    for (
        size,
        model_name,
    ), group in frame.groupby([
        "training_rows",
        "model_name",
    ]):

        indexed = group.set_index(
            "feature_set"
        )

        for old_family, new_family in transitions:

            if (
                old_family not in indexed.index
                or new_family not in indexed.index
            ):

                continue

            old = indexed.loc[old_family]

            new = indexed.loc[new_family]

            results.append({
                "system": old["system"],
                "method": old["method"],
                "training_rows": int(size),
                "model_name": model_name,
                "from_family": old_family,
                "to_family": new_family,
                "old_mae": old["mae"],
                "new_mae": new["mae"],
                "mae_improvement_ms": (
                    old["mae"]
                    - new["mae"]
                ),
                "mae_improvement_pct": (
                    percentage_improvement(
                        old["mae"],
                        new["mae"],
                    )
                ),
                "old_rmse": old["rmse"],
                "new_rmse": new["rmse"],
                "rmse_improvement_pct": (
                    percentage_improvement(
                        old["rmse"],
                        new["rmse"],
                    )
                ),
                "old_r2": old["r2"],
                "new_r2": new["r2"],
                "r2_change": (
                    new["r2"]
                    - old["r2"]
                ),
            })

    return pd.DataFrame(results)


# ==========================================================
# 10. Training-size performance analysis
# ==========================================================

def calculate_training_size_comparison(
    frame,
    total_train,
):

    results = []

    for (
        family,
        model_name,
    ), group in frame.groupby([
        "feature_set",
        "model_name",
    ]):

        group = group.sort_values(
            "training_rows"
        )

        previous = None

        for _, current in group.iterrows():

            if previous is not None:

                results.append({
                    "system": current["system"],
                    "method": current["method"],
                    "feature_set": family,
                    "model_name": model_name,
                    "previous_training_rows": int(
                        previous["training_rows"]
                    ),
                    "current_training_rows": int(
                        current["training_rows"]
                    ),
                    "newly_added_rows": int(
                        current["training_rows"]
                        - previous["training_rows"]
                    ),
                    "previous_mae": previous["mae"],
                    "current_mae": current["mae"],
                    "mae_improvement_pct": (
                        percentage_improvement(
                            previous["mae"],
                            current["mae"],
                        )
                    ),
                    "previous_rmse": previous["rmse"],
                    "current_rmse": current["rmse"],
                    "rmse_improvement_pct": (
                        percentage_improvement(
                            previous["rmse"],
                            current["rmse"],
                        )
                    ),
                    "previous_r2": previous["r2"],
                    "current_r2": current["r2"],
                    "r2_change": (
                        current["r2"]
                        - previous["r2"]
                    ),
                    "previous_training_seconds": (
                        previous["training_seconds"]
                    ),
                    "current_training_seconds": (
                        current["training_seconds"]
                    ),
                    "full_training_reached": bool(
                        current["training_rows"]
                        == total_train
                    ),
                })

            previous = current

    return pd.DataFrame(results)


# ==========================================================
# 11. Best observed size for every model and feature family
# ==========================================================

def calculate_best_observed_sizes(
    frame,
    total_train,
):

    results = []

    for (
        family,
        model_name,
    ), group in frame.groupby([
        "feature_set",
        "model_name",
    ]):

        best = group.sort_values([
            "mae",
            "rmse",
            "training_rows",
        ]).iloc[0]

        full = group[
            group["training_rows"] == total_train
        ]

        full_mae = None

        full_rmse = None

        full_r2 = None

        if not full.empty:

            full_row = full.iloc[0]

            full_mae = float(
                full_row["mae"]
            )

            full_rmse = float(
                full_row["rmse"]
            )

            full_r2 = float(
                full_row["r2"]
            )

        results.append({
            "system": best["system"],
            "method": best["method"],
            "feature_set": family,
            "model_name": model_name,
            "best_observed_training_rows": int(
                best["training_rows"]
            ),
            "best_observed_mae": best["mae"],
            "best_observed_rmse": best["rmse"],
            "best_observed_r2": best["r2"],
            "full_data_available": not full.empty,
            "full_data_mae": full_mae,
            "full_data_rmse": full_rmse,
            "full_data_r2": full_r2,
            "full_data_mae_minus_best_mae": (
                full_mae - best["mae"]
                if full_mae is not None
                else None
            ),
            "final_selection": False,
        })

    return pd.DataFrame(results)


# ==========================================================
# 12. Full-data comparison graphs
# ==========================================================

def plot_full_data_comparison(
    frame,
    output_dir,
    configuration,
):

    full_data = frame[
        frame["training_mode"].astype(str)
        == "full"
    ]

    if full_data.empty:

        print(
            "Full-data graphs skipped: "
            "No full-data results"
        )

        return

    graph_dir = (
        output_dir
        / "full_data_comparison"
    )

    graph_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for metric, ylabel in METRICS.items():

        pivot = full_data.pivot(
            index="feature_set",
            columns="model_name",
            values=metric,
        )

        pivot = pivot.reindex(
            index=FAMILIES,
            columns=MODEL_NAMES,
        )

        pivot = pivot.dropna(
            axis=0,
            how="all",
        ).dropna(
            axis=1,
            how="all",
        )

        if pivot.empty:

            continue

        pivot = pivot.rename(
            columns=MODEL_LABELS
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(12, 6),
            width=0.8,
        )

        ax.set_xlabel(
            "Feature family"
        )

        ax.set_ylabel(ylabel)

        ax.set_title(
            f"{configuration} | "
            f"Full-data {ylabel} comparison"
        )

        ax.tick_params(
            axis="x",
            rotation=0,
        )

        ax.grid(
            axis="y",
            alpha=0.3,
        )

        save_figure(
            graph_dir
            / f"full_data_{metric}.png"
        )


# ==========================================================
# 13. Main analysis
# ==========================================================

for system in selected_systems:

    for method in selected_methods:

        configuration = (
            CONFIGURATION_NAMES[
                (system, method)
            ]
        )

        print("\n" + "=" * 70)

        print(
            "Configuration:",
            configuration,
        )

        print("System:", system)

        print("Method:", method)

        source_path = (
            REPORT_ROOT
            / "progressive_training"
            / system
            / method
            / "learning_curve_results.csv"
        )

        output_dir = (
            ANALYSIS_ROOT
            / system
            / method
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        total_train = count_rows(
            system,
            method,
            "train",
        )

        total_validation = count_rows(
            system,
            method,
            "validation",
        )

        # Handle configurations that have not been trained

        if not source_path.exists():

            print(
                "Training results not found:",
                source_path,
            )

            empty_frame = pd.DataFrame(
                columns=[
                    "training_rows",
                    "feature_set",
                    "model_name",
                ]
            )

            completeness = (
                check_training_completeness(
                    empty_frame,
                    system,
                    method,
                    total_train,
                )
            )

            completeness.to_csv(
                output_dir
                / "training_completeness.csv",
                index=False,
            )

            all_completeness.append(
                completeness
            )

            save_json(
                output_dir
                / "analysis_summary.json",
                {
                    "configuration": configuration,
                    "status": "not_started",
                    "expected_runs": len(
                        completeness
                    ),
                    "completed_runs": 0,
                    "missing_runs": len(
                        completeness
                    ),
                    "final_selection": False,
                },
            )

            continue

        # Load saved progressive training results

        frame = pd.read_csv(
            source_path
        )

        frame = validate_results(
            frame,
            system,
            method,
            total_train,
            total_validation,
        )

        frame["configuration"] = (
            configuration
        )

        frame["training_coverage_pct"] = (
            frame["training_rows"]
            / total_train
            * 100
        )

        all_results.append(frame)

        # --------------------------------------------------
        # A. Training completeness
        # --------------------------------------------------

        completeness = (
            check_training_completeness(
                frame,
                system,
                method,
                total_train,
            )
        )

        completeness.to_csv(
            output_dir
            / "training_completeness.csv",
            index=False,
        )

        all_completeness.append(
            completeness
        )

        expected_runs = len(
            completeness
        )

        completed_runs = int(
            (
                completeness["status"]
                == "completed"
            ).sum()
        )

        missing_runs = (
            expected_runs
            - completed_runs
        )

        print(
            f"Completed runs: "
            f"{completed_runs}/{expected_runs}"
        )

        print(
            f"Missing runs: {missing_runs}"
        )

        # --------------------------------------------------
        # B. Learning curve graphs
        # --------------------------------------------------

        plot_family_learning_curves(
            frame,
            output_dir,
            configuration,
            total_train,
        )

        # --------------------------------------------------
        # C. Feature-family comparison graphs
        # --------------------------------------------------

        plot_model_feature_comparison(
            frame,
            output_dir,
            configuration,
            total_train,
        )

        # --------------------------------------------------
        # D. Model rankings
        # --------------------------------------------------

        rankings = calculate_model_rankings(
            frame
        )

        rankings.to_csv(
            output_dir
            / "model_rankings_by_size.csv",
            index=False,
        )

        # Best observed model at each training level

        best_per_size = (
            frame.sort_values([
                "training_rows",
                "mae",
                "rmse",
            ])
            .groupby(
                "training_rows",
                as_index=False,
            )
            .head(1)
        )

        best_per_size.to_csv(
            output_dir
            / "best_model_per_training_size.csv",
            index=False,
        )

        # Best algorithm per feature family and size

        best_per_family = (
            frame.sort_values([
                "training_rows",
                "feature_set",
                "mae",
                "rmse",
            ])
            .groupby([
                "training_rows",
                "feature_set",
            ])
            .head(1)
        )

        best_per_family.to_csv(
            output_dir
            / "best_model_per_feature_family.csv",
            index=False,
        )

        # --------------------------------------------------
        # E. Feature-family improvements
        # --------------------------------------------------

        improvements = (
            calculate_family_improvements(
                frame
            )
        )

        improvements.to_csv(
            output_dir
            / "feature_family_improvements.csv",
            index=False,
        )

        if not improvements.empty:

            all_family_improvements.append(
                improvements
            )

        # --------------------------------------------------
        # F. Training-size comparisons
        # --------------------------------------------------

        size_comparison = (
            calculate_training_size_comparison(
                frame,
                total_train,
            )
        )

        size_comparison.to_csv(
            output_dir
            / "training_size_comparison.csv",
            index=False,
        )

        if not size_comparison.empty:

            all_size_comparisons.append(
                size_comparison
            )

        # --------------------------------------------------
        # G. Best observed training size
        # --------------------------------------------------

        best_sizes = (
            calculate_best_observed_sizes(
                frame,
                total_train,
            )
        )

        best_sizes.to_csv(
            output_dir
            / "best_observed_training_sizes.csv",
            index=False,
        )

        # --------------------------------------------------
        # H. Full-data model comparison
        # --------------------------------------------------

        full_results = frame[
            frame["training_mode"].astype(str)
            == "full"
        ].copy()

        full_results = full_results.sort_values([
            "mae",
            "rmse",
        ])

        full_results.to_csv(
            output_dir
            / "full_data_comparison.csv",
            index=False,
        )

        plot_full_data_comparison(
            frame,
            output_dir,
            configuration,
        )

        # --------------------------------------------------
        # I. Analysis summary
        # --------------------------------------------------

        full_completed = len(
            full_results
        )

        full_expected = (
            len(get_feature_sets(system))
            * len(MODEL_NAMES)
        )

        summary = {
            "configuration": configuration,
            "system": system,
            "method": method,
            "full_training_rows": total_train,
            "full_validation_rows": total_validation,
            "expected_training_sizes": (
                get_training_sizes(
                    total_train
                )
            ),
            "observed_training_sizes": [
                int(size)
                for size in sorted(
                    frame["training_rows"].unique()
                )
            ],
            "expected_runs": expected_runs,
            "completed_runs": completed_runs,
            "missing_runs": missing_runs,
            "full_data_expected_runs": full_expected,
            "full_data_completed_runs": full_completed,
            "full_data_comparison_complete": (
                full_completed == full_expected
            ),
            "all_training_complete": (
                missing_runs == 0
            ),
            "final_selection": False,
        }

        if not full_results.empty:

            best_full = full_results.iloc[0]

            summary["best_observed_full_data_model"] = {
                "feature_set": best_full["feature_set"],
                "model_name": best_full["model_name"],
                "mae": float(best_full["mae"]),
                "rmse": float(best_full["rmse"]),
                "r2": float(best_full["r2"]),
            }

        else:

            summary[
                "best_observed_full_data_model"
            ] = None

        save_json(
            output_dir
            / "analysis_summary.json",
            summary,
        )

        # --------------------------------------------------
        # J. Display results in terminal
        # --------------------------------------------------

        print(
            "\nBest observed model "
            "at each training size:"
        )

        print(
            best_per_size[[
                "training_rows",
                "feature_set",
                "model_name",
                "mae",
                "rmse",
                "r2",
            ]].to_string(
                index=False
            )
        )

        if not full_results.empty:

            print(
                "\nFull-data model comparison:"
            )

            print(
                full_results[[
                    "feature_set",
                    "model_name",
                    "mae",
                    "rmse",
                    "r2",
                ]].to_string(
                    index=False
                )
            )

        if missing_runs > 0:

            print(
                "\nWARNING: "
                "Progressive training is incomplete."
            )

        print(
            "\nAnalysis saved to:",
            output_dir,
        )


# ==========================================================
# 14. Consolidate all selected configurations
# ==========================================================

# Use a separate folder for filtered executions so that
# partial runs do not overwrite the all-system reports.

scope_name = (
    f"{args.system or 'all_systems'}"
    f"__{args.method or 'all_methods'}"
)

aggregate_dir = (
    ANALYSIS_ROOT
    / "aggregate"
    / scope_name
)

aggregate_dir.mkdir(
    parents=True,
    exist_ok=True,
)


if all_results:

    combined_results = pd.concat(
        all_results,
        ignore_index=True,
    )

    combined_results.to_csv(
        aggregate_dir
        / "all_progressive_training_results.csv",
        index=False,
    )

    # Full-data results across configurations

    combined_full = combined_results[
        combined_results["training_mode"].astype(str)
        == "full"
    ].copy()

    combined_full = combined_full.sort_values([
        "configuration",
        "mae",
        "rmse",
    ])

    combined_full.to_csv(
        aggregate_dir
        / "all_full_data_results.csv",
        index=False,
    )

    # Best observed full-data model per configuration
    # This is descriptive, not final model selection.

    best_full_per_configuration = (
        combined_full.groupby(
            "configuration",
            as_index=False,
        )
        .head(1)
    )

    best_full_per_configuration.to_csv(
        aggregate_dir
        / "best_full_model_per_configuration.csv",
        index=False,
    )


if all_completeness:

    combined_completeness = pd.concat(
        all_completeness,
        ignore_index=True,
    )

    combined_completeness.to_csv(
        aggregate_dir
        / "all_training_completeness.csv",
        index=False,
    )

    completeness_summary = (
        combined_completeness
        .groupby([
            "system",
            "method",
            "status",
        ])
        .size()
        .unstack(
            fill_value=0
        )
        .reset_index()
    )

    for column in [
        "completed",
        "missing",
    ]:

        if column not in completeness_summary:

            completeness_summary[column] = 0

    completeness_summary["expected"] = (
        completeness_summary["completed"]
        + completeness_summary["missing"]
    )

    completeness_summary["completion_pct"] = (
        completeness_summary["completed"]
        / completeness_summary["expected"]
        * 100
    )

    completeness_summary.to_csv(
        aggregate_dir
        / "training_completion_summary.csv",
        index=False,
    )

    print("\n" + "=" * 70)

    print(
        "OVERALL TRAINING COMPLETENESS"
    )

    print(
        completeness_summary.to_string(
            index=False
        )
    )


if all_family_improvements:

    pd.concat(
        all_family_improvements,
        ignore_index=True,
    ).to_csv(
        aggregate_dir
        / "all_feature_family_improvements.csv",
        index=False,
    )


if all_size_comparisons:

    pd.concat(
        all_size_comparisons,
        ignore_index=True,
    ).to_csv(
        aggregate_dir
        / "all_training_size_comparisons.csv",
        index=False,
    )


print("\n" + "=" * 70)

print(
    "LEARNING CURVE ANALYSIS COMPLETED"
)

print(
    "Aggregate reports:",
    aggregate_dir,
)

print(
    "Note: Analysis completion does not mean "
    "all training runs are complete."
)

print(
    "No final model selection has been performed."
)
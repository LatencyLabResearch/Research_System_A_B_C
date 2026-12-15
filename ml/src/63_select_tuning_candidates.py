
import ast
import json
import math
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from request_ml_training_config import (
    TARGET_COLUMN,
    SAMPLING_SEED,
    get_feature_sets,
)


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

ML_ROOT = Path(__file__).resolve().parents[1]

OPT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_optimization"
)

PROG_REPORT_ROOT = (
    ML_ROOT
    / "reports"
    / "ml"
    / "request_level_progressive"
    / "progressive_training"
)

PROG_MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level_progressive"
    / "progressive_training"
)

OPT_MODEL_ROOT = (
    ML_ROOT
    / "models"
    / "request_level_optimization"
)

CONF_ROOT = (
    OPT_ROOT
    / "feature_confirmation"
    / "400000"
)

JOINT_ROOT = (
    OPT_ROOT
    / "joint_feature_ablation"
    / "400000"
)

FULL_ROOT = (
    OPT_ROOT
    / "full_data_confirmation"
)

OUTPUT_ROOT = (
    OPT_ROOT
    / "tuning_selection"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

SYSTEMS = [
    "system_a",
    "system_b",
    "combined_ab",
]

METHODS = [
    "within_experiment",
    "unseen_experiments",
]

FAMILIES = [
    "F2_v2",
    "F3_v2",
]

ALGORITHMS = [
    "random_forest",
    "xgboost",
]

EXPECTED_TRAIN = {
    "AW": 652252,
    "AU": 935688,
    "BW": 640396,
    "BU": 1001609,
    "CW": 1292648,
    "CU": 1937297,
}

EXPECTED_VALIDATION = {
    "AW": 330399,
    "AU": 161744,
    "BW": 374876,
    "BU": 183629,
    "CW": 705275,
    "CU": 345373,
}

EXPECTED_PROGRESSIVE = {
    "AW": 80,
    "AU": 96,
    "BW": 80,
    "BU": 96,
    "CW": 96,
    "CU": 96,
}

NEAR_TIE_MAE_PCT = 0.1

GROUP_COLUMNS = [
    "system",
    "method",
    "model_name",
]

IDENTITY_COLUMNS = [
    "system",
    "method",
    "feature_set",
    "model_name",
    "variant",
    "training_rows",
]

INPUT_SIGNATURE = {}


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            digest.update(block)

    return digest.hexdigest()


def read_json(path):

    require(
        path.is_file(),
        f"Missing JSON file: {path}",
    )

    INPUT_SIGNATURE[
        path.relative_to(ML_ROOT).as_posix()
    ] = sha256_file(path)

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def read_csv(path):

    require(
        path.is_file(),
        f"Missing CSV file: {path}",
    )

    INPUT_SIGNATURE[
        path.relative_to(ML_ROOT).as_posix()
    ] = sha256_file(path)

    return pd.read_csv(path)


def as_bool(value):

    text = str(value).strip().lower()

    require(
        text in {"true", "false"},
        f"Invalid Boolean value: {value}",
    )

    return text == "true"


# ------------------------------------------------------------
# CORRECTED FEATURE PARSING FUNCTION
# Supports JSON and Python list serialization.
# ------------------------------------------------------------

def parse_features(value):

    if isinstance(value, str):

        original_value = value

        value = value.strip()

        require(
            bool(value),
            "Empty feature list string",
        )

        try:

            # First attempt:
            # Standard JSON array format.

            value = json.loads(value)

        except json.JSONDecodeError:

            try:

                # Second attempt:
                # Python list string format.

                value = ast.literal_eval(value)

            except (ValueError, SyntaxError) as error:

                raise ValueError(
                    "Unable to parse feature list: "
                    f"{original_value!r}"
                ) from error

    require(
        isinstance(value, list),
        "Invalid feature list type: "
        f"{type(value).__name__}",
    )

    require(
        len(value) > 0,
        "Feature list is empty",
    )

    require(
        all(
            isinstance(feature, str)
            and bool(feature.strip())

            for feature in value
        ),
        f"Invalid feature names: {value!r}",
    )

    require(
        len(value) == len(set(value)),
        f"Duplicate features detected: {value!r}",
    )

    return value


def configuration(system, method):

    return {
        "system_a": "A",
        "system_b": "B",
        "combined_ab": "C",
    }[system] + {
        "within_experiment": "W",
        "unseen_experiments": "U",
    }[method]


def normalize_relative_path(value):

    path = Path(
        str(value).replace("\\", "/")
    )

    require(
        not path.is_absolute(),
        f"Expected relative model path: {value}",
    )

    resolved = (
        ML_ROOT / path
    ).resolve()

    require(
        resolved.is_relative_to(ML_ROOT),
        f"Model path outside ML directory: {value}",
    )

    return resolved


def write_csv(path, frame):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(".csv.tmp")

    frame.to_csv(
        temporary,
        index=False,
    )

    temporary.replace(path)


def write_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = path.with_suffix(".json.tmp")

    temporary.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(path)


# ============================================================
# 4. VERIFY COMPLETED STAGES
# ============================================================

print("=" * 75)

print("GLOBAL TUNING CANDIDATE SELECTION")

print("=" * 75)

print("\nVerifying previous optimization stages...")

confirmation_summary = read_json(
    CONF_ROOT / "confirmation_summary.json"
)

joint_summary = read_json(
    JOINT_ROOT / "joint_ablation_summary.json"
)

full_summary = read_json(
    FULL_ROOT / "full_data_confirmation_summary.json"
)


# ------------------------------------------------------------
# Verify 100K and 400K confirmation
# ------------------------------------------------------------

require(
    confirmation_summary["exact_shortlist_match"]
    is True,
    "400K confirmation is incomplete",
)

require(
    confirmation_summary["verified_100k_results"]
    == 412,
    "Incorrect 100K result count",
)

require(
    confirmation_summary["verified_400k_results"]
    == 70,
    "Incorrect 400K result count",
)

print("100K and 400K confirmation verified.")


# ------------------------------------------------------------
# Verify joint feature ablation
# ------------------------------------------------------------

require(
    joint_summary["all_joint_runs_complete"]
    is True,
    "Joint ablation is incomplete",
)

require(
    joint_summary["completed_models"] == 10,
    "Incorrect joint model count",
)

require(
    joint_summary["eligible_joint_models"] == 9,
    "Incorrect eligible joint count",
)

print("Joint feature ablation verified.")


# ------------------------------------------------------------
# Verify full-data confirmation
# ------------------------------------------------------------

require(
    full_summary["all_full_data_runs_complete"]
    is True,
    "Full-data confirmation is incomplete",
)

require(
    full_summary["completed_total_candidates"]
    == 43,
    "Expected 43 full-data candidates",
)

require(
    full_summary["verified_references"] == 24,
    "Expected 24 references",
)

require(
    full_summary["completed_new_models"] == 19,
    "Expected 19 reduced models",
)

require(
    full_summary["eligible_reduced_models"] == 17,
    "Expected 17 eligible reduced models",
)

print("Full-data confirmation verified.")


# ------------------------------------------------------------
# Verify test-data isolation
# ------------------------------------------------------------

for summary in [
    confirmation_summary,
    joint_summary,
    full_summary,
]:

    require(
        summary["test_data_used"] is False,
        "Unexpected test data usage",
    )

require(
    SAMPLING_SEED == 42,
    "Unexpected sampling seed",
)

print("Test-data isolation verified.")

print("Sampling seed verified.")


# ============================================================
# 5. BUILD COMMON CANDIDATE FORMAT
# ============================================================

records = []


def add_candidate(
    row,
    features,
    variant,
    training_rows,
    training_mode,
    metrics,
    source_stage,
    model_path,
):

    system = row["system"]

    method = row["method"]

    family = row["feature_set"]

    algorithm = row["model_name"]

    config = configuration(
        system,
        method,
    )

    context = (
        f"{config} | "
        f"{family} | "
        f"{algorithm} | "
        f"{variant} | "
        f"{training_rows} | "
        f"{source_stage}"
    )

    require(
        family in FAMILIES,
        f"Unsupported feature family: {context}",
    )

    require(
        algorithm in ALGORITHMS,
        f"Unsupported algorithm: {context}",
    )

    # --------------------------------------------------------
    # Parse feature lists safely.
    # --------------------------------------------------------

    try:

        features = parse_features(features)

    except ValueError as error:

        raise ValueError(
            f"Feature parsing failed for: {context}\n"
            f"Raw feature value: {features!r}"
        ) from error

    base_features = list(
        get_feature_sets(system)[family]
    )

    require(
        set(features).issubset(base_features),
        f"Unexpected feature: {context}",
    )

    require(
        features == [
            feature

            for feature in base_features

            if feature in features
        ],
        f"Feature ordering mismatch: {context}",
    )

    require(
        TARGET_COLUMN not in features,
        f"Target leakage detected: {context}",
    )

    # --------------------------------------------------------
    # Protect important runtime features.
    # --------------------------------------------------------

    require(
        "active_connections" in features,
        f"Protected connection feature removed: {context}",
    )

    require(
        bool(
            set(features)
            & {
                "cpu_utilization_pct",
                "rolling_avg_cpu_5s",
            }
        ),
        f"All CPU features removed: {context}",
    )

    if (
        family == "F3_v2"
        and method == "unseen_experiments"
    ):

        require(
            bool(
                set(features)
                & {
                    "rolling_avg_latency_5s",
                    "p95_latency_5s",
                    "p99_latency_5s",
                }
            ),
            f"All historical features removed: {context}",
        )

    # --------------------------------------------------------
    # Verify training dataset size.
    # --------------------------------------------------------

    training_rows = int(training_rows)

    training_mode = str(
        training_mode
    ).lower()

    require(
        0 < training_rows
        <= EXPECTED_TRAIN[config],
        f"Invalid training row count: {context}",
    )

    if training_mode == "full":

        require(
            training_rows == EXPECTED_TRAIN[config],
            f"Full training count mismatch: {context}",
        )

    else:

        require(
            int(training_mode) == training_rows,
            f"Sample training count mismatch: {context}",
        )

    # --------------------------------------------------------
    # Verify validation dataset size.
    # --------------------------------------------------------

    require(
        int(metrics["evaluation_rows"])
        == EXPECTED_VALIDATION[config],
        f"Validation row count mismatch: {context}",
    )

    # --------------------------------------------------------
    # Verify evaluation metrics.
    # --------------------------------------------------------

    for metric in [
        "mae",
        "rmse",
        "r2",
        "high_latency_mae",
    ]:

        value = float(metrics[metric])

        require(
            math.isfinite(value),
            f"Non-finite metric {metric}: {context}",
        )

        if metric != "r2":

            require(
                value >= 0,
                f"Negative error metric {metric}: {context}",
            )

    # --------------------------------------------------------
    # Verify model and metadata files.
    # --------------------------------------------------------

    model_path = model_path.resolve()

    require(
        model_path.is_relative_to(ML_ROOT),
        f"Unexpected model path: {model_path}",
    )

    require(
        model_path.is_file(),
        f"Missing model: {model_path}",
    )

    require(
        model_path.stat().st_size > 0,
        f"Empty model: {model_path}",
    )

    metadata_path = (
        model_path.parent / "metadata.json"
    )

    require(
        metadata_path.is_file(),
        f"Missing metadata: {metadata_path}",
    )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    # --------------------------------------------------------
    # Verify model identity.
    # --------------------------------------------------------

    for column in [
        "system",
        "method",
        "feature_set",
        "model_name",
    ]:

        require(
            metadata[column] == row[column],
            f"Model metadata mismatch "
            f"{column}: {context}",
        )

    # Use the corrected parser for metadata as well.

    metadata_features = parse_features(
        metadata["features"]
    )

    require(
        metadata_features == features,
        f"Model feature mismatch: {context}",
    )

    require(
        int(metadata["training_rows"])
        == training_rows,
        f"Model training count mismatch: {context}",
    )

    require(
        int(metadata["evaluation_rows"])
        == int(metrics["evaluation_rows"]),
        f"Model validation count mismatch: {context}",
    )

    require(
        metadata["sampling_seed"]
        == SAMPLING_SEED,
        f"Model sampling seed mismatch: {context}",
    )

    require(
        metadata["validation_mode"] == "full",
        f"Unexpected validation mode: {context}",
    )

    require(
        metadata.get("test_data_used", False)
        is False,
        f"Unexpected test data usage: {context}",
    )

    if "variant" in metadata:

        require(
            metadata["variant"] == variant,
            f"Model variant mismatch: {context}",
        )

    if "joint_variant" in metadata:

        require(
            metadata["joint_variant"] == variant,
            f"Joint variant mismatch: {context}",
        )

    # --------------------------------------------------------
    # Compare report metrics with model metadata.
    # --------------------------------------------------------

    for metric in [
        "mae",
        "rmse",
        "r2",
        "high_latency_mae",
    ]:

        require(
            math.isclose(
                float(metadata[metric]),
                float(metrics[metric]),
                rel_tol=1e-8,
                abs_tol=1e-6,
            ),
            f"Saved metric mismatch "
            f"{metric}: {context}",
        )

    # --------------------------------------------------------
    # Build a common candidate record.
    # --------------------------------------------------------

    record = {
        "system": system,

        "method": method,

        "configuration": config,

        "feature_set": family,

        "model_name": algorithm,

        "variant": variant,

        # Standardize all feature lists into JSON format.
        "features": json.dumps(features),

        "feature_count": len(features),

        "training_rows": training_rows,

        "full_training_rows": (
            EXPECTED_TRAIN[config]
        ),

        "training_mode": training_mode,

        "evaluation_rows": int(
            metrics["evaluation_rows"]
        ),

        "mae": float(
            metrics["mae"]
        ),

        "rmse": float(
            metrics["rmse"]
        ),

        "r2": float(
            metrics["r2"]
        ),

        "high_latency_mae": float(
            metrics["high_latency_mae"]
        ),

        "source_stage": source_stage,

        "model_relative_path": (
            model_path.relative_to(
                ML_ROOT
            ).as_posix()
        ),

        "model_size_mb": (
            model_path.stat().st_size
            / 1024 ** 2
        ),

        "validation_mode": "full",

        "test_data_used": False,

        "sampling_seed": SAMPLING_SEED,
    }

    # --------------------------------------------------------
    # Preserve available subgroup metrics.
    # --------------------------------------------------------

    for subgroup in [
        "system_a",
        "system_b",
    ]:

        for metric in [
            "mae",
            "rmse",
            "high_latency_mae",
            "evaluation_rows",
        ]:

            key = f"{subgroup}_{metric}"

            value = metrics.get(key)

            if value is not None:

                if pd.notna(value):

                    value = float(value)

                    require(
                        math.isfinite(value),
                        f"Invalid subgroup metric "
                        f"{key}: {context}",
                    )

                    require(
                        value >= 0,
                        f"Negative subgroup metric "
                        f"{key}: {context}",
                    )

                    record[key] = value

    records.append(record)


# ============================================================
# 6. LOAD PROGRESSIVE TRAINING RESULTS
# ============================================================

print("\n" + "=" * 75)

print("LOADING PROGRESSIVE TRAINING RESULTS")

print("=" * 75)

progressive_count = 0

progressive_candidate_count = 0

for system in SYSTEMS:

    for method in METHODS:

        config = configuration(
            system,
            method,
        )

        path = (
            PROG_REPORT_ROOT
            / system
            / method
            / "learning_curve_results.csv"
        )

        frame = read_csv(path)

        require(
            len(frame)
            == EXPECTED_PROGRESSIVE[config],
            f"Progressive count mismatch: {config}",
        )

        progressive_count += len(frame)

        frame = frame.loc[
            frame["feature_set"].isin(FAMILIES)
            & frame["model_name"].isin(ALGORITHMS)
        ].copy()

        require(
            not frame.duplicated([
                "system",
                "method",
                "feature_set",
                "model_name",
                "training_rows",
            ]).any(),
            f"Duplicate progressive results: {config}",
        )

        for row in frame.to_dict("records"):

            require(
                row["system"] == system
                and row["method"] == method,
                "Progressive identity mismatch",
            )

            mode = str(
                row["training_mode"]
            ).lower()

            size = (
                "full"
                if mode == "full"
                else str(
                    int(row["training_rows"])
                )
            )

            model_path = (
                PROG_MODEL_ROOT
                / system
                / method
                / size
                / row["feature_set"]
                / row["model_name"]
                / "model.joblib"
            )

            add_candidate(
                row=row,

                features=row["features"],

                variant="A00",

                training_rows=row[
                    "training_rows"
                ],

                training_mode=size,

                metrics=row,

                source_stage="progressive",

                model_path=model_path,
            )

            progressive_candidate_count += 1

        print(
            f"{config}: "
            f"{len(frame)} progressive candidates verified"
        )

require(
    progressive_count == 544,
    "Expected 544 progressive results",
)

require(
    progressive_candidate_count == 136,
    "Expected 136 eligible progressive candidates",
)

print(
    "Total progressive results:",
    progressive_count,
)

print(
    "Progressive candidates retained:",
    progressive_candidate_count,
)


# ============================================================
# 7. LOAD STABLE INDIVIDUAL ABLATION RESULTS
# ============================================================

print("\n" + "=" * 75)

print("LOADING STABLE INDIVIDUAL ABLATION RESULTS")

print("=" * 75)

individual = read_csv(
    CONF_ROOT
    / "comparison_100k_vs_400k.csv"
)

require(
    len(individual) == 70,
    "Expected 70 confirmation rows",
)

require(
    not individual.duplicated([
        "system",
        "method",
        "feature_set",
        "model_name",
        "variant",
    ]).any(),
    "Duplicate individual results",
)

stable_reduced = 0

individual_candidate_count = 0

for row in individual.to_dict("records"):

    if row["variant"] == "A00":

        continue

    if not as_bool(
        row["stable_eligible"]
    ):

        continue

    stable_reduced += 1

    for suffix, size in [
        ("100k", "100000"),
        ("400k", "400000"),
    ]:

        require(
            not as_bool(
                row[f"test_data_used_{suffix}"]
            ),
            "Unexpected individual test usage",
        )

        metrics = {}

        for metric in [
            "mae",
            "rmse",
            "r2",
            "high_latency_mae",
            "evaluation_rows",
        ]:

            metrics[metric] = row[
                f"{metric}_{suffix}"
            ]

        for subgroup in [
            "system_a",
            "system_b",
        ]:

            for metric in [
                "mae",
                "rmse",
                "high_latency_mae",
                "evaluation_rows",
            ]:

                key = f"{subgroup}_{metric}"

                metrics[key] = row.get(
                    f"{key}_{suffix}"
                )

        model_path = (
            OPT_MODEL_ROOT
            / "feature_ablation"
            / row["system"]
            / row["method"]
            / size
            / row["feature_set"]
            / row["model_name"]
            / row["variant"]
            / "model.joblib"
        )

        add_candidate(
            row=row,

            features=row[
                f"features_{suffix}"
            ],

            variant=row["variant"],

            training_rows=int(size),

            training_mode=size,

            metrics=metrics,

            source_stage="stable_individual",

            model_path=model_path,
        )

        individual_candidate_count += 1

require(
    stable_reduced == 33,
    "Expected 33 stable reduced variants",
)

require(
    individual_candidate_count == 66,
    "Expected 66 individual candidates",
)

print(
    "Stable reduced variants:",
    stable_reduced,
)

print(
    "100K and 400K candidates retained:",
    individual_candidate_count,
)


# ============================================================
# 8. LOAD ELIGIBLE JOINT MODELS
# ============================================================

print("\n" + "=" * 75)

print("LOADING ELIGIBLE JOINT MODELS")

print("=" * 75)

joint = read_csv(
    JOINT_ROOT
    / "joint_ablation_results.csv"
)

require(
    len(joint) == 10,
    "Expected 10 joint models",
)

require(
    not joint.duplicated([
        "system",
        "method",
        "feature_set",
        "model_name",
        "joint_variant",
    ]).any(),
    "Duplicate joint candidates",
)

joint_count = 0

for row in joint.to_dict("records"):

    if not as_bool(
        row["joint_eligible"]
    ):

        continue

    require(
        not as_bool(
            row["test_data_used"]
        ),
        "Unexpected joint test usage",
    )

    joint_count += 1

    model_path = (
        OPT_MODEL_ROOT
        / "joint_feature_ablation"
        / row["system"]
        / row["method"]
        / "400000"
        / row["feature_set"]
        / row["model_name"]
        / row["joint_variant"]
        / "model.joblib"
    )

    add_candidate(
        row=row,

        features=row["features"],

        variant=row["joint_variant"],

        training_rows=400000,

        training_mode="400000",

        metrics=row,

        source_stage="joint_ablation",

        model_path=model_path,
    )

require(
    joint_count == 9,
    "Expected 9 eligible joint models",
)

print(
    "Eligible joint candidates:",
    joint_count,
)


# ============================================================
# 9. LOAD ELIGIBLE FULL-DATA MODELS
# ============================================================

print("\n" + "=" * 75)

print("LOADING ELIGIBLE FULL-DATA MODELS")

print("=" * 75)

full = read_csv(
    FULL_ROOT
    / "full_data_comparison.csv"
)

require(
    len(full) == 43,
    "Expected 43 full-data results",
)

require(
    not full.duplicated([
        "system",
        "method",
        "feature_set",
        "model_name",
        "variant",
    ]).any(),
    "Duplicate full-data candidates",
)

full_count = 0

full_reference_count = 0

for row in full.to_dict("records"):

    if not as_bool(
        row["full_data_eligible"]
    ):

        continue

    require(
        not as_bool(
            row["test_data_used"]
        ),
        "Unexpected full-data test usage",
    )

    if row["variant"] != "A00":

        full_count += 1

    else:

        full_reference_count += 1

    model_path = normalize_relative_path(
        row["model_relative_path"]
    )

    add_candidate(
        row=row,

        features=row["features"],

        variant=row["variant"],

        training_rows=row["training_rows"],

        training_mode="full",

        metrics=row,

        source_stage="full_data_confirmation",

        model_path=model_path,
    )

require(
    full_count == 17,
    "Expected 17 eligible full-data reductions",
)

require(
    full_reference_count == 24,
    "Expected 24 full-data references",
)

print(
    "Full-data references:",
    full_reference_count,
)

print(
    "Eligible full-data reductions:",
    full_count,
)

print(
    "Total eligible full-data candidates:",
    full_reference_count + full_count,
)


# ============================================================
# 10. REMOVE DUPLICATE REFERENCES
# ============================================================

print("\n" + "=" * 75)

print("BUILDING UNIQUE GLOBAL CANDIDATE POOL")

print("=" * 75)

pool = pd.DataFrame(records)

raw_count = len(pool)

expected_raw_count = (
    progressive_candidate_count
    + individual_candidate_count
    + joint_count
    + full_reference_count
    + full_count
)

require(
    raw_count == expected_raw_count,
    "Global candidate count mismatch",
)

# A00 full-data references appear in both
# progressive and full-data confirmation reports.
#
# Prefer the full-data confirmation record
# because it contains additional verification.

source_priority = {
    "progressive": 1,
    "stable_individual": 2,
    "joint_ablation": 3,
    "full_data_confirmation": 4,
}

pool["source_priority"] = (
    pool["source_stage"].map(
        source_priority
    )
)

require(
    pool["source_priority"].notna().all(),
    "Unknown candidate source stage",
)

for key, group in pool.groupby(
    IDENTITY_COLUMNS,
    sort=False,
):

    if len(group) == 1:

        continue

    require(
        group["features"].nunique() == 1,
        f"Duplicate feature mismatch: {key}",
    )

    require(
        group["model_relative_path"].nunique() == 1,
        f"Duplicate model path mismatch: {key}",
    )

    for metric in [
        "mae",
        "rmse",
        "r2",
        "high_latency_mae",
    ]:

        values = group[
            metric
        ].to_numpy()

        require(
            np.allclose(
                values,
                values[0],
                rtol=1e-6,
                atol=1e-4,
            ),
            f"Duplicate metric mismatch "
            f"{metric}: {key}",
        )

pool = (
    pool.sort_values(
        "source_priority",
        ascending=False,
    )
    .drop_duplicates(
        IDENTITY_COLUMNS,
        keep="first",
    )
    .drop(
        columns=["source_priority"]
    )
    .reset_index(
        drop=True
    )
)

require(
    not pool.duplicated(
        IDENTITY_COLUMNS
    ).any(),
    "Duplicate candidate identities remain",
)

duplicates_removed = (
    raw_count - len(pool)
)

require(
    duplicates_removed == 24,
    "Expected 24 duplicated full-data references",
)

print(
    "Raw candidate count:",
    raw_count,
)

print(
    "Duplicate references removed:",
    duplicates_removed,
)

print(
    "Unique candidate count:",
    len(pool),
)


# ============================================================
# 11. VERIFY ALL 12 TUNING GROUPS
# ============================================================

expected_groups = {
    (
        system,
        method,
        algorithm,
    )

    for system in SYSTEMS

    for method in METHODS

    for algorithm in ALGORITHMS
}

actual_groups = set(
    pool[GROUP_COLUMNS].itertuples(
        index=False,
        name=None,
    )
)

require(
    actual_groups == expected_groups,
    "Missing tuning groups",
)

print("\nAll 12 tuning groups verified.")


# ============================================================
# 12. SELECT PROVISIONAL TUNING CANDIDATES
# ============================================================

print("\n" + "=" * 75)

print("SELECTING PROVISIONAL TUNING CANDIDATES")

print("=" * 75)

selected = []

for key, group in pool.groupby(
    GROUP_COLUMNS,
    sort=True,
):

    # Find the minimum validation MAE.

    minimum_mae = float(
        group["mae"].min()
    )

    # Consider models within 0.1% of the
    # minimum MAE as near-tie candidates.

    near_tie_limit = minimum_mae * (
        1 + NEAR_TIE_MAE_PCT / 100
    )

    competitive = group.loc[
        group["mae"].le(
            near_tie_limit
        )
    ].copy()

    require(
        not competitive.empty,
        f"No competitive candidates: {key}",
    )

    # Prefer fewer features among near ties.
    #
    # Then prefer lower RMSE, high-latency
    # MAE, overall MAE and training size.

    winner = competitive.sort_values([
        "feature_count",
        "rmse",
        "high_latency_mae",
        "mae",
        "training_rows",
        "variant",
        "model_relative_path",
    ]).iloc[0].to_dict()

    winner["group_minimum_mae"] = (
        minimum_mae
    )

    winner["near_tie_mae_pct"] = (
        NEAR_TIE_MAE_PCT
    )

    winner["group_candidate_count"] = (
        len(group)
    )

    winner["near_tie_candidate_count"] = (
        len(competitive)
    )

    winner["selection_status"] = (
        "provisional_pending_pre_tuning_verification"
    )

    selected.append(winner)

    print(
        winner["configuration"],
        "|",
        winner["model_name"],
        "|",
        winner["feature_set"],
        "|",
        winner["variant"],
        "| Training rows:",
        winner["training_rows"],
        "| MAE:",
        round(
            winner["mae"],
            6,
        ),
    )

selected = pd.DataFrame(selected)

require(
    len(selected) == 12,
    "Expected 12 tuning candidates",
)

require(
    not selected.duplicated(
        GROUP_COLUMNS
    ).any(),
    "Duplicate tuning group",
)

require(
    selected["model_name"]
    .eq("random_forest").sum() == 6,
    "Expected 6 Random Forest candidates",
)

require(
    selected["model_name"]
    .eq("xgboost").sum() == 6,
    "Expected 6 XGBoost candidates",
)


# ============================================================
# 13. GENERATE MODEL CHECKSUMS
# ============================================================

print("\nGenerating selected model checksums...")

selected_checksums = []

for row in selected.to_dict("records"):

    model_path = normalize_relative_path(
        row["model_relative_path"]
    )

    checksum = sha256_file(
        model_path
    )

    metadata = json.loads(
        (
            model_path.parent
            / "metadata.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    # Compare with an existing checksum
    # if the original metadata contains one.

    previous_checksum = metadata.get(
        "model_sha256"
    )

    if previous_checksum is not None:

        require(
            checksum == previous_checksum,
            f"Existing model checksum mismatch: "
            f"{model_path}",
        )

    selected_checksums.append(
        checksum
    )

selected["model_sha256"] = (
    selected_checksums
)

selected = selected.sort_values([
    "configuration",
    "model_name",
]).reset_index(
    drop=True
)

print("All selected model checksums generated.")


# ============================================================
# 14. GENERATE COMPARISON REPORTS
# ============================================================

print("\n" + "=" * 75)

print("GENERATING GLOBAL SELECTION REPORTS")

print("=" * 75)

rankings = pool.sort_values([
    "configuration",
    "model_name",
    "mae",
    "rmse",
    "feature_count",
]).copy()

rankings["rank_within_algorithm"] = (
    rankings.groupby(
        GROUP_COLUMNS
    ).cumcount() + 1
)

best_by_configuration = (
    pool.sort_values([
        "mae",
        "rmse",
        "feature_count",
    ])
    .groupby(
        "configuration",
        sort=True,
    )
    .head(1)
    .sort_values(
        "configuration"
    )
)

require(
    len(best_by_configuration) == 6,
    "Expected 6 best configuration results",
)

write_csv(
    OUTPUT_ROOT
    / "global_candidate_pool.csv",
    pool,
)

write_csv(
    OUTPUT_ROOT
    / "global_candidate_rankings.csv",
    rankings,
)

write_csv(
    OUTPUT_ROOT
    / "selected_tuning_candidates.csv",
    selected,
)

write_csv(
    OUTPUT_ROOT
    / "best_by_configuration.csv",
    best_by_configuration,
)


# ============================================================
# 15. GENERATE FINAL SUMMARY
# ============================================================

summary = {
    "selection_version": 2,

    "feature_parser_supports_json": True,

    "feature_parser_supports_python_lists": True,

    "progressive_results_verified": (
        progressive_count
    ),

    "progressive_candidates_retained": (
        progressive_candidate_count
    ),

    "stable_individual_variants": (
        stable_reduced
    ),

    "individual_candidates_retained": (
        individual_candidate_count
    ),

    "eligible_joint_variants": (
        joint_count
    ),

    "verified_full_data_references": (
        full_reference_count
    ),

    "eligible_full_data_reductions": (
        full_count
    ),

    "raw_candidate_count": (
        raw_count
    ),

    "unique_candidate_count": (
        len(pool)
    ),

    "duplicate_records_removed": (
        duplicates_removed
    ),

    "selected_tuning_candidates": (
        len(selected)
    ),

    "selected_random_forest": int(
        selected["model_name"]
        .eq("random_forest")
        .sum()
    ),

    "selected_xgboost": int(
        selected["model_name"]
        .eq("xgboost")
        .sum()
    ),

    "near_tie_mae_pct": (
        NEAR_TIE_MAE_PCT
    ),

    "selected_training_sizes": {
        str(key): int(value)

        for key, value in selected[
            "training_rows"
        ].value_counts().items()
    },

    "selected_feature_families": {
        str(key): int(value)

        for key, value in selected[
            "feature_set"
        ].value_counts().items()
    },

    "selected_source_stages": {
        str(key): int(value)

        for key, value in selected[
            "source_stage"
        ].value_counts().items()
    },

    "selected_model_checksums_generated": True,

    "pre_tuning_subgroup_verification_required": True,

    "pre_tuning_verification_completed": False,

    "test_data_used": False,

    "new_models_trained": 0,

    "hyperparameter_tuning_completed": False,

    "final_features_selected": False,

    "deployment_validated": False,

    "input_signature": INPUT_SIGNATURE,
}

write_json(
    OUTPUT_ROOT
    / "tuning_selection_summary.json",
    summary,
)


# ============================================================
# 16. DISPLAY FINAL RESULTS
# ============================================================

print("\n" + "=" * 75)

print("GLOBAL TUNING CANDIDATE SELECTION COMPLETED")

print("=" * 75)

print(
    json.dumps(
        summary,
        indent=4,
    )
)

print("\nPROVISIONAL TUNING CANDIDATES\n")

print(
    selected[[
        "configuration",
        "feature_set",
        "model_name",
        "variant",
        "feature_count",
        "training_rows",
        "mae",
        "rmse",
        "r2",
    ]].to_string(
        index=False
    )
)

print("\nBEST MODEL BY CONFIGURATION\n")

print(
    best_by_configuration[[
        "configuration",
        "feature_set",
        "model_name",
        "variant",
        "feature_count",
        "training_rows",
        "mae",
        "rmse",
        "r2",
    ]].to_string(
        index=False
    )
)

print("\nOutput:", OUTPUT_ROOT)

print("\nNo new models were trained.")

print("Test dataset was not used.")

print("Final features have not been selected.")

print(
    "Combined subgroup verification is required "
    "before hyperparameter tuning."
)

print("\n" + "=" * 75)

print("FILE 63 COMPLETED SUCCESSFULLY")

print("=" * 75)

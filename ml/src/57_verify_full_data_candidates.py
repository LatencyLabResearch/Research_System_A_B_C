# 57_verify_full_data_candidates.py

import argparse
import gc
import hashlib
import json
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from request_ml_training_config import (
    SYSTEMS,
    METHODS,
    MODEL_NAMES,
    MODEL_ROOT,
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
    description=(
        "Verify progressive training coverage "
        "and full-data model artifacts"
    )
)

parser.add_argument(
    "--system",
    choices=SYSTEMS,
)

parser.add_argument(
    "--method",
    choices=METHODS,
)

parser.add_argument(
    "--metadata-only",
    action="store_true",
    help=(
        "Check files and metadata without "
        "loading model objects. This does not "
        "grant full verification approval."
    ),
)

args = parser.parse_args()


selected_systems = (
    [args.system]
    if args.system
    else list(SYSTEMS)
)

selected_methods = (
    [args.method]
    if args.method
    else list(METHODS)
)


# ==========================================================
# 2. Paths and configuration
# ==========================================================

TRAINING_REPORT_ROOT = (
    REPORT_ROOT
    / "progressive_training"
)

TRAINING_MODEL_ROOT = (
    MODEL_ROOT
    / "progressive_training"
)

ANALYSIS_ROOT = (
    REPORT_ROOT
    / "learning_curve_analysis"
)

VERIFICATION_ROOT = (
    REPORT_ROOT
    / "full_data_candidate_verification"
)

VERIFICATION_ROOT.mkdir(
    parents=True,
    exist_ok=True,
)


CONFIGURATION_NAMES = {
    ("system_a", "within_experiment"): "AW",
    ("system_a", "unseen_experiments"): "AU",
    ("system_b", "within_experiment"): "BW",
    ("system_b", "unseen_experiments"): "BU",
    ("combined_ab", "within_experiment"): "CW",
    ("combined_ab", "unseen_experiments"): "CU",
}


REQUIRED_RESULT_COLUMNS = {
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


all_candidate_checks = []

all_coverage_checks = []

all_summaries = []


# ==========================================================
# 3. General helper functions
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
            default=str,
        ),
        encoding="utf-8",
    )


def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            sha256.update(block)

    return sha256.hexdigest()


def read_json(path):

    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def first_available(mapping, keys):

    for key in keys:

        if (
            key in mapping
            and mapping[key] is not None
        ):

            return mapping[key]

    return None


def integer_matches(value, expected):

    try:

        number = float(value)

        return (
            np.isfinite(number)
            and number.is_integer()
            and int(number) == int(expected)
        )

    except (
        TypeError,
        ValueError,
        OverflowError,
    ):

        return False


# ==========================================================
# 4. Load progressive training results
# ==========================================================

def load_training_results(
    system,
    method,
):

    source_path = (
        TRAINING_REPORT_ROOT
        / system
        / method
        / "learning_curve_results.csv"
    )

    if not source_path.is_file():

        return (
            pd.DataFrame(
                columns=sorted(
                    REQUIRED_RESULT_COLUMNS
                )
            ),
            [
                f"Training results missing: "
                f"{source_path}"
            ],
        )

    try:

        frame = pd.read_csv(
            source_path
        )

    except Exception as error:

        return (
            pd.DataFrame(
                columns=sorted(
                    REQUIRED_RESULT_COLUMNS
                )
            ),
            [
                f"Cannot read results: {error}"
            ],
        )

    missing_columns = (
        REQUIRED_RESULT_COLUMNS
        - set(frame.columns)
    )

    if missing_columns:

        return (
            pd.DataFrame(
                columns=sorted(
                    REQUIRED_RESULT_COLUMNS
                )
            ),
            [
                "Missing result columns: "
                + str(
                    sorted(missing_columns)
                )
            ],
        )

    errors = []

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
            errors="coerce",
        )

    if frame.empty:

        errors.append(
            "Training results file is empty"
        )

    if not np.isfinite(
        frame[numeric_columns].to_numpy(
            dtype=np.float64
        )
    ).all():

        errors.append(
            "Invalid numeric values in results"
        )

    if not (
        frame["system"] == system
    ).all():

        errors.append(
            "Incorrect system identifier"
        )

    if not (
        frame["method"] == method
    ).all():

        errors.append(
            "Incorrect methodology identifier"
        )

    if frame.duplicated([
        "training_rows",
        "feature_set",
        "model_name",
    ]).any():

        errors.append(
            "Duplicate training results detected"
        )

    return frame, errors


# ==========================================================
# 5. Validate an individual result row
# ==========================================================

def validate_result_row(
    row,
    system,
    method,
    expected_size,
    total_train,
    total_validation,
    expected_features,
):

    errors = []

    if row["system"] != system:

        errors.append(
            "System mismatch"
        )

    if row["method"] != method:

        errors.append(
            "Methodology mismatch"
        )

    if not integer_matches(
        row["training_rows"],
        expected_size,
    ):

        errors.append(
            "Training row count mismatch"
        )

    if not integer_matches(
        row["full_training_rows"],
        total_train,
    ):

        errors.append(
            "Full training row count mismatch"
        )

    if not integer_matches(
        row["evaluation_rows"],
        total_validation,
    ):

        errors.append(
            "Validation row count mismatch"
        )

    if str(
        row["validation_mode"]
    ).lower() != "full":

        errors.append(
            "Full validation was not used"
        )

    expected_mode = (
        "full"
        if expected_size == total_train
        else str(expected_size)
    )

    actual_mode = str(
        row["training_mode"]
    ).lower()

    if actual_mode != expected_mode:

        errors.append(
            "Training mode mismatch"
        )

    if not integer_matches(
        row["feature_count"],
        len(expected_features),
    ):

        errors.append(
            "Feature count mismatch"
        )

    for metric in [
        "mae",
        "rmse",
        "r2",
        "training_seconds",
        "sampling_seed",
    ]:

        if not np.isfinite(
            row[metric]
        ):

            errors.append(
                f"Non-finite value: {metric}"
            )

    if row["mae"] < 0:

        errors.append(
            "Negative MAE"
        )

    if row["rmse"] < 0:

        errors.append(
            "Negative RMSE"
        )

    if row["rmse"] + 1e-6 < row["mae"]:

        errors.append(
            "RMSE smaller than MAE"
        )

    # Negative R2 is valid.
    # R2 greater than 1 is not expected.

    if row["r2"] > 1.000001:

        errors.append(
            "R2 greater than 1"
        )

    if row["training_seconds"] < 0:

        errors.append(
            "Negative training duration"
        )

    return errors


# ==========================================================
# 6. Verify all progressive training result rows
# ==========================================================

def verify_progressive_coverage(
    frame,
    system,
    method,
    total_train,
    total_validation,
):

    feature_sets = get_feature_sets(
        system
    )

    expected_sizes = sorted(
        set(
            get_training_sizes(
                total_train
            )
        )
    )

    checks = []

    for (
        size,
        family,
        model_name,
    ) in product(
        expected_sizes,
        feature_sets,
        MODEL_NAMES,
    ):

        matching = frame[
            (
                frame["training_rows"]
                == size
            )
            & (
                frame["feature_set"]
                == family
            )
            & (
                frame["model_name"]
                == model_name
            )
        ]

        errors = []

        if matching.empty:

            errors.append(
                "Missing training result"
            )

        elif len(matching) != 1:

            errors.append(
                "Duplicate training results"
            )

        else:

            row = matching.iloc[0]

            errors.extend(
                validate_result_row(
                    row,
                    system,
                    method,
                    size,
                    total_train,
                    total_validation,
                    feature_sets[family],
                )
            )

        checks.append({
            "system": system,
            "method": method,
            "training_rows": int(size),
            "training_mode": (
                "full"
                if size == total_train
                else str(size)
            ),
            "feature_set": family,
            "model_name": model_name,
            "status": (
                "PASS"
                if not errors
                else "FAIL"
            ),
            "errors": " | ".join(errors),
        })

    coverage = pd.DataFrame(
        checks
    )

    expected_keys = set(
        product(
            expected_sizes,
            feature_sets,
            MODEL_NAMES,
        )
    )

    observed_keys = set(
        zip(
            frame["training_rows"],
            frame["feature_set"],
            frame["model_name"],
        )
    )

    unexpected = (
        observed_keys
        - expected_keys
    )

    return coverage, unexpected


# ==========================================================
# 7. Discover saved model metadata
# ==========================================================

def discover_model_artifacts(
    system,
    method,
):

    configuration_root = (
        TRAINING_MODEL_ROOT
        / system
        / method
    )

    artifacts = []

    discovery_errors = []

    if not configuration_root.is_dir():

        discovery_errors.append(
            f"Model directory missing: "
            f"{configuration_root}"
        )

        return (
            artifacts,
            discovery_errors,
        )

    # Search recursively rather than assuming
    # a particular training-size folder name.

    metadata_paths = sorted(
        set(
            list(
                configuration_root.rglob(
                    "metadata.json"
                )
            )
            + list(
                configuration_root.rglob(
                    "model_metadata.json"
                )
            )
        )
    )

    if not metadata_paths:

        discovery_errors.append(
            "No model metadata files found"
        )

    for metadata_path in metadata_paths:

        try:

            metadata = read_json(
                metadata_path
            )

            if not isinstance(
                metadata,
                dict,
            ):

                raise ValueError(
                    "Metadata is not a dictionary"
                )

            family = first_available(
                metadata,
                [
                    "feature_set",
                    "feature_family",
                    "family",
                ],
            )

            model_name = first_available(
                metadata,
                [
                    "model_name",
                    "algorithm",
                    "model",
                ],
            )

            training_rows = first_available(
                metadata,
                [
                    "training_rows",
                    "train_rows",
                    "training_size",
                ],
            )

            model_path = (
                metadata_path.parent
                / "model.joblib"
            )

            # Support an alternative filename
            # when exactly one joblib exists.

            if not model_path.is_file():

                alternatives = list(
                    metadata_path.parent.glob(
                        "*.joblib"
                    )
                )

                if len(alternatives) == 1:

                    model_path = (
                        alternatives[0]
                    )

            artifacts.append({
                "feature_set": family,
                "model_name": model_name,
                "training_rows": training_rows,
                "metadata": metadata,
                "metadata_path": metadata_path,
                "model_path": model_path,
            })

        except Exception as error:

            discovery_errors.append(
                f"{metadata_path}: {error}"
            )

    return (
        artifacts,
        discovery_errors,
    )


# ==========================================================
# 8. Find the corresponding full-data artifact
# ==========================================================

def find_full_data_artifact(
    artifacts,
    family,
    model_name,
    total_train,
):

    matches = []

    for artifact in artifacts:

        if (
            artifact["feature_set"]
            == family
            and artifact["model_name"]
            == model_name
            and integer_matches(
                artifact["training_rows"],
                total_train,
            )
        ):

            matches.append(
                artifact
            )

    if not matches:

        return (
            None,
            "Full-data model metadata not found",
        )

    if len(matches) > 1:

        return (
            None,
            "Multiple matching full-data artifacts",
        )

    return matches[0], None


# ==========================================================
# 9. Verify full-data model metadata
# ==========================================================

def verify_metadata(
    metadata,
    system,
    method,
    family,
    model_name,
    total_train,
    total_validation,
    expected_features,
    result_row,
):

    errors = []

    warnings = []

    if metadata.get("system") != system:

        errors.append(
            "Metadata system mismatch"
        )

    if metadata.get("method") != method:

        errors.append(
            "Metadata methodology mismatch"
        )

    actual_family = first_available(
        metadata,
        [
            "feature_set",
            "feature_family",
            "family",
        ],
    )

    if actual_family != family:

        errors.append(
            "Metadata feature family mismatch"
        )

    actual_model = first_available(
        metadata,
        [
            "model_name",
            "algorithm",
            "model",
        ],
    )

    if actual_model != model_name:

        errors.append(
            "Metadata algorithm mismatch"
        )

    actual_training_rows = first_available(
        metadata,
        [
            "training_rows",
            "train_rows",
            "training_size",
        ],
    )

    if not integer_matches(
        actual_training_rows,
        total_train,
    ):

        errors.append(
            "Metadata training row mismatch"
        )

    mode = first_available(
        metadata,
        [
            "training_mode",
            "mode",
        ],
    )

    if mode is not None:

        if str(mode).lower() != "full":

            errors.append(
                "Metadata is not marked full"
            )

    else:

        warnings.append(
            "Training mode absent in metadata"
        )

    actual_features = first_available(
        metadata,
        [
            "features",
            "feature_columns",
            "feature_names",
        ],
    )

    if not isinstance(
        actual_features,
        list,
    ):

        errors.append(
            "Metadata feature list missing"
        )

    elif actual_features != list(
        expected_features
    ):

        errors.append(
            "Metadata feature list/order mismatch"
        )

    actual_validation_rows = first_available(
        metadata,
        [
            "evaluation_rows",
            "validation_rows",
            "val_rows",
        ],
    )

    if actual_validation_rows is not None:

        if not integer_matches(
            actual_validation_rows,
            total_validation,
        ):

            errors.append(
                "Metadata validation row mismatch"
            )

    else:

        warnings.append(
            "Validation row count absent "
            "in metadata; CSV checked instead"
        )

    # Different training scripts may store
    # metrics at the top level or inside
    # a nested dictionary.

    metrics = first_available(
        metadata,
        [
            "validation_metrics",
            "metrics",
            "evaluation_metrics",
        ],
    )

    if not isinstance(
        metrics,
        dict,
    ):

        metrics = metadata

    if result_row is not None:

        for metric in [
            "mae",
            "rmse",
            "r2",
        ]:

            actual = first_available(
                metrics,
                [
                    metric,
                    metric.upper(),
                ],
            )

            if actual is None:

                warnings.append(
                    f"{metric} absent in metadata"
                )

                continue

            try:

                matches = np.isclose(
                    float(actual),
                    float(result_row[metric]),
                    rtol=1e-6,
                    atol=1e-4,
                )

                if not matches:

                    errors.append(
                        f"Metadata/CSV "
                        f"{metric} mismatch"
                    )

            except (
                TypeError,
                ValueError,
            ):

                errors.append(
                    f"Invalid metadata {metric}"
                )

    return errors, warnings


# ==========================================================
# 10. Verify the saved model object
# ==========================================================

def verify_model_object(
    model_path,
    model_name,
    expected_features,
):

    errors = []

    warnings = []

    pipeline = None

    expected_classes = {
        "dummy": "DummyRegressor",
        "linear_regression": "LinearRegression",
        "random_forest": "RandomForestRegressor",
        "xgboost": "XGBRegressor",
    }

    try:

        # Only load model files generated by
        # your own trusted training process.

        pipeline = joblib.load(
            model_path
        )

        if not callable(
            getattr(
                pipeline,
                "predict",
                None,
            )
        ):

            errors.append(
                "Loaded object has no predict method"
            )

        actual_features = getattr(
            pipeline,
            "feature_names_in_",
            None,
        )

        if actual_features is not None:

            actual_features = list(
                actual_features
            )

            if actual_features != list(
                expected_features
            ):

                errors.append(
                    "Model input feature mismatch"
                )

        else:

            warnings.append(
                "Model feature_names_in_ "
                "attribute unavailable"
            )

        actual_feature_count = getattr(
            pipeline,
            "n_features_in_",
            None,
        )

        if actual_feature_count is not None:

            if not integer_matches(
                actual_feature_count,
                len(expected_features),
            ):

                errors.append(
                    "Model input feature count mismatch"
                )

        else:

            warnings.append(
                "Model n_features_in_ unavailable"
            )

        # Verify fitted estimator type.

        if hasattr(
            pipeline,
            "steps",
        ):

            estimator = (
                pipeline.steps[-1][1]
            )

        else:

            estimator = pipeline

        actual_class = type(
            estimator
        ).__name__

        expected_class = (
            expected_classes.get(
                model_name
            )
        )

        if (
            expected_class is not None
            and actual_class != expected_class
        ):

            errors.append(
                "Unexpected estimator type: "
                f"{actual_class}; "
                f"expected {expected_class}"
            )

        # Verify fitted state where supported.

        from sklearn.utils.validation import (
            check_is_fitted,
        )

        check_is_fitted(
            estimator
        )

    except Exception as error:

        errors.append(
            f"Model loading/fitted-state "
            f"verification failed: {error}"
        )

    finally:

        if pipeline is not None:

            del pipeline

        gc.collect()

    return errors, warnings


# ==========================================================
# 11. Verify each full-data candidate
# ==========================================================

def verify_full_data_candidates(
    frame,
    artifacts,
    system,
    method,
    total_train,
    total_validation,
):

    feature_sets = get_feature_sets(
        system
    )

    checks = []

    for (
        family,
        model_name,
    ) in product(
        feature_sets,
        MODEL_NAMES,
    ):

        print(
            f"\nVerifying: "
            f"{family} | {model_name}"
        )

        errors = []

        warnings = []

        expected_features = (
            feature_sets[family]
        )

        result_row = None

        model_path = None

        metadata_path = None

        model_sha256 = None

        metadata_sha256 = None

        model_size_mb = None

        model_loaded = False

        result_verified = False

        metadata_verified = False

        model_exists = False

        # --------------------------------------------------
        # A. Find the full-data result
        # --------------------------------------------------

        matching = frame[
            (
                frame["training_rows"]
                == total_train
            )
            & (
                frame["feature_set"]
                == family
            )
            & (
                frame["model_name"]
                == model_name
            )
        ]

        if len(matching) != 1:

            errors.append(
                "Expected exactly one "
                "full-data result"
            )

        else:

            result_row = matching.iloc[0]

            result_errors = (
                validate_result_row(
                    result_row,
                    system,
                    method,
                    total_train,
                    total_train,
                    total_validation,
                    expected_features,
                )
            )

            errors.extend(
                result_errors
            )

            result_verified = (
                not result_errors
            )

        # --------------------------------------------------
        # B. Find model and metadata
        # --------------------------------------------------

        artifact, discovery_error = (
            find_full_data_artifact(
                artifacts,
                family,
                model_name,
                total_train,
            )
        )

        if discovery_error:

            errors.append(
                discovery_error
            )

        else:

            metadata_path = (
                artifact["metadata_path"]
            )

            model_path = (
                artifact["model_path"]
            )

            metadata = (
                artifact["metadata"]
            )

            # ----------------------------------------------
            # C. Verify metadata
            # ----------------------------------------------

            metadata_errors, metadata_warnings = (
                verify_metadata(
                    metadata,
                    system,
                    method,
                    family,
                    model_name,
                    total_train,
                    total_validation,
                    expected_features,
                    result_row,
                )
            )

            errors.extend(
                metadata_errors
            )

            warnings.extend(
                metadata_warnings
            )

            metadata_verified = (
                not metadata_errors
            )

            # ----------------------------------------------
            # D. Verify saved files
            # ----------------------------------------------

            model_exists = (
                model_path.is_file()
            )

            if not model_exists:

                errors.append(
                    "Saved model file missing"
                )

            else:

                try:

                    file_size = (
                        model_path.stat().st_size
                    )

                    if file_size <= 0:

                        errors.append(
                            "Model file is empty"
                        )

                    else:

                        model_size_mb = (
                            file_size
                            / (1024 * 1024)
                        )

                        model_sha256 = (
                            calculate_sha256(
                                model_path
                            )
                        )

                        metadata_sha256 = (
                            calculate_sha256(
                                metadata_path
                            )
                        )

                        # If a checksum was already saved
                        # during training, compare it.

                        saved_hash = first_available(
                            metadata,
                            [
                                "model_sha256",
                                "sha256",
                            ],
                        )

                        if (
                            saved_hash is not None
                            and str(saved_hash).lower()
                            != model_sha256.lower()
                        ):

                            errors.append(
                                "Stored model checksum "
                                "does not match"
                            )

                except Exception as error:

                    errors.append(
                        f"File integrity check "
                        f"failed: {error}"
                    )

                # ------------------------------------------
                # E. Load the model for verification
                # ------------------------------------------

                if (
                    not args.metadata_only
                    and not errors
                ):

                    object_errors, object_warnings = (
                        verify_model_object(
                            model_path,
                            model_name,
                            expected_features,
                        )
                    )

                    errors.extend(
                        object_errors
                    )

                    warnings.extend(
                        object_warnings
                    )

                    model_loaded = (
                        not object_errors
                    )

        # --------------------------------------------------
        # F. Determine candidate status
        # --------------------------------------------------

        if errors:

            status = "FAIL"

        elif args.metadata_only:

            status = "METADATA_ONLY"

        else:

            status = "PASS"

        checks.append({
            "system": system,
            "method": method,
            "feature_set": family,
            "model_name": model_name,
            "expected_training_rows": total_train,
            "expected_validation_rows": total_validation,
            "expected_feature_count": len(
                expected_features
            ),
            "features": json.dumps(
                expected_features
            ),
            "result_verified": result_verified,
            "metadata_verified": metadata_verified,
            "model_exists": model_exists,
            "model_loaded": model_loaded,
            "model_path": (
                str(model_path)
                if model_path is not None
                else None
            ),
            "metadata_path": (
                str(metadata_path)
                if metadata_path is not None
                else None
            ),
            "model_size_mb": model_size_mb,
            "model_sha256": model_sha256,
            "metadata_sha256": metadata_sha256,
            "mae": (
                float(result_row["mae"])
                if result_row is not None
                else None
            ),
            "rmse": (
                float(result_row["rmse"])
                if result_row is not None
                else None
            ),
            "r2": (
                float(result_row["r2"])
                if result_row is not None
                else None
            ),
            "status": status,
            "errors": " | ".join(errors),
            "warnings": " | ".join(warnings),
        })

        print(
            "Status:",
            status,
        )

        for error in errors:

            print(
                "  ERROR:",
                error,
            )

        for warning in warnings:

            print(
                "  WARNING:",
                warning,
            )

    return pd.DataFrame(
        checks
    )


# ==========================================================
# 12. Cross-check the previous analysis summary
# ==========================================================

def verify_analysis_summary(
    system,
    method,
    expected_runs,
    completed_runs,
    full_expected,
    full_result_count,
):

    summary_path = (
        ANALYSIS_ROOT
        / system
        / method
        / "analysis_summary.json"
    )

    errors = []

    if not summary_path.is_file():

        return [
            "Analysis summary missing. "
            "Run 48_analyze_revised_feature_sets.py"
        ]

    try:

        summary = read_json(
            summary_path
        )

        expected_values = {
            "expected_runs": expected_runs,
            "completed_runs": completed_runs,
            "full_data_expected_runs": full_expected,
            "full_data_completed_runs": full_result_count,
        }

        for key, expected in (
            expected_values.items()
        ):

            if not integer_matches(
                summary.get(key),
                expected,
            ):

                errors.append(
                    f"Analysis summary mismatch: "
                    f"{key}. Expected {expected}, "
                    f"found {summary.get(key)}"
                )

    except Exception as error:

        errors.append(
            f"Cannot verify analysis summary: "
            f"{error}"
        )

    return errors


# ==========================================================
# 13. Main verification process
# ==========================================================

for system in selected_systems:

    for method in selected_methods:

        configuration = (
            CONFIGURATION_NAMES.get(
                (system, method),
                f"{system}_{method}",
            )
        )

        print("\n" + "=" * 70)

        print(
            "Configuration:",
            configuration,
        )

        print("System:", system)

        print("Method:", method)

        output_dir = (
            VERIFICATION_ROOT
            / system
            / method
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        total_train = int(
            count_rows(
                system,
                method,
                "train",
            )
        )

        total_validation = int(
            count_rows(
                system,
                method,
                "validation",
            )
        )

        print(
            "Expected full training rows:",
            f"{total_train:,}",
        )

        print(
            "Expected validation rows:",
            f"{total_validation:,}",
        )

        # --------------------------------------------------
        # A. Load and validate training results
        # --------------------------------------------------

        frame, result_errors = (
            load_training_results(
                system,
                method,
            )
        )

        configuration_errors = list(
            result_errors
        )

        if (
            total_train <= 0
            or total_validation <= 0
        ):

            configuration_errors.append(
                "Empty training or validation partition"
            )

        # Verify one common sampling seed.

        if (
            not frame.empty
            and frame["sampling_seed"].nunique()
            != 1
        ):

            configuration_errors.append(
                "Inconsistent sampling seeds"
            )

        # --------------------------------------------------
        # B. Verify progressive coverage
        # --------------------------------------------------

        coverage, unexpected = (
            verify_progressive_coverage(
                frame,
                system,
                method,
                total_train,
                total_validation,
            )
        )

        if unexpected:

            configuration_errors.append(
                "Unexpected training result keys: "
                + str(unexpected)
            )

        coverage["configuration"] = (
            configuration
        )

        coverage.to_csv(
            output_dir
            / "progressive_training_coverage.csv",
            index=False,
        )

        missing_or_invalid = coverage[
            coverage["status"] != "PASS"
        ]

        missing_or_invalid.to_csv(
            output_dir
            / "missing_or_invalid_training_runs.csv",
            index=False,
        )

        all_coverage_checks.append(
            coverage
        )

        expected_runs = len(
            coverage
        )

        completed_runs = int(
            (
                coverage["status"]
                == "PASS"
            ).sum()
        )

        # --------------------------------------------------
        # C. Discover saved artifacts
        # --------------------------------------------------

        artifacts, discovery_errors = (
            discover_model_artifacts(
                system,
                method,
            )
        )

        configuration_errors.extend(
            discovery_errors
        )

        # --------------------------------------------------
        # D. Verify full-data candidates
        # --------------------------------------------------

        candidate_checks = (
            verify_full_data_candidates(
                frame,
                artifacts,
                system,
                method,
                total_train,
                total_validation,
            )
        )

        candidate_checks["configuration"] = (
            configuration
        )

        candidate_checks.to_csv(
            output_dir
            / "full_data_candidate_verification.csv",
            index=False,
        )

        failed_candidates = candidate_checks[
            candidate_checks["status"]
            == "FAIL"
        ]

        failed_candidates.to_csv(
            output_dir
            / "failed_full_data_candidates.csv",
            index=False,
        )

        all_candidate_checks.append(
            candidate_checks
        )

        full_expected = len(
            candidate_checks
        )

        full_verified = int(
            (
                candidate_checks["status"]
                == "PASS"
            ).sum()
        )

        metadata_only_count = int(
            (
                candidate_checks["status"]
                == "METADATA_ONLY"
            ).sum()
        )

        full_failed = int(
            (
                candidate_checks["status"]
                == "FAIL"
            ).sum()
        )

        full_result_count = int(
            (
                frame["training_rows"]
                == total_train
            ).sum()
        )

        # --------------------------------------------------
        # E. Cross-check previous analysis
        # --------------------------------------------------

        analysis_errors = (
            verify_analysis_summary(
                system,
                method,
                expected_runs,
                completed_runs,
                full_expected,
                full_result_count,
            )
        )

        configuration_errors.extend(
            analysis_errors
        )

        # --------------------------------------------------
        # F. Verification gate
        # --------------------------------------------------

        progressive_complete = (
            completed_runs == expected_runs
            and expected_runs > 0
        )

        full_candidates_verified = (
            full_verified == full_expected
            and full_expected > 0
        )

        ready_for_ablation = (
            progressive_complete
            and full_candidates_verified
            and not configuration_errors
            and not args.metadata_only
        )

        if ready_for_ablation:

            status = "PASS"

        elif (
            args.metadata_only
            and progressive_complete
            and full_failed == 0
            and not configuration_errors
        ):

            status = "METADATA_ONLY"

        else:

            status = "FAIL"

        summary = {
            "configuration": configuration,
            "system": system,
            "method": method,
            "full_training_rows": total_train,
            "full_validation_rows": total_validation,
            "expected_progressive_runs": expected_runs,
            "verified_progressive_result_rows": completed_runs,
            "missing_or_invalid_runs": (
                expected_runs
                - completed_runs
            ),
            "expected_full_data_candidates": full_expected,
            "verified_full_data_candidates": full_verified,
            "failed_full_data_candidates": full_failed,
            "metadata_only_candidates": metadata_only_count,
            "progressive_training_complete": progressive_complete,
            "full_data_candidates_verified": full_candidates_verified,
            "configuration_errors": configuration_errors,
            "verification_status": status,
            "ready_for_feature_ablation": ready_for_ablation,
            "final_model_selected": False,
            "deployment_validated": False,
        }

        save_json(
            output_dir
            / "verification_summary.json",
            summary,
        )

        all_summaries.append(
            summary
        )

        # --------------------------------------------------
        # G. Terminal output
        # --------------------------------------------------

        print("\n" + "-" * 70)

        print(
            "Progressive result coverage:",
            f"{completed_runs}/{expected_runs}",
        )

        print(
            "Verified full-data candidates:",
            f"{full_verified}/{full_expected}",
        )

        print(
            "Failed full-data candidates:",
            full_failed,
        )

        print(
            "Metadata-only candidates:",
            metadata_only_count,
        )

        print(
            "Verification status:",
            status,
        )

        print(
            "Ready for feature ablation:",
            ready_for_ablation,
        )

        for error in configuration_errors:

            print(
                "CONFIGURATION ERROR:",
                error,
            )

        print(
            "Reports saved to:",
            output_dir,
        )


# ==========================================================
# 14. Aggregate verification results
# ==========================================================

scope_name = (
    f"{args.system or 'all_systems'}"
    f"__{args.method or 'all_methods'}"
)

aggregate_dir = (
    VERIFICATION_ROOT
    / "aggregate"
    / scope_name
)

aggregate_dir.mkdir(
    parents=True,
    exist_ok=True,
)

if all_candidate_checks:

    combined_candidates = pd.concat(
        all_candidate_checks,
        ignore_index=True,
    )

    combined_candidates.to_csv(
        aggregate_dir
        / "all_full_data_candidates.csv",
        index=False,
    )

    combined_candidates[
        combined_candidates["status"]
        != "PASS"
    ].to_csv(
        aggregate_dir
        / "all_unverified_candidates.csv",
        index=False,
    )


if all_coverage_checks:

    combined_coverage = pd.concat(
        all_coverage_checks,
        ignore_index=True,
    )

    combined_coverage.to_csv(
        aggregate_dir
        / "all_progressive_training_coverage.csv",
        index=False,
    )


summary_frame = pd.DataFrame(
    all_summaries
)

summary_frame.to_csv(
    aggregate_dir
    / "verification_summary.csv",
    index=False,
)


total_expected_runs = sum(
    item["expected_progressive_runs"]
    for item in all_summaries
)

total_completed_runs = sum(
    item["verified_progressive_result_rows"]
    for item in all_summaries
)

total_expected_full = sum(
    item["expected_full_data_candidates"]
    for item in all_summaries
)

total_verified_full = sum(
    item["verified_full_data_candidates"]
    for item in all_summaries
)

selected_scope_passed = (
    bool(all_summaries)
    and all(
        item["ready_for_feature_ablation"]
        for item in all_summaries
    )
)

all_configurations_requested = (
    args.system is None
    and args.method is None
)

global_ready = (
    all_configurations_requested
    and selected_scope_passed
)


# ==========================================================
# 15. Save final verification gate
# ==========================================================

final_report = {
    "scope": scope_name,
    "configurations_checked": len(
        all_summaries
    ),
    "all_configurations_requested": (
        all_configurations_requested
    ),
    "expected_progressive_runs": (
        total_expected_runs
    ),
    "verified_progressive_result_rows": (
        total_completed_runs
    ),
    "expected_full_data_candidates": (
        total_expected_full
    ),
    "verified_full_data_candidates": (
        total_verified_full
    ),
    "metadata_only_mode": args.metadata_only,
    "selected_scope_passed": (
        selected_scope_passed
    ),
    "ready_for_global_feature_ablation": (
        global_ready
    ),
    "final_model_selected": False,
    "deployment_validated": False,
    "configurations": all_summaries,
}

save_json(
    aggregate_dir
    / "final_verification_report.json",
    final_report,
)


# ==========================================================
# 16. Final terminal summary
# ==========================================================

print("\n" + "=" * 70)

print(
    "FULL-DATA CANDIDATE VERIFICATION"
)

print("=" * 70)

print(
    summary_frame[[
        "configuration",
        "expected_progressive_runs",
        "verified_progressive_result_rows",
        "expected_full_data_candidates",
        "verified_full_data_candidates",
        "verification_status",
        "ready_for_feature_ablation",
    ]].to_string(
        index=False
    )
)

print(
    "\nProgressive training results:",
    f"{total_completed_runs}/"
    f"{total_expected_runs}",
)

print(
    "Verified full-data models:",
    f"{total_verified_full}/"
    f"{total_expected_full}",
)

print(
    "Global feature-ablation readiness:",
    global_ready,
)

print(
    "Reports:",
    aggregate_dir,
)

if args.metadata_only:

    print(
        "\nMETADATA-ONLY VERIFICATION COMPLETED"
    )

    print(
        "Model loading was skipped. "
        "Full verification is still required."
    )

    if not all(
        item["verification_status"]
        == "METADATA_ONLY"
        for item in all_summaries
    ):

        raise SystemExit(1)

elif not selected_scope_passed:

    print(
        "\nVERIFICATION FAILED"
    )

    print(
        "Resolve missing or invalid candidates "
        "before feature ablation."
    )

    raise SystemExit(1)

else:

    print(
        "\nFULL-DATA CANDIDATE "
        "VERIFICATION PASSED"
    )

    if global_ready:

        print(
            "All configurations are ready "
            "for offline feature ablation."
        )

    else:

        print(
            "Selected configuration passed. "
            "Global verification is still required."
        )

print(
    "\nNo final model selection was performed."
)

print(
    "No deployment approval was granted."
)
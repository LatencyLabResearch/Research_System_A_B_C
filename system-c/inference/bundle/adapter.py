"""Adapter for the existing fitted CU XGBoost pipeline; never fits a model."""
import math
import time


def load_model(artifact, contract):
    import joblib

    pipeline = joblib.load(artifact)
    names = contract["feature_names"]
    if list(getattr(pipeline, "feature_names_in_", [])) != names:
        raise ValueError("fitted pipeline feature order mismatch")
    steps = dict(getattr(pipeline, "named_steps", {}))
    if set(("preprocessor", "model")) - set(steps):
        raise ValueError("fitted preprocessing pipeline is missing")
    estimator = steps["model"]
    if estimator.__class__.__name__ != "XGBRegressor":
        raise ValueError("artifact estimator is not the selected XGBRegressor")
    for key, expected in contract["expected_estimator_params"].items():
        actual = estimator.get_params().get(key)
        if actual != expected:
            raise ValueError(f"fitted estimator parameter mismatch: {key}")

    preprocessor = steps["preprocessor"]
    transforms = {name: transformer for name, transformer, _ in preprocessor.transformers_}
    numeric = transforms.get("numeric")
    categorical = transforms.get("categorical")
    if numeric is None or categorical is None:
        raise ValueError("expected fitted numeric and categorical transforms")
    categorical_names = contract["categorical_features"]
    numeric_names = [name for name in names if name not in categorical_names]
    if list(preprocessor.transformers_[0][2]) != numeric_names:
        raise ValueError("fitted numeric feature order mismatch")
    if numeric.named_steps["imputer"].strategy != "median":
        raise ValueError("unexpected numeric imputation")
    categorical_steps = categorical.named_steps
    if categorical_steps["imputer"].strategy != "most_frequent":
        raise ValueError("unexpected categorical imputation")
    encoder = categorical_steps["encoder"]
    if encoder.__class__.__name__ != "OneHotEncoder" or encoder.handle_unknown != "ignore":
        raise ValueError("unexpected fitted categorical encoder")
    import numpy as np
    if encoder.dtype != np.float32:
        raise ValueError("unexpected fitted one-hot output dtype")
    if list(preprocessor.transformers_[1][2]) != categorical_names:
        raise ValueError("fitted categorical feature order mismatch")
    contract["_categorical_vocabulary"] = {
        name: [str(value) for value in categories]
        for name, categories in zip(categorical_names, encoder.categories_)
    }
    return pipeline


def build_features(context, contract):
    from feature_mapping import build_features as map_features

    return map_features(context, contract)


def _single_finite_nonnegative(value):
    if isinstance(value, (str, bytes, bool)):
        raise ValueError("model must return one finite prediction")
    try:
        values = [float(value)] if isinstance(value, (int, float)) else [float(item) for item in value]
    except (TypeError, ValueError):
        raise ValueError("model must return one finite prediction") from None
    if len(values) != 1 or not math.isfinite(values[0]):
        raise ValueError("model must return one finite prediction")
    # The finalized evaluation code applies np.maximum(prediction, 0.0).
    return max(0.0, values[0])


def predict_ms(model, ordered_features, contract):
    import pandas as pd

    names = contract["feature_names"]
    if list(ordered_features) != names:
        raise ValueError("ordered feature input mismatch")
    frame = pd.DataFrame([[ordered_features[name] for name in names],], columns=names)
    prediction = model.predict(frame)
    return _single_finite_nonnegative(prediction)


def predict_profiled(model, ordered_features, contract):
    """Run the unchanged fitted pipeline and expose honest per-stage timings."""
    import pandas as pd

    total_start = time.perf_counter_ns()
    names = contract["feature_names"]
    validation_start = time.perf_counter_ns()
    if not isinstance(ordered_features, dict) or list(ordered_features) != names:
        raise ValueError("ordered feature input mismatch")
    categorical = set(contract.get("categorical_features", ()))
    for name, value in ordered_features.items():
        if value is None:
            continue
        if name in categorical:
            if not isinstance(value, str) or not value:
                raise ValueError(f"invalid categorical feature value: {name}")
        elif isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"invalid numeric feature value: {name}")
        elif not math.isfinite(float(value)):
            raise ValueError(f"non-finite feature value: {name}")
    validation_ms = (time.perf_counter_ns() - validation_start) / 1e6
    frame_start = time.perf_counter_ns()
    frame = pd.DataFrame([[ordered_features[name] for name in names]], columns=names)
    dataframe_ms = (time.perf_counter_ns() - frame_start) / 1e6

    # Split only the already-fitted objects for measurement. The same fitted
    # transforms and estimator are invoked in the same order as Pipeline.predict.
    steps = model.named_steps
    transform_start = time.perf_counter_ns()
    transformed = steps["preprocessor"].transform(frame)
    preprocessing_ms = (time.perf_counter_ns() - transform_start) / 1e6
    predict_start = time.perf_counter_ns()
    result = steps["model"].predict(transformed)
    prediction_ms = (time.perf_counter_ns() - predict_start) / 1e6
    output_start = time.perf_counter_ns()
    value = _single_finite_nonnegative(result)
    output_ms = (time.perf_counter_ns() - output_start) / 1e6
    return value, {
        "feature_validation_ms": validation_ms,
        "dataframe_build_ms": dataframe_ms,
        "preprocessing_ms": preprocessing_ms,
        "estimator_prediction_ms": prediction_ms,
        "output_validation_ms": output_ms,
        "inference_ms": (time.perf_counter_ns() - total_start) / 1e6,
    }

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


def validate_ordered_features(ordered_features, contract):
    """Validate one already mapped feature row without changing its values/order."""
    names = contract["feature_names"]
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
    return ordered_features


def _dataframe(ordered_features, contract):
    import pandas as pd

    names = contract["feature_names"]
    if not isinstance(ordered_features, dict) or list(ordered_features) != names:
        raise ValueError("ordered feature input mismatch")
    return pd.DataFrame([[ordered_features[name] for name in names]], columns=names)


def _install_timing_wrapper(instance, method_name, samples):
    """Temporarily time an existing fitted component method, then restore it."""
    namespace = getattr(instance, "__dict__", None)
    if namespace is None:
        raise TypeError("fitted component does not support temporary timing wrapper")
    had_override = method_name in namespace
    previous_override = namespace.get(method_name)
    original = getattr(instance, method_name)

    def timed(*args, **kwargs):
        started = time.perf_counter_ns()
        try:
            return original(*args, **kwargs)
        finally:
            samples.append((time.perf_counter_ns()-started)/1e6)

    setattr(instance, method_name, timed)

    def restore():
        if had_override:
            setattr(instance, method_name, previous_override)
        else:
            delattr(instance, method_name)

    return restore


def predict_pipeline_profiled(model, ordered_features, contract, *, validate=True):
    """Time the reference fitted Pipeline.predict route without splitting it."""
    total_start = time.perf_counter_ns()
    validation_ms = None
    if validate:
        validation_start = time.perf_counter_ns()
        validate_ordered_features(ordered_features, contract)
        validation_ms = (time.perf_counter_ns() - validation_start) / 1e6
    frame_start = time.perf_counter_ns()
    frame = _dataframe(ordered_features, contract)
    dataframe_ms = (time.perf_counter_ns() - frame_start) / 1e6
    steps = getattr(model, "named_steps", {})
    transform_samples, estimator_samples = [], []
    restores = []
    instrumented = False
    try:
        restores.append(_install_timing_wrapper(
            steps["preprocessor"], "transform", transform_samples))
        restores.append(_install_timing_wrapper(
            steps["model"], "predict", estimator_samples))
        instrumented = True
    except Exception:
        for restore in reversed(restores):
            restore()
        restores = []
    predict_start = time.perf_counter_ns()
    try:
        result = model.predict(frame)
    finally:
        for restore in reversed(restores):
            restore()
    pipeline_predict_ms = (time.perf_counter_ns() - predict_start) / 1e6
    output_start = time.perf_counter_ns()
    value = _single_finite_nonnegative(result)
    output_ms = (time.perf_counter_ns() - output_start) / 1e6
    timings = {
        "dataframe_build_ms": dataframe_ms,
        "pipeline_predict_ms": pipeline_predict_ms,
        "output_validation_ms": output_ms,
        "inference_ms": (time.perf_counter_ns() - total_start) / 1e6,
    }
    if validation_ms is not None:
        timings["feature_validation_ms"] = validation_ms
    if instrumented and transform_samples and estimator_samples:
        timings["preprocessing_ms"] = sum(transform_samples)
        timings["estimator_prediction_ms"] = sum(estimator_samples)
    return value, timings


def predict_profiled(model, ordered_features, contract):
    """Run candidate split-stage prediction using the same fitted components."""
    total_start = time.perf_counter_ns()
    validation_start = time.perf_counter_ns()
    validate_ordered_features(ordered_features, contract)
    validation_ms = (time.perf_counter_ns() - validation_start) / 1e6
    frame_start = time.perf_counter_ns()
    frame = _dataframe(ordered_features, contract)
    dataframe_ms = (time.perf_counter_ns() - frame_start) / 1e6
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

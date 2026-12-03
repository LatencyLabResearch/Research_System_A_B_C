
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from xgboost import XGBRegressor

from request_ml_config import (
    CATEGORICAL_FEATURES,
    RANDOM_STATE,
)


def build_preprocessor(features):

    categorical = [
        feature
        for feature in features
        if feature in CATEGORICAL_FEATURES
    ]

    numerical = [
        feature
        for feature in features
        if feature not in categorical
    ]

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median"),
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            ),
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore",
                dtype=np.float32,
            ),
        ),
    ])

    return ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numerical,
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical,
        ),
    ])


def get_models():

    return {

        "dummy": DummyRegressor(
            strategy="median",
        ),

        "linear_regression": LinearRegression(),

        "random_forest": RandomForestRegressor(
            n_estimators=60,
            max_depth=10,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=2,
        ),

        "xgboost": XGBRegressor(
            objective="reg:squarederror",
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=2,
        ),
    }


def build_pipeline(features, model):

    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(features),
        ),
        (
            "model",
            model,
        ),
    ])


def calculate_metrics(y_true, y_pred):

    y_pred = np.maximum(
        np.asarray(y_pred),
        0,
    )

    return {
        "mae": float(
            mean_absolute_error(
                y_true,
                y_pred,
            )
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(
                    y_true,
                    y_pred,
                )
            )
        ),

        "r2": float(
            r2_score(
                y_true,
                y_pred,
            )
        ),
    }

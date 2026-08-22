"""Preprocessing pipelines for all regression models."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler


POLYNOMIAL_NUMERIC_CANDIDATES = [
    "dep_delay",
    "distance",
    "crs_elapsed_time",
    "departure_hour",
    "scheduled_arrival_hour",
    "scheduled_speed_mph",
]


def split_feature_types(x: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return numeric and categorical feature names."""
    numeric_features = x.select_dtypes(include="number").columns.tolist()
    categorical_features = [
        col for col in x.columns if col not in numeric_features
    ]
    return numeric_features, categorical_features


def build_preprocessor(x: pd.DataFrame, scale_numeric: bool = True) -> ColumnTransformer:
    """Build a ColumnTransformer fitted only inside model pipelines."""
    numeric_features, categorical_features = split_feature_types(x)

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )


def build_polynomial_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    """Build a polynomial preprocessor without expanding one-hot categories."""
    numeric_features, categorical_features = split_feature_types(x)
    polynomial_features = [
        feature for feature in POLYNOMIAL_NUMERIC_CANDIDATES if feature in numeric_features
    ]
    remaining_numeric_features = [
        feature for feature in numeric_features if feature not in polynomial_features
    ]

    polynomial_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("polynomial_numeric", polynomial_pipeline, polynomial_features),
            ("numeric", numeric_pipeline, remaining_numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )

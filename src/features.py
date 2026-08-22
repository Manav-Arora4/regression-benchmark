"""Leakage-safe feature engineering and selection."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from src.config import ID_LIKE_COLUMNS, LEAKAGE_COLUMNS, TARGET_COLUMN


def _first_existing(columns: Iterable[str], candidates: Iterable[str]) -> str | None:
    available = set(columns)
    for candidate in candidates:
        if candidate in available:
            return candidate
    return None


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create departure-time features known before or at departure."""
    engineered = df.copy()

    dep_time_col = _first_existing(
        engineered.columns,
        ["crs_dep_time", "dep_time", "scheduled_dep_time"],
    )
    if dep_time_col:
        dep_time = pd.to_numeric(engineered[dep_time_col], errors="coerce")
        engineered["departure_hour"] = (dep_time // 100).clip(0, 23)

    crs_arr_col = _first_existing(
        engineered.columns,
        ["crs_arr_time", "scheduled_arr_time"],
    )
    if crs_arr_col:
        crs_arr_time = pd.to_numeric(engineered[crs_arr_col], errors="coerce")
        engineered["scheduled_arrival_hour"] = (crs_arr_time // 100).clip(0, 23)

    month_col = _first_existing(engineered.columns, ["month"])
    if month_col:
        engineered["month"] = pd.to_numeric(engineered[month_col], errors="coerce")

    day_col = _first_existing(engineered.columns, ["day_of_week", "dayofweek"])
    if day_col:
        day_values = pd.to_numeric(engineered[day_col], errors="coerce")
        engineered["day_of_week"] = day_values
        engineered["is_weekend"] = day_values.isin([6, 7]).astype(int)

    return engineered


def add_duration_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create scheduled-duration features that do not use actual arrival data."""
    engineered = df.copy()

    elapsed_col = _first_existing(
        engineered.columns,
        ["crs_elapsed_time", "scheduled_elapsed_time"],
    )
    if elapsed_col:
        engineered["scheduled_duration_minutes"] = pd.to_numeric(
            engineered[elapsed_col],
            errors="coerce",
        )

    distance_col = _first_existing(engineered.columns, ["distance"])
    duration_col = "scheduled_duration_minutes"
    if distance_col and duration_col in engineered.columns:
        distance = pd.to_numeric(engineered[distance_col], errors="coerce")
        duration_hours = engineered[duration_col] / 60
        engineered["scheduled_speed_mph"] = distance / duration_hours.replace(0, np.nan)

    return engineered


def add_route_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create route identifiers from origin and destination airports."""
    engineered = df.copy()
    origin_col = _first_existing(engineered.columns, ["origin", "origin_airport"])
    dest_col = _first_existing(engineered.columns, ["dest", "destination", "dest_airport"])

    if origin_col and dest_col:
        engineered["route"] = (
            engineered[origin_col].astype(str).str.upper()
            + "_"
            + engineered[dest_col].astype(str).str.upper()
        )

    return engineered


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all leakage-safe feature engineering steps."""
    engineered = add_time_features(df)
    engineered = add_duration_features(engineered)
    engineered = add_route_features(engineered)
    return engineered


def remove_leakage_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove target leakage and high-cardinality ID-like columns when present."""
    blocked = {col for col in LEAKAGE_COLUMNS.union(ID_LIKE_COLUMNS) if col in df.columns}
    return df.drop(columns=sorted(blocked), errors="ignore")


def remove_constant_features(df: pd.DataFrame) -> pd.DataFrame:
    """Drop columns with one or fewer unique non-null values."""
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=True) <= 1]
    return df.drop(columns=constant_cols), constant_cols


def remove_highly_correlated_features(
    df: pd.DataFrame,
    threshold: float = 0.95,
) -> tuple[pd.DataFrame, list[str]]:
    """Remove one feature from highly correlated numeric feature pairs."""
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        return df, []

    corr = numeric.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    return df.drop(columns=to_drop), to_drop


def build_feature_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return leakage-safe feature matrix and target vector."""
    if TARGET_COLUMN not in df.columns:
        raise KeyError(f"Missing target column: {TARGET_COLUMN}")

    engineered = engineer_features(df)
    y = engineered[TARGET_COLUMN].copy()
    x = remove_leakage_columns(engineered)
    x = x.drop(columns=[TARGET_COLUMN], errors="ignore")
    x, _ = remove_constant_features(x)
    return x, y


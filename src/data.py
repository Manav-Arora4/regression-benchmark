"""Data loading and cleaning helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import DEFAULT_DATA_PATH, DROP_ALWAYS, TARGET_COLUMN


def resolve_data_path(path: str | Path | None = None) -> Path:
    """Return the configured local dataset path."""
    if path is not None:
        return Path(path)

    env_path = os.getenv("FLIGHT_DATA_PATH")
    if env_path:
        return Path(env_path)

    return DEFAULT_DATA_PATH


def load_flight_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the flight delay dataset from CSV or Parquet."""
    data_path = resolve_data_path(path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Download it from Kaggle and place "
            "the CSV in data/flight_data_2024.csv, or set FLIGHT_DATA_PATH."
        )

    suffix = data_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(data_path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(data_path)

    raise ValueError(f"Unsupported dataset format: {suffix}")


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize columns to snake_case-like names without changing semantics."""
    cleaned = df.copy()
    cleaned.columns = (
        cleaned.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace(".", "_", regex=False)
    )
    return cleaned


def drop_unnecessary_columns(
    df: pd.DataFrame,
    extra_columns: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Drop unnamed, empty, and caller-specified columns when present."""
    columns = set(DROP_ALWAYS)
    if extra_columns:
        columns.update(col.lower() for col in extra_columns)

    to_drop = [col for col in df.columns if col.lower() in columns]
    return df.drop(columns=to_drop, errors="ignore")


def clean_flight_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply conservative cleaning before modeling."""
    cleaned = normalize_column_names(df)
    cleaned = drop_unnecessary_columns(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    if "fl_date" in cleaned.columns:
        cleaned["fl_date"] = pd.to_datetime(cleaned["fl_date"], errors="coerce")

    if TARGET_COLUMN not in cleaned.columns:
        raise KeyError(
            f"Expected target column '{TARGET_COLUMN}' after column normalization."
        )

    cleaned[TARGET_COLUMN] = pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce")
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).reset_index(drop=True)
    return cleaned


def summarize_dataframe(df: pd.DataFrame) -> dict[str, object]:
    """Return high-level data quality information for notebooks."""
    return {
        "shape": df.shape,
        "duplicated_rows": int(df.duplicated().sum()),
        "missing_values": df.isna().sum().sort_values(ascending=False),
        "dtypes": df.dtypes,
        "numeric_summary": df.describe(include="number").T,
    }

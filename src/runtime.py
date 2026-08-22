"""Runtime helpers for repeatable notebook execution."""

from __future__ import annotations

import os

import pandas as pd

from src.config import RANDOM_STATE


def sample_for_runtime(
    df: pd.DataFrame,
    env_var: str = "TRAIN_SAMPLE_SIZE",
) -> pd.DataFrame:
    """Optionally sample rows for fast notebook smoke tests.

    When the environment variable is unset, the full dataset is returned.
    """
    sample_size = os.getenv(env_var)
    if not sample_size:
        return df

    n_rows = int(sample_size)
    if n_rows <= 0 or n_rows >= len(df):
        return df

    return df.sample(n=n_rows, random_state=RANDOM_STATE).reset_index(drop=True)


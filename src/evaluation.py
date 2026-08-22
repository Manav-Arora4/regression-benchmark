"""Model evaluation helpers."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score


@dataclass
class EvaluationResult:
    """Container for regression metrics and runtime measurements."""

    model: str
    mae: float
    mse: float
    rmse: float
    r2: float
    adjusted_r2: float
    cv_rmse_mean: float | None
    cv_rmse_std: float | None
    train_time_seconds: float
    prediction_time_seconds: float


def adjusted_r2_score(r2: float, n_samples: int, n_features: int) -> float:
    """Compute adjusted R squared when enough samples are available."""
    denominator = n_samples - n_features - 1
    if denominator <= 0:
        return float("nan")
    return 1 - (1 - r2) * (n_samples - 1) / denominator


def regression_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    n_features: int,
) -> dict[str, float]:
    """Calculate standard regression metrics."""
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2,
        "adjusted_r2": adjusted_r2_score(r2, len(y_true), n_features),
    }


def evaluate_pipeline(
    model_name: str,
    pipeline,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    cv: int = 5,
) -> tuple[object, EvaluationResult, np.ndarray]:
    """Fit, predict, cross-validate, and evaluate one model pipeline."""
    start = time.perf_counter()
    pipeline.fit(x_train, y_train)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    predictions = pipeline.predict(x_test)
    prediction_time = time.perf_counter() - start

    scores = None
    if cv and cv > 1:
        splitter = KFold(n_splits=cv, shuffle=True, random_state=42)
        scores = cross_val_score(
            pipeline,
            x_train,
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=splitter,
            n_jobs=-1,
        )

    metrics = regression_metrics(y_test, predictions, x_test.shape[1])
    result = EvaluationResult(
        model=model_name,
        cv_rmse_mean=float(-scores.mean()) if scores is not None else None,
        cv_rmse_std=float(scores.std()) if scores is not None else None,
        train_time_seconds=train_time,
        prediction_time_seconds=prediction_time,
        **metrics,
    )
    return pipeline, result, predictions


def results_to_frame(results: list[EvaluationResult]) -> pd.DataFrame:
    """Convert evaluation dataclasses to a sorted comparison table."""
    frame = pd.DataFrame([result.__dict__ for result in results])
    return frame.sort_values("rmse").reset_index(drop=True)


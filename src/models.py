"""Regression model definitions and shared training helpers."""

from __future__ import annotations

from typing import Any

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import RANDOM_STATE
from src.preprocessing import build_polynomial_preprocessor, build_preprocessor


def _optional_model(import_path: str, class_name: str, **kwargs: Any) -> Any | None:
    """Instantiate optional third-party estimators when installed."""
    try:
        module = __import__(import_path, fromlist=[class_name])
        model_class = getattr(module, class_name)
        return model_class(**kwargs)
    except ImportError:
        return None


def get_regressors() -> dict[str, object]:
    """Return all requested regressors with reproducible default settings."""
    models: dict[str, object] = {
        "Linear Regression": LinearRegression(),
        "Polynomial Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Lasso Regression": Lasso(
            alpha=0.01,
            max_iter=3000,
            tol=1e-3,
            selection="random",
            random_state=RANDOM_STATE,
        ),
        "ElasticNet": ElasticNet(
            alpha=0.01,
            l1_ratio=0.5,
            max_iter=3000,
            tol=1e-3,
            selection="random",
            random_state=RANDOM_STATE,
        ),
        "Decision Tree Regressor": DecisionTreeRegressor(
            max_depth=12,
            min_samples_leaf=20,
            random_state=RANDOM_STATE,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200,
            max_depth=None,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            subsample=0.1,
            random_state=RANDOM_STATE,
        ),
    }

    optional_models = {
        "XGBoost Regressor": _optional_model(
            "xgboost",
            "XGBRegressor",
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM Regressor": _optional_model(
            "lightgbm",
            "LGBMRegressor",
            n_estimators=300,
            learning_rate=0.05,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
        "CatBoost Regressor": _optional_model(
            "catboost",
            "CatBoostRegressor",
            iterations=300,
            learning_rate=0.05,
            depth=6,
            loss_function="RMSE",
            thread_count=-1,
            random_seed=RANDOM_STATE,
            verbose=False,
        ),
    }
    models.update({name: model for name, model in optional_models.items() if model is not None})
    return models


def build_model_pipeline(model: object, x, scale_numeric: bool = True) -> Pipeline:
    """Combine preprocessing and estimator into one leakage-safe pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(x, scale_numeric=scale_numeric)),
            ("model", model),
        ]
    )


def build_polynomial_model_pipeline(x) -> Pipeline:
    """Build polynomial regression with expansion restricted to numeric features."""
    return Pipeline(
        steps=[
            ("preprocessor", build_polynomial_preprocessor(x)),
            ("model", LinearRegression()),
        ]
    )


def tree_model_names() -> set[str]:
    """Return model names that support feature-importance style diagnostics."""
    return {
        "Decision Tree Regressor",
        "Random Forest Regressor",
        "Gradient Boosting Regressor",
        "XGBoost Regressor",
        "LightGBM Regressor",
        "CatBoost Regressor",
    }

"""Generate the project notebooks from reusable cell definitions."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = ROOT / "notebooks"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip().splitlines(True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.strip().splitlines(True),
    }


def write_notebook(path: Path, title: str, objective: str, body_cells: list[dict]) -> None:
    cells = [
        md(f"# {title}\n\n## Introduction\n\nThis notebook is part of the Flight Delay Prediction regression workflow.\n\n## Objective\n\n{objective}"),
        code(
            """
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd().resolve().parent if Path.cwd().name == "notebooks" else Path.cwd().resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import RANDOM_STATE, TARGET_COLUMN
from src.visualization import set_plot_style

set_plot_style()
pd.set_option("display.max_columns", 120)
"""
        ),
    ]
    cells.extend(body_cells)
    cells.append(md("## Conclusions\n\nSummarize the main observations from this notebook after running the cells on the local dataset."))

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")


def load_clean_cells() -> list[dict]:
    return [
        md("## Code\n\nLoad the raw Kaggle file and apply the shared cleaning routine."),
        code(
            """
from src.data import clean_flight_data, load_flight_data, summarize_dataframe

raw_df = load_flight_data()
df = clean_flight_data(raw_df)
summary = summarize_dataframe(df)

display(df.head())
print(f"Shape: {df.shape}")
display(summary["missing_values"].head(20))
display(summary["numeric_summary"].head(20))
"""
        ),
        md("## Explanation\n\nThe cleaning function normalizes column names, removes duplicate rows, drops unnamed columns, and ensures `arr_delay` is numeric. Rows without a target value are removed because they cannot be used for supervised regression."),
    ]


def model_cells(model_name: str, estimator_key: str, cv: int = 5) -> list[dict]:
    slug = model_name.lower().replace(" ", "_").replace("-", "_")
    return [
        md("## Code\n\nTrain this model using the shared leakage-safe feature matrix, train/test split, preprocessing pipeline, and evaluation helper."),
        code(
            f"""
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split

from src.config import MODELS_DIR, PROCESSED_DATA_PATH, RESULTS_PATH, TEST_SIZE
from src.data import clean_flight_data, load_flight_data
from src.evaluation import evaluate_pipeline
from src.features import build_feature_target
from src.models import build_model_pipeline, build_polynomial_model_pipeline, get_regressors
from src.runtime import sample_for_runtime
from src.visualization import plot_actual_vs_predicted, plot_residuals, save_figure

df = sample_for_runtime(clean_flight_data(load_flight_data()))
x, y = build_feature_target(df)

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

regressors = get_regressors()
if "{estimator_key}" not in regressors:
    raise ImportError("{estimator_key} is unavailable. Install the matching package from requirements.txt.")

pipeline = (
    build_polynomial_model_pipeline(x_train)
    if "{estimator_key}" == "Polynomial Regression"
    else build_model_pipeline(regressors["{estimator_key}"], x_train)
)
fitted_pipeline, result, predictions = evaluate_pipeline(
    "{model_name}",
    pipeline,
    x_train,
    x_test,
    y_train,
    y_test,
    cv={cv},
)

result_frame = pd.DataFrame([result.__dict__])
display(result_frame)

MODELS_DIR.mkdir(exist_ok=True)
model_path = MODELS_DIR / "{slug}.joblib"
joblib.dump(fitted_pipeline, model_path)

if RESULTS_PATH.exists():
    previous = pd.read_csv(RESULTS_PATH)
    previous = previous[previous["model"] != "{model_name}"]
    result_frame = pd.concat([previous, result_frame], ignore_index=True)

result_frame.to_csv(RESULTS_PATH, index=False)
print(f"Saved model to {{model_path}}")
print(f"Updated results at {{RESULTS_PATH}}")
"""
        ),
        md("## Visualizations\n\nInspect prediction fit and residual behavior."),
        code(
            f"""
plot_actual_vs_predicted(y_test, predictions, "{model_name}: Actual vs Predicted", save_name="{slug}_actual_vs_predicted.png")
plot_residuals(y_test, predictions, "{model_name}", save_name="{slug}_residuals.png")

estimator = fitted_pipeline.named_steps["model"]
if hasattr(estimator, "feature_importances_"):
    feature_names = fitted_pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pd.Series(estimator.feature_importances_, index=feature_names)
    top_importances = importances.sort_values(ascending=False).head(20)
    plt.figure(figsize=(10, 7))
    sns.barplot(x=top_importances.values, y=top_importances.index, color="#2b5c8f")
    plt.title("{model_name}: Top Feature Importances", fontsize=13, fontweight="bold")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    save_figure("{slug}_feature_importance.png")

plt.show()
"""
        ),
        md("## Explanation\n\nThe preprocessing steps are fitted inside the pipeline on `x_train` only. The test set remains untouched until final prediction, preventing preprocessing leakage."),
    ]


def main() -> None:
    NOTEBOOK_DIR.mkdir(exist_ok=True)

    notebooks: list[tuple[str, str, str, list[dict]]] = [
        (
            "01_Data_Loading.ipynb",
            "01 Data Loading",
            "Load the local flight dataset and inspect its basic structure before making any transformations.",
            [
                md("## Code\n\nLoad the dataset and inspect the first rows, shape, column types, and summary statistics."),
                code(
                    """
from src.data import load_flight_data

df = load_flight_data()

display(df.head())
print(f"Shape: {df.shape}")
display(df.info())
display(df.dtypes)
display(df.describe(include="all").T.head(50))
"""
                ),
                md("## Explanation\n\nThis first pass confirms that the file can be read successfully and identifies the column names available for cleaning, feature engineering, and leakage review."),
            ],
        ),
        (
            "02_Data_Cleaning.ipynb",
            "02 Data Cleaning",
            "Check data quality, handle missing target values, remove duplicates, correct basic types, and save a cleaned working file.",
            load_clean_cells()
            + [
                code(
                    """
from src.config import PROCESSED_DATA_PATH

PROCESSED_DATA_PATH.parent.mkdir(exist_ok=True)
df.to_csv(PROCESSED_DATA_PATH, index=False)
print(f"Saved cleaned data to {PROCESSED_DATA_PATH}")
"""
                ),
            ],
        ),
        (
            "03_EDA.ipynb",
            "03 Exploratory Data Analysis",
            "Explore the target, numeric and categorical predictors, relationships, outliers, correlations, and multicollinearity.",
            load_clean_cells()
            + [
                md("## Visualizations\n\nAnalyze the target distribution, numerical distributions, categorical frequencies, outliers, correlations, and VIF."),
                code(
                    """
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.visualization import plot_correlation_heatmap, plot_target_distribution

plot_target_distribution(df, TARGET_COLUMN, save_name="target_distribution.png")
plt.show()

numeric_cols = df.select_dtypes(include="number").columns.drop(TARGET_COLUMN, errors="ignore")
sample_numeric = numeric_cols[:8]
df[sample_numeric].hist(figsize=(14, 10), bins=30)
plt.tight_layout()
plt.show()

if len(sample_numeric) > 0:
    plt.figure(figsize=(14, 5))
    sns.boxplot(data=df[sample_numeric], orient="h")
    plt.title("Numerical Feature Boxplots")
    plt.tight_layout()
    plt.show()

skewness = df[numeric_cols].skew(numeric_only=True).sort_values(key=lambda s: s.abs(), ascending=False)
display(skewness.head(20).to_frame("skewness"))

plot_correlation_heatmap(df, save_name="correlation_heatmap.png")
plt.show()

categorical_cols = df.select_dtypes(exclude="number").columns
for col in categorical_cols[:6]:
    display(df[col].value_counts(dropna=False).head(15).to_frame("count"))
    plt.figure(figsize=(10, 4))
    sns.countplot(data=df, y=col, order=df[col].value_counts().head(15).index)
    plt.title(f"Top values for {col}")
    plt.tight_layout()
    plt.show()

for col in sample_numeric[:4]:
    plt.figure(figsize=(6, 4))
    sns.scatterplot(data=df.sample(min(5000, len(df)), random_state=RANDOM_STATE), x=col, y=TARGET_COLUMN, alpha=0.3)
    plt.title(f"{col} vs {TARGET_COLUMN}")
    plt.tight_layout()
    plt.show()

q1 = df[TARGET_COLUMN].quantile(0.25)
q3 = df[TARGET_COLUMN].quantile(0.75)
iqr = q3 - q1
outlier_mask = (df[TARGET_COLUMN] < q1 - 1.5 * iqr) | (df[TARGET_COLUMN] > q3 + 1.5 * iqr)
print(f"IQR target outliers: {outlier_mask.sum():,}")

z_scores = np.abs(stats.zscore(df[[TARGET_COLUMN]].dropna()))
print(f"Z-score target outliers above 3 std: {(z_scores > 3).sum():,}")

vif_cols = numeric_cols[:12]
vif_data = df[vif_cols].dropna()
if len(vif_cols) > 1 and len(vif_data) > 0:
    vif_frame = pd.DataFrame({
        "feature": vif_cols,
        "vif": [variance_inflation_factor(vif_data.values, i) for i in range(len(vif_cols))],
    })
    display(vif_frame.sort_values("vif", ascending=False))
"""
                ),
                md("## Explanation\n\nEDA is intentionally broad here: it helps identify distribution shape, heavy tails, sparse categories, feature relationships, and multicollinearity risks before modeling."),
            ],
        ),
        (
            "04_Feature_Engineering.ipynb",
            "04 Feature Engineering",
            "Create leakage-safe features available before or at departure and document why each feature is valid.",
            load_clean_cells()
            + [
                md("## Code\n\nCreate scheduled time, duration, route, and calendar-derived features."),
                code(
                    """
from src.config import FEATURE_MATRIX_PATH
from src.features import build_feature_target, engineer_features, remove_leakage_columns

engineered_df = engineer_features(df)
display(engineered_df.head())

x, y = build_feature_target(df)
feature_matrix = x.copy()
feature_matrix[TARGET_COLUMN] = y
FEATURE_MATRIX_PATH.parent.mkdir(exist_ok=True)
feature_matrix.to_csv(FEATURE_MATRIX_PATH, index=False)

print(f"Feature matrix shape: {x.shape}")
print(f"Saved feature matrix to {FEATURE_MATRIX_PATH}")
display(x.head())
"""
                ),
                md("## Explanation\n\nEngineered features include departure hour, scheduled arrival hour, month, day of week, weekend indicator, scheduled duration, scheduled speed, and route when the required raw columns exist. These features are valid because they are based on schedule, calendar, airport, carrier, and distance information known before arrival."),
            ],
        ),
        (
            "05_Preprocessing.ipynb",
            "05 Preprocessing",
            "Build the leakage-safe feature matrix, select features, split the data, and demonstrate the shared preprocessing pipeline.",
            load_clean_cells()
            + [
                md("## Code\n\nRemove leakage, constant features, highly correlated numeric features, then create the train/test split and preprocessing transformer."),
                code(
                    """
from sklearn.model_selection import train_test_split

from src.config import TEST_SIZE
from src.features import (
    build_feature_target,
    remove_constant_features,
    remove_highly_correlated_features,
)
from src.preprocessing import build_preprocessor, split_feature_types

x, y = build_feature_target(df)
x, constant_features = remove_constant_features(x)
x, correlated_features = remove_highly_correlated_features(x)

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
)

numeric_features, categorical_features = split_feature_types(x_train)
preprocessor = build_preprocessor(x_train)
preprocessor.fit(x_train)

print(f"Train shape: {x_train.shape}")
print(f"Test shape: {x_test.shape}")
print(f"Numeric features: {len(numeric_features)}")
print(f"Categorical features: {len(categorical_features)}")
print(f"Removed constant features: {constant_features}")
print(f"Removed highly correlated features: {correlated_features}")
"""
                ),
                md("## Explanation\n\n`ColumnTransformer` applies median imputation and scaling to numeric columns, plus most-frequent imputation and one-hot encoding to categorical columns. In model notebooks this transformer is fitted inside a pipeline using training data only."),
            ],
        ),
        ("06_Linear_Regression.ipynb", "06 Linear Regression", "Train and evaluate a Linear Regression baseline.", model_cells("Linear Regression", "Linear Regression")),
        ("07_Polynomial_Regression.ipynb", "07 Polynomial Regression", "Train and evaluate Polynomial Regression with degree-two feature expansion.", model_cells("Polynomial Regression", "Polynomial Regression", cv=3)),
        ("08_Ridge_Regression.ipynb", "08 Ridge Regression", "Train and evaluate Ridge Regression with L2 regularization.", model_cells("Ridge Regression", "Ridge Regression")),
        ("09_Lasso_Regression.ipynb", "09 Lasso Regression", "Train and evaluate Lasso Regression with L1 regularization.", model_cells("Lasso Regression", "Lasso Regression", cv=3)),
        ("10_ElasticNet.ipynb", "10 ElasticNet", "Train and evaluate ElasticNet with combined L1 and L2 regularization.", model_cells("ElasticNet", "ElasticNet", cv=3)),
        ("11_Decision_Tree.ipynb", "11 Decision Tree", "Train and evaluate a Decision Tree Regressor.", model_cells("Decision Tree Regressor", "Decision Tree Regressor")),
        ("12_Random_Forest.ipynb", "12 Random Forest", "Train and evaluate a Random Forest Regressor.", model_cells("Random Forest Regressor", "Random Forest Regressor", cv=3)),
        ("13_Gradient_Boosting.ipynb", "13 Gradient Boosting", "Train and evaluate a Gradient Boosting Regressor.", model_cells("Gradient Boosting Regressor", "Gradient Boosting Regressor", cv=1)),
        ("14_XGBoost.ipynb", "14 XGBoost", "Train and evaluate an XGBoost Regressor.", model_cells("XGBoost Regressor", "XGBoost Regressor", cv=3)),
        ("15_LightGBM.ipynb", "15 LightGBM", "Train and evaluate a LightGBM Regressor.", model_cells("LightGBM Regressor", "LightGBM Regressor", cv=3)),
        ("16_CatBoost.ipynb", "16 CatBoost", "Train and evaluate a CatBoost Regressor.", model_cells("CatBoost Regressor", "CatBoost Regressor", cv=3)),
        (
            "17_Model_Comparison.ipynb",
            "17 Model Comparison",
            "Compare all algorithms by predictive performance, generalization, runtime, and production suitability.",
            [
                md("## Code\n\nLoad the accumulated model results table produced by notebooks 06 through 16."),
                code(
                    """
from src.config import RESULTS_PATH
from src.visualization import save_figure

if not RESULTS_PATH.exists():
    raise FileNotFoundError("Run notebooks 06 through 16 first to generate models/model_results.csv")

results = pd.read_csv(RESULTS_PATH).sort_values("rmse").reset_index(drop=True)
display(results)
"""
                ),
                md("## Visualizations\n\nCompare error, fit quality, and runtime across algorithms."),
                code(
                    """
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
palette = sns.color_palette("viridis", len(results))

sns.barplot(data=results, x="rmse", y="model", ax=axes[0], palette=palette)
axes[0].set_title("Test RMSE by Model (Lower is Better)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("RMSE (minutes)")

sns.barplot(data=results, x="r2", y="model", ax=axes[1], palette=palette)
axes[1].set_title("Test R² by Model (Higher is Better)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("R² Score")

sns.barplot(data=results, x="train_time_seconds", y="model", ax=axes[2], palette=palette)
axes[2].set_title("Training Time in Seconds (Log Scale)", fontsize=12, fontweight="bold")
axes[2].set_xlabel("Seconds")
axes[2].set_xscale("log")

plt.tight_layout()
save_figure("model_comparison_metrics_runtime.png")
plt.show()

display(results[["model", "mae", "rmse", "r2", "cv_rmse_mean", "train_time_seconds", "prediction_time_seconds"]])
"""
                ),
                md("## Explanation\n\nUse this notebook to discuss the best-performing model, the model with the strongest cross-validation behavior, the fastest model, and the practical production tradeoff. Linear models are useful baselines and are easier to interpret, while tree ensembles often capture non-linear route, carrier, time, and distance interactions."),
            ],
        ),
    ]

    for filename, title, objective, cells in notebooks:
        write_notebook(NOTEBOOK_DIR / filename, title, objective, cells)


if __name__ == "__main__":
    main()

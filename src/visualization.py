"""Plotting utilities for EDA and regression diagnostics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR


def set_plot_style() -> None:
    """Apply a consistent plotting style."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["font.size"] = 11


def save_figure(filename: str) -> None:
    """Save the current matplotlib figure to the figures directory."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / filename
    plt.savefig(out_path, bbox_inches="tight")
    print(f"Saved figure: {out_path}")


def plot_target_distribution(df: pd.DataFrame, target: str, save_name: str | None = None) -> None:
    """Plot target histogram, KDE, and boxplot."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(df[target], kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].set_title(f"{target} Distribution & KDE", fontsize=13, fontweight="bold")
    axes[0].set_xlabel(target)
    axes[0].set_ylabel("Count")

    sns.boxplot(x=df[target], ax=axes[1], color="#e07a5f")
    axes[1].set_title(f"{target} Boxplot (Outliers)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel(target)
    plt.tight_layout()
    if save_name:
        save_figure(save_name)


def plot_correlation_heatmap(df: pd.DataFrame, max_features: int = 25, save_name: str | None = None) -> None:
    """Plot a numeric correlation heatmap."""
    numeric = df.select_dtypes(include="number")
    if numeric.shape[1] > max_features:
        numeric = numeric.iloc[:, :max_features]
    plt.figure(figsize=(12, 9))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, annot=False)
    plt.title("Numeric Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_name:
        save_figure(save_name)


def plot_actual_vs_predicted(y_true, y_pred, title: str, save_name: str | None = None) -> None:
    """Plot observed versus predicted arrival delay."""
    plt.figure(figsize=(7, 6))
    sns.scatterplot(x=y_true, y=y_pred, alpha=0.25, color="#2a9d8f")
    lower = min(float(y_true.min()), float(y_pred.min()))
    upper = max(float(y_true.max()), float(y_pred.max()))
    plt.plot([lower, upper], [lower, upper], color="#e76f51", linestyle="--", linewidth=2, label="Identity (y=x)")
    plt.xlabel("Actual Arrival Delay (minutes)", fontsize=11)
    plt.ylabel("Predicted Arrival Delay (minutes)", fontsize=11)
    plt.title(title, fontsize=13, fontweight="bold")
    plt.legend()
    plt.tight_layout()
    if save_name:
        save_figure(save_name)


def plot_residuals(y_true, y_pred, title: str, save_name: str | None = None) -> None:
    """Plot residuals against predictions and residual distribution."""
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.scatterplot(x=y_pred, y=residuals, alpha=0.25, ax=axes[0], color="#457b9d")
    axes[0].axhline(0, color="#e63946", linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("Predicted Arrival Delay (minutes)", fontsize=11)
    axes[0].set_ylabel("Residual (Actual - Predicted)", fontsize=11)
    axes[0].set_title(f"{title}: Residuals vs Fitted", fontsize=13, fontweight="bold")

    sns.histplot(residuals, kde=True, ax=axes[1], color="#1d3557")
    axes[1].set_xlabel("Residual (minutes)", fontsize=11)
    axes[1].set_title(f"{title}: Residual Distribution", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_name:
        save_figure(save_name)



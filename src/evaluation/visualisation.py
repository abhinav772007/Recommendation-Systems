"""
Model Comparison and Result Visualisation
==========================================
Produces publication-quality charts comparing multiple models across
RMSE, MAP@10, and other evaluation metrics.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from typing import Dict, List

PALETTE = {
    "GlobalMean":    "#6B7280",
    "BiasBaseline":  "#2563EB",
    "UserBasedCF":   "#16A34A",
    "ItemBasedCF":   "#EA580C",
    "SVD":           "#E50914",
    "ALS":           "#7C3AED",
    "NCF":           "#DB2777",
}

DEFAULT_COLOR = "#374151"


def plot_metric_comparison(
    results: Dict[str, Dict[str, float]],
    metrics: List[str],
    out_dir: str = "eval_plots",
    filename: str = "model_comparison.png",
):
    """
    Bar-chart comparison of multiple models on a set of metrics.

    Parameters
    ----------
    results : dict
        {model_name: {metric_name: value, …}, …}
    metrics : list of str
        Metric names to include in the comparison.
    """
    os.makedirs(out_dir, exist_ok=True)
    n_metrics = len(metrics)
    n_models = len(results)

    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 6))
    if n_metrics == 1:
        axes = [axes]

    fig.suptitle("Model Comparison", fontsize=18, fontweight="bold", y=1.02)

    for ax, metric in zip(axes, metrics):
        model_names = list(results.keys())
        values = [results[m].get(metric, 0) for m in model_names]
        colors = [PALETTE.get(m, DEFAULT_COLOR) for m in model_names]

        bars = ax.bar(model_names, values, color=colors, edgecolor="white", linewidth=1.2)

        # Value labels
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.01,
                f"{val:.4f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

        ax.set_title(metric.upper(), fontsize=13, fontweight="bold")
        ax.set_ylabel("Score")
        ax.set_xticklabels(model_names, rotation=35, ha="right", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Highlight best model
        if metric.lower() == "rmse" or metric.lower() == "mae":
            best_idx = int(np.argmin(values))
        else:
            best_idx = int(np.argmax(values))
        bars[best_idx].set_edgecolor("gold")
        bars[best_idx].set_linewidth(3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {os.path.join(out_dir, filename)}")


def plot_results_table(
    results: Dict[str, Dict[str, float]],
    out_dir: str = "eval_plots",
    filename: str = "results_table.png",
):
    """Render a styled results table as an image."""
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame(results).T.round(4)

    fig, ax = plt.subplots(figsize=(max(8, len(df.columns) * 1.5), max(3, len(df) * 0.6 + 1)))
    ax.axis("off")

    tbl = ax.table(
        cellText=df.values,
        rowLabels=df.index,
        colLabels=df.columns,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1.2, 1.8)

    # Header style
    for (row, col), cell in tbl.get_celld().items():
        if row == 0 or col == -1:
            cell.set_facecolor("#221F1F")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#F3F4F6")
        else:
            cell.set_facecolor("white")

    plt.title("Model Performance Summary", fontsize=14, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {os.path.join(out_dir, filename)}")


def plot_recommendation_examples(
    recommendations: Dict[int, List[int]],
    movies_df: pd.DataFrame,
    test_df: pd.DataFrame,
    n_users: int = 3,
    out_dir: str = "eval_plots",
    filename: str = "recommendation_examples.png",
    model_name: str = "SVD",
):
    """
    Visualise sample recommendations for a few users along with
    their known preferences from the test set.
    """
    os.makedirs(out_dir, exist_ok=True)
    movie_titles = movies_df.set_index("movie_id")["title"].to_dict()

    sample_users = list(recommendations.keys())[:n_users]
    fig, axes = plt.subplots(n_users, 1, figsize=(14, 4 * n_users))
    if n_users == 1:
        axes = [axes]

    fig.suptitle(
        f"Sample Recommendations — {model_name}",
        fontsize=16, fontweight="bold"
    )

    from src.evaluation.metrics import RELEVANCE_THRESHOLD

    for ax, uid in zip(axes, sample_users):
        recs = recommendations[uid][:10]
        titles = [movie_titles.get(m, f"#{m}")[:28] for m in recs]

        # Mark whether they were actually relevant in the test set
        test_user = test_df[test_df["user_id"] == uid]
        relevant = set(
            test_user[test_user["rating"] >= RELEVANCE_THRESHOLD]["movie_id"]
        )
        colors = [
            "#16A34A" if m in relevant else "#E50914"
            if m in set(test_user["movie_id"]) else "#2563EB"
            for m in recs
        ]

        bars = ax.barh(range(len(titles)), [1] * len(titles), color=colors,
                       edgecolor="white", linewidth=0.5)
        ax.set_yticks(range(len(titles)))
        ax.set_yticklabels(titles, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.4)
        ax.set_title(f"User {uid} — Top 10 Recommendations", fontsize=11)
        ax.set_xticks([])

        # Legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor="#16A34A", label="Relevant in test set"),
            Patch(facecolor="#E50914", label="Seen but not relevant"),
            Patch(facecolor="#2563EB", label="Unseen (held out)"),
        ]
        ax.legend(handles=legend_elements, loc="lower right", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {os.path.join(out_dir, filename)}")


def save_results_csv(
    results: Dict[str, Dict[str, float]],
    out_dir: str = "eval_plots",
    filename: str = "results.csv",
):
    """Persist model comparison results as CSV."""
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(results).T.round(4).to_csv(os.path.join(out_dir, filename))
    print(f"Results saved to {os.path.join(out_dir, filename)}")

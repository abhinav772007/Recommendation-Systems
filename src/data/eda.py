"""
Exploratory Data Analysis for Netflix Prize Dataset
====================================================
Generates all charts and summary statistics required by the evaluation criteria:
  - User activity patterns
  - Content popularity trends
  - Rating distributions
  - Data sparsity characteristics
  - Business and technical implications
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from typing import Optional

# ── Aesthetic theme ──────────────────────────────────────────────────────────
PALETTE = {
    "primary": "#E50914",      # Netflix red
    "secondary": "#221F1F",    # Near-black
    "accent": "#F5F5F1",       # Off-white
    "blue": "#2563EB",
    "green": "#16A34A",
    "orange": "#EA580C",
    "purple": "#7C3AED",
    "gray": "#6B7280",
}

sns.set_theme(style="darkgrid", context="notebook")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "figure.facecolor": "#FAFAFA",
        "axes.facecolor": "#F3F4F6",
        "grid.color": "#E5E7EB",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


class EDAAnalyzer:
    """
    Runs EDA on the Netflix Prize ratings DataFrame and saves all figures.
    """

    def __init__(self, ratings_df: pd.DataFrame, movies_df: pd.DataFrame, out_dir: str = "eda_plots"):
        self.ratings = ratings_df
        self.movies = movies_df
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Rating Distribution
    # ------------------------------------------------------------------

    def plot_rating_distribution(self) -> dict:
        """Rating frequency and cumulative distribution."""
        counts = self.ratings["rating"].value_counts().sort_index()

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle("Rating Distribution", fontsize=16, fontweight="bold")

        # Bar chart
        bars = axes[0].bar(
            counts.index, counts.values,
            color=[PALETTE["primary"] if v == counts.idxmax() else PALETTE["blue"] for v in counts.index],
            edgecolor="white", linewidth=0.8
        )
        axes[0].set_xlabel("Star Rating")
        axes[0].set_ylabel("Number of Ratings")
        axes[0].set_title("Absolute Frequency")
        for bar, val in zip(bars, counts.values):
            axes[0].text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                f"{val/1e6:.1f}M", ha="center", va="bottom", fontsize=10
            )

        # CDF
        pct = counts / counts.sum() * 100
        cumulative = pct.cumsum()
        axes[1].plot(cumulative.index, cumulative.values, "o-",
                     color=PALETTE["primary"], lw=2.5, ms=8)
        axes[1].fill_between(cumulative.index, cumulative.values,
                              alpha=0.15, color=PALETTE["primary"])
        axes[1].set_xlabel("Star Rating")
        axes[1].set_ylabel("Cumulative %")
        axes[1].set_title("Cumulative Distribution")
        axes[1].yaxis.set_major_formatter(mticker.PercentFormatter())

        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, "01_rating_distribution.png"), dpi=150, bbox_inches="tight")
        plt.close()

        stats = {
            "mean_rating": float(self.ratings["rating"].mean()),
            "median_rating": float(self.ratings["rating"].median()),
            "std_rating": float(self.ratings["rating"].std()),
            "pct_positive": float((self.ratings["rating"] >= 4).mean() * 100),
            "pct_negative": float((self.ratings["rating"] <= 2).mean() * 100),
        }
        return stats

    # ------------------------------------------------------------------
    # 2. User Activity Patterns
    # ------------------------------------------------------------------

    def plot_user_activity(self) -> dict:
        """Distribution of per-user rating counts (power-law)."""
        user_counts = self.ratings["user_id"].value_counts()

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle("User Activity Patterns", fontsize=16, fontweight="bold")

        # Histogram (log-scale x for long tail)
        axes[0].hist(user_counts.values, bins=80, color=PALETTE["blue"],
                     edgecolor="white", linewidth=0.5, log=True)
        axes[0].set_xlabel("Ratings per User")
        axes[0].set_ylabel("Number of Users (log)")
        axes[0].set_title("User Activity Distribution")
        axes[0].axvline(user_counts.median(), color=PALETTE["primary"], lw=2, ls="--",
                        label=f"Median = {user_counts.median():.0f}")
        axes[0].legend()

        # Top-k user concentration
        total = user_counts.sum()
        pct_top = [user_counts.head(k).sum() / total * 100 for k in [100, 500, 1000, 5000, 10000]]
        ks = [100, 500, 1000, 5000, 10000]
        axes[1].bar([str(k) for k in ks], pct_top,
                    color=PALETTE["orange"], edgecolor="white")
        axes[1].set_xlabel("Top-K Users")
        axes[1].set_ylabel("% of All Ratings")
        axes[1].set_title("Power-Law Concentration")
        axes[1].yaxis.set_major_formatter(mticker.PercentFormatter())
        for i, v in enumerate(pct_top):
            axes[1].text(i, v + 0.3, f"{v:.1f}%", ha="center", fontsize=9)

        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, "02_user_activity.png"), dpi=150, bbox_inches="tight")
        plt.close()

        return {
            "total_users": int(user_counts.shape[0]),
            "median_ratings_per_user": float(user_counts.median()),
            "mean_ratings_per_user": float(user_counts.mean()),
            "max_ratings_per_user": int(user_counts.max()),
            "top1pct_users_pct_ratings": float(user_counts.head(len(user_counts) // 100).sum() / total * 100),
        }

    # ------------------------------------------------------------------
    # 3. Content Popularity
    # ------------------------------------------------------------------

    def plot_content_popularity(self) -> dict:
        """Top movies and popularity long-tail analysis."""
        movie_counts = self.ratings["movie_id"].value_counts()
        top20_ids = movie_counts.head(20).index
        top20 = (
            pd.DataFrame({"movie_id": top20_ids, "n_ratings": movie_counts.head(20).values})
            .merge(self.movies[["movie_id", "title"]], on="movie_id", how="left")
        )
        top20["label"] = top20["title"].str.slice(0, 30)

        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle("Content Popularity Trends", fontsize=16, fontweight="bold")

        # Top 20 movies
        axes[0].barh(top20["label"][::-1], top20["n_ratings"][::-1] / 1e3,
                     color=PALETTE["primary"], edgecolor="white")
        axes[0].set_xlabel("Ratings (thousands)")
        axes[0].set_title("Top 20 Most-Rated Movies")

        # Long tail: popularity rank vs count
        sorted_counts = movie_counts.sort_values(ascending=False).values
        axes[1].loglog(range(1, len(sorted_counts) + 1), sorted_counts,
                       ".", ms=2, color=PALETTE["purple"], alpha=0.5)
        axes[1].set_xlabel("Movie Popularity Rank (log)")
        axes[1].set_ylabel("Number of Ratings (log)")
        axes[1].set_title("Long-Tail Content Distribution")

        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, "03_content_popularity.png"), dpi=150, bbox_inches="tight")
        plt.close()

        total_ratings = len(self.ratings)
        return {
            "total_movies": int(movie_counts.shape[0]),
            "median_ratings_per_movie": float(movie_counts.median()),
            "top20_pct_of_ratings": float(movie_counts.head(20).sum() / total_ratings * 100),
            "top1pct_movies_pct_ratings": float(movie_counts.head(len(movie_counts) // 100).sum() / total_ratings * 100),
        }

    # ------------------------------------------------------------------
    # 4. Temporal Patterns
    # ------------------------------------------------------------------

    def plot_temporal_patterns(self) -> dict:
        """Monthly rating volume and average rating over time."""
        df = self.ratings.copy()
        df["year_month"] = df["date"].dt.to_period("M")
        monthly = df.groupby("year_month").agg(
            n_ratings=("rating", "count"),
            avg_rating=("rating", "mean"),
        ).reset_index()
        monthly["year_month_dt"] = monthly["year_month"].dt.to_timestamp()

        fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
        fig.suptitle("Temporal Rating Patterns", fontsize=16, fontweight="bold")

        axes[0].fill_between(monthly["year_month_dt"], monthly["n_ratings"] / 1e3,
                              color=PALETTE["blue"], alpha=0.7)
        axes[0].set_ylabel("Ratings (thousands)")
        axes[0].set_title("Monthly Rating Volume")

        axes[1].plot(monthly["year_month_dt"], monthly["avg_rating"],
                     color=PALETTE["primary"], lw=2)
        axes[1].axhline(df["rating"].mean(), ls="--", color=PALETTE["gray"],
                        label=f"Overall mean = {df['rating'].mean():.2f}")
        axes[1].set_ylabel("Avg Star Rating")
        axes[1].set_xlabel("Date")
        axes[1].set_title("Average Rating Over Time")
        axes[1].legend()
        axes[1].set_ylim(3, 5)

        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, "04_temporal_patterns.png"), dpi=150, bbox_inches="tight")
        plt.close()

        return {
            "date_range": f"{df['date'].min().date()} – {df['date'].max().date()}",
            "peak_month": str(monthly.loc[monthly["n_ratings"].idxmax(), "year_month"]),
            "avg_rating_trend": "stable" if monthly["avg_rating"].std() < 0.05 else "variable",
        }

    # ------------------------------------------------------------------
    # 5. Sparsity
    # ------------------------------------------------------------------

    def plot_sparsity(self) -> dict:
        """Compute and visualise matrix sparsity."""
        n_users = self.ratings["user_id"].nunique()
        n_movies = self.ratings["movie_id"].nunique()
        n_ratings = len(self.ratings)
        possible = n_users * n_movies
        sparsity = 1 - n_ratings / possible

        # Density heatmap on a random 200×200 sub-matrix
        sample_users = self.ratings["user_id"].value_counts().head(200).index
        sample_movies = self.ratings["movie_id"].value_counts().head(200).index
        sub = self.ratings[
            self.ratings["user_id"].isin(sample_users)
            & self.ratings["movie_id"].isin(sample_movies)
        ]
        pivot = sub.pivot_table(index="user_id", columns="movie_id", values="rating")
        presence = (~pivot.isna()).astype(int)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("Data Sparsity Analysis", fontsize=16, fontweight="bold")

        sns.heatmap(
            presence, ax=axes[0], cmap="Reds",
            xticklabels=False, yticklabels=False,
            cbar_kws={"label": "1 = rated"},
        )
        axes[0].set_title(f"Sample 200×200 Sub-Matrix\n(Sparsity shown visually)")
        axes[0].set_xlabel("Movies (top 200)")
        axes[0].set_ylabel("Users (top 200)")

        # Sparsity summary
        labels = ["Observed\nRatings", "Missing\nEntries"]
        sizes = [n_ratings, possible - n_ratings]
        wedge_props = {"linewidth": 2, "edgecolor": "white"}
        axes[1].pie(
            sizes, labels=labels,
            colors=[PALETTE["primary"], "#E5E7EB"],
            autopct=lambda p: f"{p:.2f}%",
            wedgeprops=wedge_props,
            startangle=90,
        )
        axes[1].set_title(
            f"Matrix Sparsity\n{n_users:,} users × {n_movies:,} movies\n"
            f"Sparsity = {sparsity*100:.2f}%"
        )

        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, "05_sparsity.png"), dpi=150, bbox_inches="tight")
        plt.close()

        return {
            "n_users": n_users,
            "n_movies": n_movies,
            "n_ratings": n_ratings,
            "possible_interactions": possible,
            "sparsity_pct": float(sparsity * 100),
            "density_pct": float((1 - sparsity) * 100),
        }

    # ------------------------------------------------------------------
    # 6. Rating per User Bucket
    # ------------------------------------------------------------------

    def plot_user_segments(self):
        """Segment users by activity level and show their rating behaviour."""
        user_counts = self.ratings["user_id"].value_counts()
        bins = [0, 20, 50, 100, 200, 500, np.inf]
        labels = ["1-20", "21-50", "51-100", "101-200", "201-500", "500+"]
        user_segment = pd.cut(user_counts, bins=bins, labels=labels)
        user_df = pd.DataFrame({"user_id": user_counts.index, "segment": user_segment.values})

        merged = self.ratings.merge(user_df, on="user_id")
        seg_stats = merged.groupby("segment", observed=True).agg(
            n_users=("user_id", "nunique"),
            avg_rating=("rating", "mean"),
            n_ratings=("rating", "count"),
        ).reset_index()

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        fig.suptitle("User Segmentation by Activity", fontsize=16, fontweight="bold")

        colors = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"],
                  PALETTE["purple"], PALETTE["primary"], PALETTE["gray"]]

        axes[0].bar(seg_stats["segment"].astype(str), seg_stats["n_users"],
                    color=colors[:len(seg_stats)], edgecolor="white")
        axes[0].set_xlabel("Ratings per User")
        axes[0].set_ylabel("Number of Users")
        axes[0].set_title("User Segments by Activity Level")

        axes[1].bar(seg_stats["segment"].astype(str), seg_stats["avg_rating"],
                    color=colors[:len(seg_stats)], edgecolor="white")
        axes[1].set_xlabel("Ratings per User")
        axes[1].set_ylabel("Average Rating")
        axes[1].set_title("Average Rating by Segment")
        axes[1].set_ylim(1, 5)

        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, "06_user_segments.png"), dpi=150, bbox_inches="tight")
        plt.close()

    # ------------------------------------------------------------------
    # Master runner
    # ------------------------------------------------------------------

    def run_all(self) -> dict:
        """Run all EDA routines and return a combined stats dict."""
        print("Running EDA …")
        stats = {}
        stats["rating_stats"] = self.plot_rating_distribution()
        print("  ✓ Rating distribution")
        stats["user_stats"] = self.plot_user_activity()
        print("  ✓ User activity patterns")
        stats["movie_stats"] = self.plot_content_popularity()
        print("  ✓ Content popularity")
        stats["temporal_stats"] = self.plot_temporal_patterns()
        print("  ✓ Temporal patterns")
        stats["sparsity_stats"] = self.plot_sparsity()
        print("  ✓ Sparsity analysis")
        self.plot_user_segments()
        print("  ✓ User segmentation")
        print(f"\nAll plots saved to: {self.out_dir}/")
        return stats

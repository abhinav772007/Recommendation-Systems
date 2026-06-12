"""
Main Pipeline: Train, Evaluate, and Compare All Models
========================================================
Run from the project root:

    python scripts/train_evaluate.py --data_dir /path/to/netflix-prize-data

Options
-------
  --data_dir       Path to the Netflix Prize dataset directory.
  --sample_users   Max users to include (default: 50000).
  --sample_movies  Max movies to include (default: 5000).
  --split          'temporal' (default) or 'random'.
  --out_dir        Directory for outputs (default: outputs/).
  --skip_ncf       Skip NCF training (faster if no GPU).
  --n_ranking_users Number of users to evaluate ranking metrics on (default: 2000).
"""

import argparse
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

# Ensure src/ is importable when running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.data_loader import NetflixDataLoader
from src.data.eda import EDAAnalyzer
from src.models.base import GlobalMeanBaseline, BiasBaseline
from src.models.collaborative_filtering import UserBasedCF, ItemBasedCF
from src.models.matrix_factorization import SVDRecommender, ALSRecommender
from src.models.neural_cf import NCFRecommender
from src.evaluation.metrics import Evaluator
from src.evaluation.visualisation import (
    plot_metric_comparison,
    plot_results_table,
    plot_recommendation_examples,
    save_results_csv,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(description="Netflix Recommender Pipeline")
    parser.add_argument("--data_dir", default="data/", help="Netflix Prize data directory")
    parser.add_argument("--sample_users", type=int, default=50_000)
    parser.add_argument("--sample_movies", type=int, default=5_000)
    parser.add_argument("--split", choices=["temporal", "random"], default="temporal")
    parser.add_argument("--out_dir", default="outputs/")
    parser.add_argument("--skip_ncf", action="store_true")
    parser.add_argument("--n_ranking_users", type=int, default=2000)
    parser.add_argument("--demo_mode", action="store_true",
                        help="Use synthetic data for demonstration (no dataset needed)")
    return parser.parse_args()


# ══════════════════════════════════════════════════════════════════════════════
# Synthetic Data Generator (for demo / CI without the real dataset)
# ══════════════════════════════════════════════════════════════════════════════

def make_synthetic_data(
    n_users: int = 2000,
    n_movies: int = 500,
    n_ratings: int = 100_000,
    random_state: int = 42,
) -> tuple:
    """Generate a synthetic ratings dataset that mimics Netflix Prize statistics."""
    rng = np.random.default_rng(random_state)

    # Power-law user activity
    user_weights = rng.power(0.3, n_users)
    user_weights /= user_weights.sum()

    # Power-law item popularity
    movie_weights = rng.power(0.4, n_movies)
    movie_weights /= movie_weights.sum()

    user_ids = rng.choice(np.arange(1, n_users + 1), size=n_ratings, p=user_weights)
    movie_ids = rng.choice(np.arange(1, n_movies + 1), size=n_ratings, p=movie_weights)

    # Ratings: user bias + item bias + noise, clipped to [1,5]
    user_means = rng.normal(3.5, 0.6, n_users + 1)
    item_means = rng.normal(3.5, 0.5, n_movies + 1)
    noise = rng.normal(0, 0.8, n_ratings)
    ratings_raw = user_means[user_ids] + item_means[movie_ids] - 3.5 + noise
    ratings = np.clip(np.round(ratings_raw), 1, 5).astype(int)

    # Deduplicate (keep last)
    dates = pd.date_range("2000-01-01", "2005-12-31", periods=n_ratings)
    df = pd.DataFrame({
        "user_id": user_ids,
        "movie_id": movie_ids,
        "rating": ratings,
        "date": rng.choice(dates, size=n_ratings),
    })
    df = df.drop_duplicates(["user_id", "movie_id"]).reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])

    # Movies
    movies = pd.DataFrame({
        "movie_id": np.arange(1, n_movies + 1),
        "year": rng.integers(1970, 2005, n_movies),
        "title": [f"Movie Title {i}" for i in range(1, n_movies + 1)],
    })

    logger.info(
        f"Synthetic dataset: {df['user_id'].nunique()} users, "
        f"{df['movie_id'].nunique()} movies, {len(df):,} ratings"
    )
    return df, movies


# ══════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    eda_dir = os.path.join(args.out_dir, "eda")
    eval_dir = os.path.join(args.out_dir, "eval")
    os.makedirs(eda_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    # ── 1. Load / generate data ───────────────────────────────────────────────
    if args.demo_mode:
        logger.info("=== DEMO MODE: using synthetic data ===")
        ratings_df, movies_df = make_synthetic_data()
    else:
        logger.info(f"Loading Netflix Prize data from: {args.data_dir}")
        loader = NetflixDataLoader(args.data_dir)
        movies_df = loader.load_movies()
        ratings_df = loader.load_ratings()
        ratings_df = loader.sample_active_users(
            ratings_df,
            min_ratings=20,
            max_users=args.sample_users,
            max_movies=args.sample_movies,
        )

    # ── 2. EDA ────────────────────────────────────────────────────────────────
    logger.info("\n=== Exploratory Data Analysis ===")
    eda = EDAAnalyzer(ratings_df, movies_df, out_dir=eda_dir)
    eda_stats = eda.run_all()

    with open(os.path.join(args.out_dir, "eda_stats.json"), "w") as f:
        json.dump(eda_stats, f, indent=2, default=str)
    logger.info(f"EDA stats saved.")

    # ── 3. Train/Test Split ───────────────────────────────────────────────────
    logger.info(f"\n=== Train/Test Split ({args.split}) ===")
    if args.split == "temporal":
        train_df, test_df = NetflixDataLoader.temporal_split(ratings_df, test_ratio=0.2)
    else:
        train_df, test_df = NetflixDataLoader.random_split(ratings_df, test_size=0.2)

    logger.info(
        f"Train: {len(train_df):,} ratings | Test: {len(test_df):,} ratings\n"
        f"Sparsity: {100*(1 - len(train_df)/(train_df['user_id'].nunique()*train_df['movie_id'].nunique())):.1f}%"
    )

    # ── 4. Build evaluator ────────────────────────────────────────────────────
    evaluator = Evaluator(train_df, test_df, k=10)

    # ── 5. Define models ──────────────────────────────────────────────────────
    models = [
        GlobalMeanBaseline(),
        BiasBaseline(lambda_user=25, lambda_item=10),
        ItemBasedCF(k=40),
        UserBasedCF(k=40),
        SVDRecommender(n_factors=100, n_epochs=20, lr=0.005, reg=0.02),
        ALSRecommender(n_factors=50, n_iterations=20, reg=0.1),
    ]
    if not args.skip_ncf:
        device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        models.append(
            NCFRecommender(
                gmf_factors=32, mlp_factors=32,
                mlp_layers=[128, 64, 32],
                n_epochs=15, batch_size=2048,
                device=device,
            )
        )

    # ── 6. Train & Evaluate ───────────────────────────────────────────────────
    all_results: dict = {}
    best_model = None
    best_map = -1.0

    for model in models:
        logger.info(f"\n{'='*50}")
        logger.info(f"Training: {model.name}")
        t0 = time.time()

        # Special setup for GlobalMean
        if isinstance(model, GlobalMeanBaseline):
            model.fit(train_df)
            model.fit_extras(train_df["movie_id"].unique())
        else:
            model.fit(train_df)

        elapsed = time.time() - t0
        logger.info(f"Trained in {elapsed:.1f}s")

        # Evaluate
        results = evaluator.evaluate(model, n_ranking_users=args.n_ranking_users)
        results["train_time_s"] = round(elapsed, 2)
        all_results[model.name] = results

        map10 = results.get("map@10", 0)
        if map10 > best_map:
            best_map = map10
            best_model = model

    # ── 7. Visualisation ──────────────────────────────────────────────────────
    logger.info("\n=== Generating Comparison Charts ===")

    plot_metric_comparison(
        all_results,
        metrics=["rmse", "mae", "map@10", "ndcg@10", "hit_rate@10"],
        out_dir=eval_dir,
        filename="metric_comparison.png",
    )
    plot_results_table(all_results, out_dir=eval_dir)
    save_results_csv(all_results, out_dir=eval_dir)

    # Recommendation examples from best model
    if best_model is not None:
        recs = evaluator.generate_top_k_recommendations(best_model, n_users=200)
        plot_recommendation_examples(
            recs, movies_df, test_df,
            n_users=3,
            out_dir=eval_dir,
            filename="recommendation_examples.png",
            model_name=best_model.name,
        )

    # ── 8. Summary ────────────────────────────────────────────────────────────
    logger.info("\n\n" + "=" * 60)
    logger.info("FINAL RESULTS SUMMARY")
    logger.info("=" * 60)
    header = f"{'Model':<20} {'RMSE':>8} {'MAE':>8} {'MAP@10':>10} {'NDCG@10':>10} {'HR@10':>8}"
    logger.info(header)
    logger.info("-" * 70)
    for name, res in all_results.items():
        row = (
            f"{name:<20} "
            f"{res.get('rmse', 0):>8.4f} "
            f"{res.get('mae', 0):>8.4f} "
            f"{res.get('map@10', 0):>10.4f} "
            f"{res.get('ndcg@10', 0):>10.4f} "
            f"{res.get('hit_rate@10', 0):>8.4f}"
        )
        logger.info(row)
    logger.info("=" * 60)
    logger.info(f"\nBest model by MAP@10: {best_model.name if best_model else 'N/A'}")
    logger.info(f"All outputs saved to: {args.out_dir}")


if __name__ == "__main__":
    main()

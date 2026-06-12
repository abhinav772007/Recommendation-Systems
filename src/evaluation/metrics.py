"""
Evaluation Metrics for Recommendation Systems
===============================================
Mandatory metrics (per problem statement):
  - RMSE  (Root Mean Squared Error) — rating prediction accuracy
  - MAP@10  (Mean Average Precision @ 10) — ranking quality
    relevance threshold: rating >= 3.5
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Callable, Optional
import logging

logger = logging.getLogger(__name__)

RELEVANCE_THRESHOLD = 3.5   # a movie is "relevant" if actual rating >= 3.5


# ══════════════════════════════════════════════════════════════════════════════
#  Rating Prediction Metrics
# ══════════════════════════════════════════════════════════════════════════════

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


# ══════════════════════════════════════════════════════════════════════════════
#  Ranking Metrics
# ══════════════════════════════════════════════════════════════════════════════

def average_precision_at_k(
    recommended: List[int],
    relevant: set,
    k: int = 10,
) -> float:
    """
    Average Precision @ K for a single user.

    AP@K = (1 / |relevant|) * Σ_{j=1}^{K} [rec_j ∈ relevant] * Precision@j

    Returns 0 if there are no relevant items in the test set.
    """
    if not relevant:
        return 0.0

    hits = 0
    running_precision_sum = 0.0

    for j, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            hits += 1
            running_precision_sum += hits / j

    return running_precision_sum / min(len(relevant), k)


def mean_average_precision_at_k(
    recommendations: Dict[int, List[int]],
    test_df: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = RELEVANCE_THRESHOLD,
) -> float:
    """
    MAP@K over all users.

    Parameters
    ----------
    recommendations : dict
        {user_id: [movie_id, …]} ordered from most to least relevant.
    test_df : pd.DataFrame
        Test set with columns [user_id, movie_id, rating].
    k : int
        Cut-off rank.
    relevance_threshold : float
        Minimum rating for a movie to count as relevant.
    """
    relevant_per_user: Dict[int, set] = (
        test_df[test_df["rating"] >= relevance_threshold]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    ap_scores = []
    for user_id, recs in recommendations.items():
        relevant = relevant_per_user.get(user_id, set())
        ap = average_precision_at_k(recs, relevant, k=k)
        ap_scores.append(ap)

    return float(np.mean(ap_scores)) if ap_scores else 0.0


def precision_at_k(
    recommendations: Dict[int, List[int]],
    test_df: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = RELEVANCE_THRESHOLD,
) -> float:
    """Precision@K averaged over all users."""
    relevant_per_user = (
        test_df[test_df["rating"] >= relevance_threshold]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )
    scores = []
    for user_id, recs in recommendations.items():
        relevant = relevant_per_user.get(user_id, set())
        hits = sum(1 for r in recs[:k] if r in relevant)
        scores.append(hits / k)
    return float(np.mean(scores)) if scores else 0.0


def recall_at_k(
    recommendations: Dict[int, List[int]],
    test_df: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = RELEVANCE_THRESHOLD,
) -> float:
    """Recall@K averaged over all users."""
    relevant_per_user = (
        test_df[test_df["rating"] >= relevance_threshold]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )
    scores = []
    for user_id, recs in recommendations.items():
        relevant = relevant_per_user.get(user_id, set())
        if not relevant:
            continue
        hits = sum(1 for r in recs[:k] if r in relevant)
        scores.append(hits / len(relevant))
    return float(np.mean(scores)) if scores else 0.0


def ndcg_at_k(
    recommendations: Dict[int, List[int]],
    test_df: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = RELEVANCE_THRESHOLD,
) -> float:
    """Normalised Discounted Cumulative Gain @ K."""
    relevant_per_user = (
        test_df[test_df["rating"] >= relevance_threshold]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )

    def dcg(recs, relevant, k):
        return sum(
            1.0 / np.log2(j + 2)
            for j, item in enumerate(recs[:k])
            if item in relevant
        )

    scores = []
    for user_id, recs in recommendations.items():
        relevant = relevant_per_user.get(user_id, set())
        if not relevant:
            continue
        ideal = min(len(relevant), k)
        idcg = sum(1.0 / np.log2(j + 2) for j in range(ideal))
        if idcg == 0:
            continue
        scores.append(dcg(recs, relevant, k) / idcg)
    return float(np.mean(scores)) if scores else 0.0


def hit_rate_at_k(
    recommendations: Dict[int, List[int]],
    test_df: pd.DataFrame,
    k: int = 10,
    relevance_threshold: float = RELEVANCE_THRESHOLD,
) -> float:
    """
    Hit Rate@K: fraction of users for whom at least one relevant item
    appears in the top-K recommendations.
    """
    relevant_per_user = (
        test_df[test_df["rating"] >= relevance_threshold]
        .groupby("user_id")["movie_id"]
        .apply(set)
        .to_dict()
    )
    hits = sum(
        1 for uid, recs in recommendations.items()
        if any(r in relevant_per_user.get(uid, set()) for r in recs[:k])
    )
    return hits / len(recommendations) if recommendations else 0.0


def catalog_coverage(
    recommendations: Dict[int, List[int]],
    all_items: np.ndarray,
    k: int = 10,
) -> float:
    """
    Catalog Coverage: fraction of distinct items ever recommended
    (how diverse the system is across users).
    """
    recommended_items = set(
        item for recs in recommendations.values() for item in recs[:k]
    )
    return len(recommended_items) / len(all_items) if len(all_items) else 0.0


# ══════════════════════════════════════════════════════════════════════════════
#  Full Evaluator
# ══════════════════════════════════════════════════════════════════════════════

class Evaluator:
    """
    Orchestrates full evaluation of a recommendation model.

    Usage
    -----
    evaluator = Evaluator(train_df, test_df)
    results = evaluator.evaluate(model, k=10)
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        relevance_threshold: float = RELEVANCE_THRESHOLD,
        k: int = 10,
    ):
        self.train_df = train_df
        self.test_df = test_df
        self.relevance_threshold = relevance_threshold
        self.k = k
        self._test_users = test_df["user_id"].unique()

    # ------------------------------------------------------------------
    # Rating prediction
    # ------------------------------------------------------------------

    def evaluate_rating_prediction(self, model) -> Dict[str, float]:
        """Compute RMSE and MAE on the test set."""
        logger.info("Evaluating rating prediction …")
        y_pred = model.predict_batch(self.test_df[["user_id", "movie_id"]])
        y_true = self.test_df["rating"].values.astype(float)

        return {
            "rmse": rmse(y_true, y_pred),
            "mae": mae(y_true, y_pred),
        }

    # ------------------------------------------------------------------
    # Ranking evaluation (MAP@K, Precision@K, etc.)
    # ------------------------------------------------------------------

    def generate_top_k_recommendations(
        self,
        model,
        n_users: Optional[int] = None,
    ) -> Dict[int, List[int]]:
        """
        Generate Top-K recommendations for each test user.

        For MAP@10, we generate Top-10 lists per user, excluding items
        the user has already rated in the training set.

        Parameters
        ----------
        n_users : int or None
            If set, only evaluate a random subset of users (speed-up).
        """
        users = self._test_users
        if n_users and len(users) > n_users:
            rng = np.random.default_rng(0)
            users = rng.choice(users, size=n_users, replace=False)

        recommendations = {}
        logger.info(f"Generating Top-{self.k} recommendations for {len(users)} users …")
        for i, uid in enumerate(users):
            try:
                recs = model.recommend(uid, n=self.k, exclude_seen=True)
                recommendations[uid] = recs
            except Exception as e:
                logger.warning(f"  Skipping user {uid}: {e}")
            if (i + 1) % 500 == 0:
                logger.info(f"  … {i+1}/{len(users)} users done")

        return recommendations

    def evaluate_ranking(
        self,
        recommendations: Dict[int, List[int]],
        all_items: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Compute MAP@K, Precision@K, Recall@K, NDCG@K, Hit Rate@K."""
        k = self.k
        test = self.test_df
        rt = self.relevance_threshold

        results = {
            f"map@{k}": mean_average_precision_at_k(recommendations, test, k, rt),
            f"precision@{k}": precision_at_k(recommendations, test, k, rt),
            f"recall@{k}": recall_at_k(recommendations, test, k, rt),
            f"ndcg@{k}": ndcg_at_k(recommendations, test, k, rt),
            f"hit_rate@{k}": hit_rate_at_k(recommendations, test, k, rt),
        }
        if all_items is not None:
            results[f"coverage@{k}"] = catalog_coverage(recommendations, all_items, k)

        return results

    # ------------------------------------------------------------------
    # Combined evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        model,
        n_ranking_users: Optional[int] = 2000,
    ) -> Dict[str, float]:
        """
        Full evaluation: rating prediction + ranking metrics.

        Returns a flat dict ready for logging / comparison tables.
        """
        results = {}

        # --- Rating prediction ---
        rating_metrics = self.evaluate_rating_prediction(model)
        results.update(rating_metrics)

        # --- Top-K ranking ---
        recs = self.generate_top_k_recommendations(model, n_users=n_ranking_users)
        ranking_metrics = self.evaluate_ranking(recs)
        results.update(ranking_metrics)

        logger.info(f"\n{'='*40}")
        logger.info(f"Model: {model.name}")
        for k, v in results.items():
            logger.info(f"  {k:20s}: {v:.4f}")
        logger.info(f"{'='*40}\n")

        return results

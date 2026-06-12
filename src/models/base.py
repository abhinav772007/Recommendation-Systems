"""
Base Recommender Interface + Baseline Models
=============================================
All models inherit from BaseRecommender so they share a common API:
  fit(train_df)  →  self
  predict(user_id, movie_id)  →  float
  recommend(user_id, n)  →  list[movie_id]
"""

from __future__ import annotations

import abc
import numpy as np
import pandas as pd
from typing import List, Dict, Optional


class BaseRecommender(abc.ABC):
    """Abstract base class for all recommendation models."""

    def __init__(self, name: str):
        self.name = name
        self._is_fitted = False

    @abc.abstractmethod
    def fit(self, train_df: pd.DataFrame) -> "BaseRecommender":
        """Train the model on the provided ratings."""

    @abc.abstractmethod
    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict a single rating (clipped to [1, 5])."""

    @abc.abstractmethod
    def recommend(self, user_id: int, n: int = 10, exclude_seen: bool = True) -> List[int]:
        """Return a ranked list of top-n movie IDs."""

    def predict_batch(
        self, pairs: pd.DataFrame
    ) -> np.ndarray:
        """
        Vectorised prediction over a DataFrame with columns [user_id, movie_id].
        Falls back to row-wise predict() calls if not overridden.
        """
        return np.array(
            [self.predict(r.user_id, r.movie_id) for r in pairs.itertuples()]
        )

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError(f"{self.name} has not been fitted yet. Call fit() first.")

    def __repr__(self) -> str:
        status = "fitted" if self._is_fitted else "not fitted"
        return f"{self.name}({status})"


# ══════════════════════════════════════════════════════════════════════════════
# Baseline Models
# ══════════════════════════════════════════════════════════════════════════════

class GlobalMeanBaseline(BaseRecommender):
    """
    Predict the global mean for every (user, movie) pair.
    This is the simplest possible baseline.
    """

    def __init__(self):
        super().__init__("GlobalMean")
        self.global_mean: float = 3.0

    def fit(self, train_df: pd.DataFrame) -> "GlobalMeanBaseline":
        self.global_mean = train_df["rating"].mean()
        self._is_fitted = True
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        return float(np.clip(self.global_mean, 1, 5))

    def recommend(self, user_id: int, n: int = 10, exclude_seen: bool = True) -> List[int]:
        self._check_fitted()
        # All movies look equally good → just return any n
        return list(self._all_movies[:n])

    def predict_batch(self, pairs: pd.DataFrame) -> np.ndarray:
        return np.full(len(pairs), self.global_mean)

    def fit_extras(self, all_movies: np.ndarray):
        self._all_movies = all_movies


class BiasBaseline(BaseRecommender):
    """
    Baseline model: r̂(u,i) = μ + b_u + b_i
    where μ = global mean, b_u = user bias, b_i = item bias.

    Estimated by ridge regression (λ regularisation prevents over-fitting
    on users/items with few ratings).
    """

    def __init__(self, lambda_user: float = 25.0, lambda_item: float = 10.0):
        super().__init__("BiasBaseline")
        self.lambda_user = lambda_user
        self.lambda_item = lambda_item
        self.global_mean: float = 3.0
        self.user_bias: Dict[int, float] = {}
        self.item_bias: Dict[int, float] = {}
        self._seen: Dict[int, set] = {}

    def fit(self, train_df: pd.DataFrame) -> "BiasBaseline":
        self.global_mean = train_df["rating"].mean()

        # Compute item biases first
        item_stats = train_df.groupby("movie_id").agg(
            sum_r=("rating", "sum"), n=("rating", "count")
        )
        self.item_bias = {
            mid: (row.sum_r - self.global_mean * row.n) / (row.n + self.lambda_item)
            for mid, row in item_stats.iterrows()
        }

        # Then user biases, using already-computed item biases
        residuals = train_df.copy()
        residuals["item_b"] = residuals["movie_id"].map(self.item_bias).fillna(0)
        residuals["resid"] = residuals["rating"] - self.global_mean - residuals["item_b"]
        user_stats = residuals.groupby("user_id").agg(
            sum_r=("resid", "sum"), n=("resid", "count")
        )
        self.user_bias = {
            uid: row.sum_r / (row.n + self.lambda_user)
            for uid, row in user_stats.iterrows()
        }

        # Track seen items per user (for exclusion in recommend)
        self._seen = train_df.groupby("user_id")["movie_id"].apply(set).to_dict()
        self._all_movies = train_df["movie_id"].unique()

        self._is_fitted = True
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        pred = (
            self.global_mean
            + self.user_bias.get(user_id, 0)
            + self.item_bias.get(movie_id, 0)
        )
        return float(np.clip(pred, 1, 5))

    def predict_batch(self, pairs: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        ub = pairs["user_id"].map(self.user_bias).fillna(0).values
        ib = pairs["movie_id"].map(self.item_bias).fillna(0).values
        return np.clip(self.global_mean + ub + ib, 1, 5)

    def recommend(self, user_id: int, n: int = 10, exclude_seen: bool = True) -> List[int]:
        self._check_fitted()
        seen = self._seen.get(user_id, set()) if exclude_seen else set()
        candidates = [m for m in self._all_movies if m not in seen]
        scores = {m: self.predict(user_id, m) for m in candidates}
        return sorted(scores, key=scores.get, reverse=True)[:n]

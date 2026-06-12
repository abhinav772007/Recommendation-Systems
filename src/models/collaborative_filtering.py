"""
Collaborative Filtering Models
================================
  1. UserBasedCF   k-Nearest-Neighbours over user similarity
  2. ItemBasedCF   k-Nearest-Neighbours over item similarity

Both use the corrected cosine (mean-centred Pearson) similarity, which
accounts for user rating scale differences.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from typing import Dict, List, Optional, Tuple
import logging

from src.models.base import BaseRecommender

logger = logging.getLogger(__name__)


class UserBasedCF(BaseRecommender):
    """
    Memory-based User-Based Collaborative Filtering.

    Algorithm:
      1. Build the normalised user×movie rating matrix (subtract user mean).
      2. Compute cosine similarity between all user pairs.
      3. For prediction, take the weighted average of ratings from the k
         most similar users who have rated the target movie.
    """

    def __init__(self, k: int = 40, min_common: int = 5):
        super().__init__("UserBasedCF")
        self.k = k
        self.min_common = min_common
        self._user_means: Dict[int, float] = {}
        self._sim_matrix: Optional[np.ndarray] = None
        self._user_index: Dict[int, int] = {}   # user_id → matrix row
        self._item_index: Dict[int, int] = {}   # movie_id → matrix col
        self._rating_matrix: Optional[np.ndarray] = None

    def fit(self, train_df: pd.DataFrame) -> "UserBasedCF":
        users = sorted(train_df["user_id"].unique())
        movies = sorted(train_df["movie_id"].unique())
        self._user_index = {u: i for i, u in enumerate(users)}
        self._item_index = {m: i for i, m in enumerate(movies)}
        self._index_user = {i: u for u, i in self._user_index.items()}
        self._index_item = {i: m for m, i in self._item_index.items()}

        n_users, n_movies = len(users), len(movies)
        logger.info(f"UserBasedCF: building {n_users}×{n_movies} matrix …")

        R = np.zeros((n_users, n_movies), dtype=np.float32)
        for row in train_df.itertuples(index=False):
            u = self._user_index.get(row.user_id)
            m = self._item_index.get(row.movie_id)
            if u is not None and m is not None:
                R[u, m] = row.rating

        # Mean-centre rows (subtract per-user average of observed ratings)
        self._user_means = {}
        R_norm = R.copy()
        for uid, uidx in self._user_index.items():
            rated_mask = R[uidx] > 0
            if rated_mask.any():
                mean = R[uidx, rated_mask].mean()
                self._user_means[uid] = float(mean)
                R_norm[uidx, rated_mask] -= mean
            else:
                self._user_means[uid] = 3.0

        self._rating_matrix = R          # raw (for prediction)
        self._rating_norm = R_norm       # centred (for similarity)

        # Pairwise cosine similarity on normalised matrix (sparse-friendly)
        logger.info("Computing user–user similarities …")
        self._sim_matrix = cosine_similarity(R_norm)
        np.fill_diagonal(self._sim_matrix, 0)  # don't count yourself

        # Track seen items per user for recommendation exclusion
        self._seen = train_df.groupby("user_id")["movie_id"].apply(set).to_dict()
        self._all_movies = np.array(movies)
        self._global_mean = float(train_df["rating"].mean())

        self._is_fitted = True
        logger.info("UserBasedCF fitted.")
        return self

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, user_id: int, movie_id: int) -> float:
        self._check_fitted()
        uidx = self._user_index.get(user_id)
        midx = self._item_index.get(movie_id)

        if uidx is None or midx is None:
            return self._global_mean

        sims = self._sim_matrix[uidx]          # shape (n_users,)
        rated_by_others = self._rating_matrix[:, midx] > 0
        valid_mask = rated_by_others & (sims > 0)
        valid_sims = sims[valid_mask]
        valid_ratings = self._rating_matrix[valid_mask, midx]

        if len(valid_sims) == 0:
            return self._user_means.get(user_id, self._global_mean)

        # Top-k selection
        if len(valid_sims) > self.k:
            top_k_idx = np.argpartition(valid_sims, -self.k)[-self.k:]
            valid_sims = valid_sims[top_k_idx]
            valid_ratings = valid_ratings[top_k_idx]

        sim_sum = valid_sims.sum()
        if sim_sum == 0:
            return self._user_means.get(user_id, self._global_mean)

        # Weighted rating prediction
        u_mean = self._user_means.get(user_id, self._global_mean)
        neighbour_means = np.array([
            self._user_means.get(self._index_user.get(i, -1), self._global_mean)
            for i in np.where(valid_mask)[0]
        ])
        if len(valid_sims) < len(neighbour_means):
            # Subset if top-k was applied
            all_valid_indices = np.where(valid_mask)[0]
            neighbour_means = neighbour_means[
                np.searchsorted(all_valid_indices, all_valid_indices[-len(valid_sims):])
            ] if len(all_valid_indices) > self.k else neighbour_means

        adjusted = valid_ratings - neighbour_means[:len(valid_sims)]
        pred = u_mean + np.dot(valid_sims, adjusted) / sim_sum
        return float(np.clip(pred, 1, 5))

    # ------------------------------------------------------------------
    # Recommend
    # ------------------------------------------------------------------

    def recommend(self, user_id: int, n: int = 10, exclude_seen: bool = True) -> List[int]:
        self._check_fitted()
        seen = self._seen.get(user_id, set()) if exclude_seen else set()
        candidates = [m for m in self._all_movies if m not in seen]
        scores = {m: self.predict(user_id, m) for m in candidates}
        return sorted(scores, key=scores.get, reverse=True)[:n]


# ══════════════════════════════════════════════════════════════════════════════


class ItemBasedCF(BaseRecommender):
    """
    Memory-based Item-Based Collaborative Filtering.

    More scalable than UserBasedCF when the item space is smaller than
    the user space. Item similarities are pre-computed and stable over time.

    Parameters
    ----------
    k : int
        Number of most similar items to use in prediction.
    """

    def __init__(self, k: int = 40):
        super().__init__("ItemBasedCF")
        self.k = k

    def fit(self, train_df: pd.DataFrame) -> "ItemBasedCF":
        users = sorted(train_df["user_id"].unique())
        movies = sorted(train_df["movie_id"].unique())
        self._user_index = {u: i for i, u in enumerate(users)}
        self._item_index = {m: i for i, m in enumerate(movies)}
        self._index_item = {i: m for m, i in self._item_index.items()}

        n_users, n_movies = len(users), len(movies)
        logger.info(f"ItemBasedCF: building {n_users}×{n_movies} matrix …")

        # Build sparse rating matrix (items × users for item-item cosine)
        rows, cols, data = [], [], []
        for r in train_df.itertuples(index=False):
            m = self._item_index.get(r.movie_id)
            u = self._user_index.get(r.user_id)
            if m is not None and u is not None:
                rows.append(m)
                cols.append(u)
                data.append(float(r.rating))

        sparse_mat = csr_matrix(
            (data, (rows, cols)), shape=(n_movies, n_users), dtype=np.float32
        )

        logger.info("Computing item–item similarities …")
        self._sim_matrix = cosine_similarity(sparse_mat)
        np.fill_diagonal(self._sim_matrix, 0)

        # Dense rating matrix (users × items) for fast row lookup
        self._rating_matrix = np.zeros((n_users, n_movies), dtype=np.float32)
        for r in train_df.itertuples(index=False):
            u = self._user_index.get(r.user_id)
            m = self._item_index.get(r.movie_id)
            if u is not None and m is not None:
                self._rating_matrix[u, m] = r.rating

        self._seen = train_df.groupby("user_id")["movie_id"].apply(set).to_dict()
        self._all_movies = np.array(movies)
        self._global_mean = float(train_df["rating"].mean())
        self._user_means = train_df.groupby("user_id")["rating"].mean().to_dict()

        self._is_fitted = True
        logger.info("ItemBasedCF fitted.")
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        self._check_fitted()
        uidx = self._user_index.get(user_id)
        midx = self._item_index.get(movie_id)

        if uidx is None or midx is None:
            return self._global_mean

        item_sims = self._sim_matrix[midx]          # shape (n_movies,)
        user_ratings = self._rating_matrix[uidx]    # shape (n_movies,)
        rated_mask = user_ratings > 0
        valid_sims = item_sims[rated_mask]
        valid_ratings = user_ratings[rated_mask]

        if len(valid_sims) == 0:
            return self._user_means.get(user_id, self._global_mean)

        # Top-k items
        if len(valid_sims) > self.k:
            top_k_idx = np.argpartition(valid_sims, -self.k)[-self.k:]
            valid_sims = valid_sims[top_k_idx]
            valid_ratings = valid_ratings[top_k_idx]

        sim_sum = valid_sims.sum()
        if sim_sum <= 0:
            return self._user_means.get(user_id, self._global_mean)

        pred = np.dot(valid_sims, valid_ratings) / sim_sum
        return float(np.clip(pred, 1, 5))

    def recommend(self, user_id: int, n: int = 10, exclude_seen: bool = True) -> List[int]:
        self._check_fitted()
        seen = self._seen.get(user_id, set()) if exclude_seen else set()
        candidates = [m for m in self._all_movies if m not in seen]
        scores = {m: self.predict(user_id, m) for m in candidates}
        return sorted(scores, key=scores.get, reverse=True)[:n]

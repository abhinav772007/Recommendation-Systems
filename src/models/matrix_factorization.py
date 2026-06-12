"""
Matrix Factorisation Models
============================
  1. SVDRecommender  – Funk-SVD with stochastic gradient descent
                       (the algorithm that won the Netflix Prize)
  2. ALSRecommender  – Alternating Least Squares (explicit feedback)

Both decompose the user-item rating matrix as R ≈ P·Qᵀ + biases,
where P is the n_users × n_factors matrix and Q the n_items × n_factors matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import logging

from src.models.base import BaseRecommender

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
#  Funk-SVD (SGD)
# ══════════════════════════════════════════════════════════════════════════════

class SVDRecommender(BaseRecommender):
    """
    Funk-SVD Matrix Factorisation with Biases (SGD).

    Model:
        r̂(u,i) = μ + b_u + b_i + P[u] · Q[i]ᵀ

    where P[u] and Q[i] are latent factor vectors for user u and item i,
    and b_u, b_i are user/item bias scalars.

    Trained by minimising:
        Σ (r - r̂)² + λ (||P[u]||² + ||Q[i]||² + b_u² + b_i²)

    Parameters
    ----------
    n_factors : int
        Dimensionality of latent factor space.
    n_epochs : int
        Number of SGD passes over all training ratings.
    lr : float
        Initial learning rate.
    reg : float
        L2 regularisation coefficient.
    """

    def __init__(
        self,
        n_factors: int = 100,
        n_epochs: int = 20,
        lr: float = 0.005,
        reg: float = 0.02,
        random_state: int = 42,
    ):
        super().__init__("SVD")
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr = lr
        self.reg = reg
        self.random_state = random_state

    def fit(self, train_df: pd.DataFrame) -> "SVDRecommender":
        rng = np.random.default_rng(self.random_state)

        users = sorted(train_df["user_id"].unique())
        movies = sorted(train_df["movie_id"].unique())
        self._user_index: Dict[int, int] = {u: i for i, u in enumerate(users)}
        self._item_index: Dict[int, int] = {m: i for i, m in enumerate(movies)}
        self._index_item = {i: m for m, i in self._item_index.items()}

        n_u, n_m = len(users), len(movies)
        self._global_mean = float(train_df["rating"].mean())

        # Initialise latent factors and biases
        scale = 0.1 / np.sqrt(self.n_factors)
        self.P = rng.normal(0, scale, (n_u, self.n_factors)).astype(np.float32)
        self.Q = rng.normal(0, scale, (n_m, self.n_factors)).astype(np.float32)
        self.b_u = np.zeros(n_u, dtype=np.float32)
        self.b_i = np.zeros(n_m, dtype=np.float32)

        # Pre-encode training data
        u_arr = train_df["user_id"].map(self._user_index).values.astype(np.int32)
        m_arr = train_df["movie_id"].map(self._item_index).values.astype(np.int32)
        r_arr = train_df["rating"].values.astype(np.float32)
        n_ratings = len(r_arr)

        logger.info(
            f"SVD training: {n_u} users, {n_m} items, "
            f"{n_ratings:,} ratings, {self.n_factors} factors"
        )

        # SGD loop
        lr, reg = self.lr, self.reg
        for epoch in range(self.n_epochs):
            # Shuffle training data each epoch
            perm = rng.permutation(n_ratings)
            u_arr_s, m_arr_s, r_arr_s = u_arr[perm], m_arr[perm], r_arr[perm]

            epoch_loss = 0.0
            for idx in range(n_ratings):
                u = u_arr_s[idx]
                m = m_arr_s[idx]
                r = r_arr_s[idx]

                # Predict
                pred = (
                    self._global_mean
                    + self.b_u[u]
                    + self.b_i[m]
                    + np.dot(self.P[u], self.Q[m])
                )
                err = r - pred
                epoch_loss += err * err

                # Update biases
                self.b_u[u] += lr * (err - reg * self.b_u[u])
                self.b_i[m] += lr * (err - reg * self.b_i[m])

                # Update latent factors
                pu = self.P[u].copy()
                self.P[u] += lr * (err * self.Q[m] - reg * pu)
                self.Q[m] += lr * (err * pu - reg * self.Q[m])

            rmse = np.sqrt(epoch_loss / n_ratings)
            if (epoch + 1) % 5 == 0:
                logger.info(f"  Epoch {epoch+1}/{self.n_epochs}  train RMSE = {rmse:.4f}")

        self._seen = train_df.groupby("user_id")["movie_id"].apply(set).to_dict()
        self._all_movies = np.array(movies)

        self._is_fitted = True
        logger.info("SVD fitted.")
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        self._check_fitted()
        uidx = self._user_index.get(user_id)
        midx = self._item_index.get(movie_id)

        if uidx is None or midx is None:
            return self._global_mean

        pred = (
            self._global_mean
            + self.b_u[uidx]
            + self.b_i[midx]
            + float(np.dot(self.P[uidx], self.Q[midx]))
        )
        return float(np.clip(pred, 1, 5))

    def predict_batch(self, pairs: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        u_idx = pairs["user_id"].map(self._user_index)
        m_idx = pairs["movie_id"].map(self._item_index)

        preds = np.full(len(pairs), self._global_mean, dtype=np.float32)
        mask = u_idx.notna() & m_idx.notna()
        if mask.any():
            u_arr = u_idx[mask].astype(int).values
            m_arr = m_idx[mask].astype(int).values
            dot = np.einsum("ij,ij->i", self.P[u_arr], self.Q[m_arr])
            preds[mask.values] = (
                self._global_mean + self.b_u[u_arr] + self.b_i[m_arr] + dot
            )
        return np.clip(preds, 1, 5)

    def recommend(self, user_id: int, n: int = 10, exclude_seen: bool = True) -> List[int]:
        self._check_fitted()
        uidx = self._user_index.get(user_id)
        if uidx is None:
            return []

        seen = self._seen.get(user_id, set()) if exclude_seen else set()
        candidates = np.array([m for m in self._all_movies if m not in seen])
        candidate_idx = np.array([self._item_index[m] for m in candidates])

        scores = (
            self._global_mean
            + self.b_u[uidx]
            + self.b_i[candidate_idx]
            + self.P[uidx] @ self.Q[candidate_idx].T
        )
        top_n = np.argsort(scores)[::-1][:n]
        return candidates[top_n].tolist()


# ══════════════════════════════════════════════════════════════════════════════
#  Alternating Least Squares (ALS)
# ══════════════════════════════════════════════════════════════════════════════

class ALSRecommender(BaseRecommender):
    """
    ALS Matrix Factorisation for explicit feedback.

    At each iteration, one factor matrix is fixed and the other solved
    exactly via least squares. This is faster and more stable than SGD
    for dense ratings problems.

    Parameters
    ----------
    n_factors : int
        Number of latent factors.
    n_iterations : int
        Number of ALS sweeps (each sweep updates both P and Q once).
    reg : float
        Tikhonov regularisation to prevent over-fitting.
    """

    def __init__(
        self,
        n_factors: int = 50,
        n_iterations: int = 20,
        reg: float = 0.1,
        random_state: int = 42,
    ):
        super().__init__("ALS")
        self.n_factors = n_factors
        self.n_iterations = n_iterations
        self.reg = reg
        self.random_state = random_state

    def fit(self, train_df: pd.DataFrame) -> "ALSRecommender":
        rng = np.random.default_rng(self.random_state)

        users = sorted(train_df["user_id"].unique())
        movies = sorted(train_df["movie_id"].unique())
        self._user_index = {u: i for i, u in enumerate(users)}
        self._item_index = {m: i for i, m in enumerate(movies)}
        self._index_item = {i: m for m, i in self._item_index.items()}

        n_u, n_m = len(users), len(movies)
        self._global_mean = float(train_df["rating"].mean())

        # Build sparse rating matrix
        from scipy.sparse import csr_matrix
        u_arr = train_df["user_id"].map(self._user_index).values.astype(np.int32)
        m_arr = train_df["movie_id"].map(self._item_index).values.astype(np.int32)
        r_arr = train_df["rating"].values.astype(np.float32) - self._global_mean

        R = csr_matrix((r_arr, (u_arr, m_arr)), shape=(n_u, n_m))
        Rt = R.T.tocsr()

        # Initialise factor matrices
        self.P = rng.normal(0, 0.1, (n_u, self.n_factors)).astype(np.float64)
        self.Q = rng.normal(0, 0.1, (n_m, self.n_factors)).astype(np.float64)
        reg_I = self.reg * np.eye(self.n_factors)

        logger.info(f"ALS training: {n_u} users, {n_m} items, {self.n_factors} factors")

        logger.info(f"ALS: starting iterations …")
        for iteration in range(self.n_iterations):
            # Fix Q, solve for P row-by-row
            for u in range(n_u):
                row = R.getrow(u)
                indices = row.indices
                if len(indices) == 0:
                    continue
                Qu = self.Q[indices]                          # (n_rated, k)
                ru = row.data.astype(np.float64)              # (n_rated,)
                A = Qu.T @ Qu + reg_I                         # (k, k)
                b = Qu.T @ ru                                 # (k,)
                self.P[u] = np.linalg.solve(A, b)

            # Fix P, solve for Q row-by-row
            for m in range(n_m):
                row = Rt.getrow(m)
                indices = row.indices
                if len(indices) == 0:
                    continue
                Pm = self.P[indices]                          # (n_rated, k)
                rm = row.data.astype(np.float64)              # (n_rated,)
                A = Pm.T @ Pm + reg_I                         # (k, k)
                b = Pm.T @ rm                                 # (k,)
                self.Q[m] = np.linalg.solve(A, b)

            if (iteration + 1) % 5 == 0:
                logger.info(f"  Iteration {iteration+1}/{self.n_iterations} done")

        self._seen = train_df.groupby("user_id")["movie_id"].apply(set).to_dict()
        self._all_movies = np.array(movies)

        self._is_fitted = True
        logger.info("ALS fitted.")
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        self._check_fitted()
        uidx = self._user_index.get(user_id)
        midx = self._item_index.get(movie_id)
        if uidx is None or midx is None:
            return self._global_mean
        pred = self._global_mean + float(np.dot(self.P[uidx], self.Q[midx]))
        return float(np.clip(pred, 1, 5))

    def predict_batch(self, pairs: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        u_idx = pairs["user_id"].map(self._user_index)
        m_idx = pairs["movie_id"].map(self._item_index)
        preds = np.full(len(pairs), self._global_mean)
        mask = u_idx.notna() & m_idx.notna()
        if mask.any():
            u_arr = u_idx[mask].astype(int).values
            m_arr = m_idx[mask].astype(int).values
            dot = np.einsum("ij,ij->i", self.P[u_arr], self.Q[m_arr])
            preds[mask.values] = self._global_mean + dot
        return np.clip(preds, 1, 5)

    def recommend(self, user_id: int, n: int = 10, exclude_seen: bool = True) -> List[int]:
        self._check_fitted()
        uidx = self._user_index.get(user_id)
        if uidx is None:
            return []
        seen = self._seen.get(user_id, set()) if exclude_seen else set()
        candidates = np.array([m for m in self._all_movies if m not in seen])
        candidate_idx = np.array([self._item_index[m] for m in candidates])
        scores = self._global_mean + self.P[uidx] @ self.Q[candidate_idx].T
        top_n = np.argsort(scores)[::-1][:n]
        return candidates[top_n].tolist()

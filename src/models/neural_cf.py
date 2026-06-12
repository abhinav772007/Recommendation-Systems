"""
Neural Collaborative Filtering (NCF)
======================================
Combines Generalised Matrix Factorisation (GMF) and a Multi-Layer Perceptron
(MLP) into a single NeuMF architecture.

Reference: He et al., 2017 – "Neural Collaborative Filtering"

Architecture
------------
  GMF branch:  element-wise product of user and item embeddings
  MLP branch:  concatenation passed through dense layers
  Output:      sigmoid of (concat → dense(1))
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List
import logging

from src.models.base import BaseRecommender

logger = logging.getLogger(__name__)


# ── PyTorch Dataset ────────────────────────────────────────────────────────

class RatingDataset(Dataset):
    def __init__(self, u_arr, m_arr, r_arr):
        self.u = torch.LongTensor(u_arr)
        self.m = torch.LongTensor(m_arr)
        self.r = torch.FloatTensor(r_arr)

    def __len__(self):
        return len(self.r)

    def __getitem__(self, idx):
        return self.u[idx], self.m[idx], self.r[idx]


# ── NeuMF Network ──────────────────────────────────────────────────────────

class NeuMFNet(nn.Module):
    """
    NeuMF = GMF + MLP.

    Parameters
    ----------
    n_users, n_items : int
        Vocabulary sizes.
    gmf_factors : int
        Embedding dimension for the GMF branch.
    mlp_factors : int
        Embedding dimension for the MLP branch (per side).
    mlp_layers : list[int]
        Hidden layer widths for the MLP branch.
    dropout : float
        Dropout probability applied after each MLP layer.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        gmf_factors: int = 32,
        mlp_factors: int = 32,
        mlp_layers: List[int] = (128, 64, 32),
        dropout: float = 0.2,
    ):
        super().__init__()

        # GMF embeddings
        self.gmf_user_emb = nn.Embedding(n_users, gmf_factors)
        self.gmf_item_emb = nn.Embedding(n_items, gmf_factors)

        # MLP embeddings
        self.mlp_user_emb = nn.Embedding(n_users, mlp_factors)
        self.mlp_item_emb = nn.Embedding(n_items, mlp_factors)

        # MLP tower
        mlp_input_size = mlp_factors * 2
        layers = []
        in_size = mlp_input_size
        for out_size in mlp_layers:
            layers += [
                nn.Linear(in_size, out_size),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_size = out_size
        self.mlp = nn.Sequential(*layers)

        # Final prediction
        self.predict_layer = nn.Linear(gmf_factors + in_size, 1)
        self.output_act = nn.Sigmoid()   # normalised [0,1] → scale to [1,5]

        self._init_weights()

    def _init_weights(self):
        for emb in [self.gmf_user_emb, self.gmf_item_emb,
                    self.mlp_user_emb, self.mlp_item_emb]:
            nn.init.normal_(emb.weight, std=0.01)
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)

    def forward(self, user_ids, item_ids):
        # GMF branch
        gu = self.gmf_user_emb(user_ids)
        gi = self.gmf_item_emb(item_ids)
        gmf_out = gu * gi

        # MLP branch
        mu = self.mlp_user_emb(user_ids)
        mi = self.mlp_item_emb(item_ids)
        mlp_in = torch.cat([mu, mi], dim=1)
        mlp_out = self.mlp(mlp_in)

        # Combine
        combined = torch.cat([gmf_out, mlp_out], dim=1)
        score = self.output_act(self.predict_layer(combined)).squeeze(1)
        return score  # in [0, 1]


# ── Recommender wrapper ────────────────────────────────────────────────────

class NCFRecommender(BaseRecommender):
    """
    Neural Collaborative Filtering recommender.

    Trains NeuMFNet to predict normalised ratings (scaled to [0,1]) using
    MSE loss, then maps back to [1,5] for evaluation.
    """

    def __init__(
        self,
        gmf_factors: int = 32,
        mlp_factors: int = 32,
        mlp_layers: List[int] = (128, 64, 32),
        n_epochs: int = 15,
        batch_size: int = 2048,
        lr: float = 0.001,
        dropout: float = 0.2,
        device: str = "cpu",
        random_state: int = 42,
    ):
        super().__init__("NCF")
        self.gmf_factors = gmf_factors
        self.mlp_factors = mlp_factors
        self.mlp_layers = list(mlp_layers)
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.dropout = dropout
        self.device = torch.device(device)
        torch.manual_seed(random_state)

    def fit(self, train_df: pd.DataFrame) -> "NCFRecommender":
        users = sorted(train_df["user_id"].unique())
        movies = sorted(train_df["movie_id"].unique())
        self._user_index: Dict[int, int] = {u: i for i, u in enumerate(users)}
        self._item_index: Dict[int, int] = {m: i for i, m in enumerate(movies)}
        self._index_item = {i: m for m, i in self._item_index.items()}

        n_u, n_m = len(users), len(movies)
        self._global_mean = float(train_df["rating"].mean())
        self._r_min, self._r_max = 1.0, 5.0

        u_arr = train_df["user_id"].map(self._user_index).values.astype(np.int32)
        m_arr = train_df["movie_id"].map(self._item_index).values.astype(np.int32)
        r_arr = ((train_df["rating"].values - self._r_min) /
                 (self._r_max - self._r_min)).astype(np.float32)

        dataset = RatingDataset(u_arr, m_arr, r_arr)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True,
                            num_workers=0, pin_memory=False)

        self.model = NeuMFNet(
            n_u, n_m,
            gmf_factors=self.gmf_factors,
            mlp_factors=self.mlp_factors,
            mlp_layers=self.mlp_layers,
            dropout=self.dropout,
        ).to(self.device)

        optimiser = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimiser, patience=2, factor=0.5, verbose=False
        )

        logger.info(f"NCF training on {self.device}: {n_u} users, {n_m} items")

        for epoch in range(self.n_epochs):
            self.model.train()
            total_loss = 0.0
            for u_batch, m_batch, r_batch in loader:
                u_batch = u_batch.to(self.device)
                m_batch = m_batch.to(self.device)
                r_batch = r_batch.to(self.device)

                optimiser.zero_grad()
                preds = self.model(u_batch, m_batch)
                loss = criterion(preds, r_batch)
                loss.backward()
                optimiser.step()
                total_loss += loss.item() * len(r_batch)

            avg_loss = total_loss / len(dataset)
            scheduler.step(avg_loss)
            if (epoch + 1) % 5 == 0:
                # RMSE in [1,5] scale
                rmse = np.sqrt(avg_loss) * (self._r_max - self._r_min)
                logger.info(f"  Epoch {epoch+1}/{self.n_epochs}  train RMSE ≈ {rmse:.4f}")

        self._seen = train_df.groupby("user_id")["movie_id"].apply(set).to_dict()
        self._all_movies = np.array(movies)

        self._is_fitted = True
        logger.info("NCF fitted.")
        return self

    def _scale_back(self, norm_pred: float) -> float:
        return float(np.clip(
            norm_pred * (self._r_max - self._r_min) + self._r_min, 1, 5
        ))

    def predict(self, user_id: int, movie_id: int) -> float:
        self._check_fitted()
        uidx = self._user_index.get(user_id)
        midx = self._item_index.get(movie_id)
        if uidx is None or midx is None:
            return self._global_mean

        self.model.eval()
        with torch.no_grad():
            u_t = torch.LongTensor([uidx]).to(self.device)
            m_t = torch.LongTensor([midx]).to(self.device)
            norm = self.model(u_t, m_t).item()
        return self._scale_back(norm)

    def predict_batch(self, pairs: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        u_idx = pairs["user_id"].map(self._user_index).fillna(-1).astype(int)
        m_idx = pairs["movie_id"].map(self._item_index).fillna(-1).astype(int)
        preds = np.full(len(pairs), self._global_mean, dtype=np.float32)
        mask = (u_idx >= 0) & (m_idx >= 0)

        if mask.any():
            u_arr = u_idx[mask].values
            m_arr = m_idx[mask].values
            self.model.eval()
            with torch.no_grad():
                u_t = torch.LongTensor(u_arr).to(self.device)
                m_t = torch.LongTensor(m_arr).to(self.device)
                norm = self.model(u_t, m_t).cpu().numpy()
            preds[mask.values] = np.clip(
                norm * (self._r_max - self._r_min) + self._r_min, 1, 5
            )
        return preds

    def recommend(self, user_id: int, n: int = 10, exclude_seen: bool = True) -> List[int]:
        self._check_fitted()
        uidx = self._user_index.get(user_id)
        if uidx is None:
            return []

        seen = self._seen.get(user_id, set()) if exclude_seen else set()
        candidates = np.array([m for m in self._all_movies if m not in seen])
        candidate_idx = np.array([self._item_index[m] for m in candidates])

        self.model.eval()
        CHUNK = 2048
        all_scores = []
        with torch.no_grad():
            for start in range(0, len(candidate_idx), CHUNK):
                chunk = candidate_idx[start: start + CHUNK]
                u_t = torch.LongTensor([uidx] * len(chunk)).to(self.device)
                m_t = torch.LongTensor(chunk).to(self.device)
                scores = self.model(u_t, m_t).cpu().numpy()
                all_scores.append(scores)

        all_scores = np.concatenate(all_scores)
        top_n = np.argsort(all_scores)[::-1][:n]
        return candidates[top_n].tolist()

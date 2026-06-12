"""
Unit Tests — Evaluation Metrics
=================================
Tests correctness of RMSE, MAP@10, Precision@K, Recall@K, NDCG@K.
"""

import numpy as np
import pandas as pd
import pytest

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation.metrics import (
    rmse,
    mae,
    average_precision_at_k,
    mean_average_precision_at_k,
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    hit_rate_at_k,
    catalog_coverage,
    RELEVANCE_THRESHOLD,
)


# ── RMSE / MAE ──────────────────────────────────────────────────────────────

class TestRatingMetrics:
    def test_rmse_perfect(self):
        y = np.array([1, 2, 3, 4, 5], dtype=float)
        assert rmse(y, y) == pytest.approx(0.0)

    def test_rmse_known(self):
        y_true = np.array([3, 4, 5], dtype=float)
        y_pred = np.array([2, 4, 4], dtype=float)
        # errors: 1, 0, 1  → mse = 2/3  → rmse = sqrt(2/3)
        assert rmse(y_true, y_pred) == pytest.approx(np.sqrt(2 / 3), rel=1e-5)

    def test_mae_known(self):
        y_true = np.array([3, 4, 5], dtype=float)
        y_pred = np.array([2, 4, 4], dtype=float)
        # abs errors: 1, 0, 1  → mae = 2/3
        assert mae(y_true, y_pred) == pytest.approx(2 / 3, rel=1e-5)

    def test_rmse_symmetric(self):
        y = np.array([1.0, 3.0, 5.0])
        assert rmse(y, y + 1) == pytest.approx(rmse(y + 1, y))


# ── AP@K ────────────────────────────────────────────────────────────────────

class TestAveragePrecisionAtK:
    def test_all_relevant(self):
        recs = [1, 2, 3]
        relevant = {1, 2, 3}
        # P@1=1, P@2=1, P@3=1  → AP = 3/3 = 1.0
        assert average_precision_at_k(recs, relevant, k=3) == pytest.approx(1.0)

    def test_none_relevant(self):
        recs = [1, 2, 3]
        relevant = {4, 5, 6}
        assert average_precision_at_k(recs, relevant, k=3) == pytest.approx(0.0)

    def test_empty_relevant(self):
        assert average_precision_at_k([1, 2, 3], set(), k=3) == pytest.approx(0.0)

    def test_partial_relevant(self):
        recs = [1, 2, 3, 4, 5]
        relevant = {1, 3}
        # hits at position 1 (P=1/1) and position 3 (P=2/3) → AP = (1 + 2/3) / 2
        expected = (1.0 + 2 / 3) / 2
        assert average_precision_at_k(recs, relevant, k=5) == pytest.approx(expected)

    def test_k_cutoff_respected(self):
        recs = [1, 2, 3, 4, 5]
        relevant = {5}  # only item 5 is relevant, beyond k=3
        assert average_precision_at_k(recs, relevant, k=3) == pytest.approx(0.0)


# ── MAP@10 ──────────────────────────────────────────────────────────────────

class TestMeanAveragePrecision:
    def _make_test_df(self):
        return pd.DataFrame({
            "user_id": [1, 1, 2, 2, 3],
            "movie_id": [10, 20, 10, 30, 40],
            "rating": [5, 4, 2, 4, 5],
        })

    def test_perfect_recommendations(self):
        test_df = self._make_test_df()
        # Recommend exactly the relevant items for each user
        recs = {
            1: [10, 20],
            2: [30],
            3: [40],
        }
        map10 = mean_average_precision_at_k(recs, test_df, k=10, relevance_threshold=3.5)
        assert map10 == pytest.approx(1.0)

    def test_zero_recommendations(self):
        test_df = self._make_test_df()
        recs = {1: [99, 98], 2: [97], 3: [96]}
        map10 = mean_average_precision_at_k(recs, test_df, k=10, relevance_threshold=3.5)
        assert map10 == pytest.approx(0.0)

    def test_map_between_0_and_1(self):
        test_df = self._make_test_df()
        recs = {1: [10, 99], 2: [99, 30], 3: [40]}
        map10 = mean_average_precision_at_k(recs, test_df, k=10, relevance_threshold=3.5)
        assert 0.0 <= map10 <= 1.0


# ── Precision@K / Recall@K ──────────────────────────────────────────────────

class TestPrecisionRecall:
    def _setup(self):
        test_df = pd.DataFrame({
            "user_id": [1, 1, 1],
            "movie_id": [10, 20, 30],
            "rating": [5, 5, 2],   # 10 and 20 are relevant
        })
        recs = {1: [10, 20, 99, 98, 97, 96, 95, 94, 93, 92]}
        return test_df, recs

    def test_precision_at_10(self):
        test_df, recs = self._setup()
        p = precision_at_k(recs, test_df, k=10, relevance_threshold=3.5)
        # 2 hits out of 10 recommended
        assert p == pytest.approx(0.2)

    def test_recall_at_10(self):
        test_df, recs = self._setup()
        r = recall_at_k(recs, test_df, k=10, relevance_threshold=3.5)
        # 2 hits out of 2 relevant
        assert r == pytest.approx(1.0)


# ── NDCG@K ─────────────────────────────────────────────────────────────────

class TestNDCG:
    def _setup(self):
        test_df = pd.DataFrame({
            "user_id": [1, 1],
            "movie_id": [10, 20],
            "rating": [5, 5],
        })
        return test_df

    def test_ndcg_perfect(self):
        test_df = self._setup()
        recs = {1: [10, 20]}
        score = ndcg_at_k(recs, test_df, k=10, relevance_threshold=3.5)
        assert score == pytest.approx(1.0)

    def test_ndcg_between_0_and_1(self):
        test_df = self._setup()
        recs = {1: [99, 10, 20]}
        score = ndcg_at_k(recs, test_df, k=5, relevance_threshold=3.5)
        assert 0.0 <= score <= 1.0


# ── Hit Rate ────────────────────────────────────────────────────────────────

class TestHitRate:
    def test_all_hit(self):
        test_df = pd.DataFrame({
            "user_id": [1, 2],
            "movie_id": [10, 20],
            "rating": [5, 5],
        })
        recs = {1: [10, 99], 2: [20, 88]}
        hr = hit_rate_at_k(recs, test_df, k=5)
        assert hr == pytest.approx(1.0)

    def test_none_hit(self):
        test_df = pd.DataFrame({
            "user_id": [1, 2],
            "movie_id": [10, 20],
            "rating": [5, 5],
        })
        recs = {1: [99], 2: [88]}
        hr = hit_rate_at_k(recs, test_df, k=5)
        assert hr == pytest.approx(0.0)


# ── Coverage ─────────────────────────────────────────────────────────────────

class TestCoverage:
    def test_full_coverage(self):
        recs = {1: [1, 2, 3], 2: [4, 5, 6]}
        all_items = np.arange(1, 7)
        assert catalog_coverage(recs, all_items, k=3) == pytest.approx(1.0)

    def test_partial_coverage(self):
        recs = {1: [1, 2, 3]}
        all_items = np.arange(1, 7)
        assert catalog_coverage(recs, all_items, k=3) == pytest.approx(0.5)

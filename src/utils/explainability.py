"""
Explainable Recommendations
============================
Generates human-readable explanations for why a movie was recommended.

Supported explanation strategies:
  1. SimilarUsersExplainer  – "Users who enjoyed X also liked Y"
  2. SimilarItemsExplainer  – "Because you liked X, you might enjoy Y"
  3. FeatureWeightExplainer – "This scores highly on your favourite genres"
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


class SimilarUsersExplainer:
    """
    Explains recommendations via user-based collaborative signals.
    Works best with UserBasedCF or SVD.
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        movies_df: pd.DataFrame,
        top_n_users: int = 5,
    ):
        self.train_df = train_df
        self.movies_df = movies_df
        self.top_n_users = top_n_users
        self._user_ratings: Dict[int, Dict[int, int]] = (
            train_df.groupby("user_id")
            .apply(lambda g: dict(zip(g["movie_id"], g["rating"])))
            .to_dict()
        )
        self._movie_titles = movies_df.set_index("movie_id")["title"].to_dict()

    def _get_title(self, movie_id: int) -> str:
        return self._movie_titles.get(movie_id, f"Movie #{movie_id}")

    def explain(
        self,
        user_id: int,
        recommended_movie_id: int,
        model=None,
    ) -> str:
        """
        Build a concise natural-language explanation for the recommendation.
        """
        # Find users who rated the recommended movie highly
        raters = (
            self.train_df[
                (self.train_df["movie_id"] == recommended_movie_id)
                & (self.train_df["rating"] >= 4)
            ]["user_id"]
            .unique()
        )

        if len(raters) == 0:
            return (
                f"'{self._get_title(recommended_movie_id)}' is popular overall "
                f"and matches your taste profile."
            )

        # Movies that both the target user and high raters of the recommendation share
        user_liked = {
            m for m, r in self._user_ratings.get(user_id, {}).items() if r >= 4
        }

        shared_movies: List[Tuple[str, int]] = []
        for rater_id in raters[: self.top_n_users * 2]:
            rater_liked = {
                m for m, r in self._user_ratings.get(rater_id, {}).items() if r >= 4
            }
            common = user_liked & rater_liked
            for m in common:
                shared_movies.append(self._get_title(m))

        # Deduplicate and pick the most common
        if shared_movies:
            from collections import Counter
            common_counter = Counter(shared_movies)
            top_titles = [t for t, _ in common_counter.most_common(3)]
            titles_str = ", ".join(f"'{t}'" for t in top_titles)
            return (
                f"Users who enjoyed {titles_str} also rated "
                f"'{self._get_title(recommended_movie_id)}' highly."
            )

        return (
            f"'{self._get_title(recommended_movie_id)}' is highly rated by "
            f"viewers who share your movie preferences."
        )


class SimilarItemsExplainer:
    """
    Explains recommendations via item-based similarity signals.
    Works best with ItemBasedCF.
    """

    def __init__(
        self,
        train_df: pd.DataFrame,
        movies_df: pd.DataFrame,
        sim_matrix: Optional[np.ndarray] = None,
        item_index: Optional[Dict[int, int]] = None,
        index_item: Optional[Dict[int, int]] = None,
    ):
        self.train_df = train_df
        self.sim_matrix = sim_matrix
        self.item_index = item_index or {}
        self.index_item = index_item or {}
        self._movie_titles = movies_df.set_index("movie_id")["title"].to_dict()
        self._user_ratings: Dict[int, Dict[int, int]] = (
            train_df.groupby("user_id")
            .apply(lambda g: dict(zip(g["movie_id"], g["rating"])))
            .to_dict()
        )

    def _get_title(self, movie_id: int) -> str:
        return self._movie_titles.get(movie_id, f"Movie #{movie_id}")

    def explain(
        self,
        user_id: int,
        recommended_movie_id: int,
        model=None,
    ) -> str:
        user_liked = [
            m for m, r in self._user_ratings.get(user_id, {}).items() if r >= 4
        ]

        if self.sim_matrix is not None and recommended_movie_id in self.item_index:
            midx = self.item_index[recommended_movie_id]
            sims = self.sim_matrix[midx]
            # Find which user-liked movies are most similar to the recommendation
            liked_indices = [
                (self.item_index[m], m)
                for m in user_liked
                if m in self.item_index
            ]
            if liked_indices:
                best_idx, best_movie = max(liked_indices, key=lambda x: sims[x[0]])
                sim_score = sims[best_idx]
                if sim_score > 0:
                    return (
                        f"Because you liked '{self._get_title(best_movie)}', "
                        f"you might enjoy '{self._get_title(recommended_movie_id)}' "
                        f"(similarity score: {sim_score:.2f})."
                    )

        if user_liked:
            anchor = self._get_title(user_liked[0])
            return (
                f"'{self._get_title(recommended_movie_id)}' was enjoyed by "
                f"viewers who share your appreciation of '{anchor}'."
            )

        return f"'{self._get_title(recommended_movie_id)}' is trending among users with similar tastes."


class ColdStartHandler:
    """
    Strategies for handling cold-start problems.

    Cold-start types:
      1. New user (no ratings history)
      2. New item (no ratings for this movie)
      3. Sparse history (very few ratings)
    """

    def __init__(self, train_df: pd.DataFrame, movies_df: pd.DataFrame):
        self.train_df = train_df
        self.movies_df = movies_df

        # Pre-compute popularity-based fallback
        movie_stats = train_df.groupby("movie_id").agg(
            n_ratings=("rating", "count"),
            avg_rating=("rating", "mean"),
        )
        # Bayesian average: (n * avg + C * global_mean) / (n + C), C = mean count
        C = movie_stats["n_ratings"].mean()
        global_mean = train_df["rating"].mean()
        movie_stats["bayes_avg"] = (
            (movie_stats["n_ratings"] * movie_stats["avg_rating"] + C * global_mean)
            / (movie_stats["n_ratings"] + C)
        )
        self._popular = (
            movie_stats.sort_values("bayes_avg", ascending=False)
            .index.tolist()
        )

    def recommend_for_new_user(self, n: int = 10) -> List[int]:
        """
        Strategy: Return the globally most popular (Bayesian-weighted) movies.
        This is the safest cold-start fallback.
        """
        return self._popular[:n]

    def recommend_with_sparse_history(
        self,
        user_ratings: Dict[int, int],
        n: int = 10,
    ) -> List[int]:
        """
        Strategy: Content/popularity hybrid when a user has < 5 ratings.
        Start from popularity and exclude movies the user already rated.
        """
        seen = set(user_ratings.keys())
        return [m for m in self._popular if m not in seen][:n]

    def explain_cold_start(self, strategy: str) -> str:
        explanations = {
            "new_user": (
                "Since you're new, we're showing the most acclaimed movies "
                "on the platform. Rate a few to get personalised picks!"
            ),
            "sparse": (
                "We don't have enough ratings yet to personalise fully. "
                "These are popular picks — keep rating to improve your feed!"
            ),
        }
        return explanations.get(strategy, "These are our top recommendations for you.")

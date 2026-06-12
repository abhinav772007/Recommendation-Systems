"""
Netflix Prize Dataset Loader and Preprocessor
==============================================
Handles loading, sampling, and splitting the Netflix Prize dataset.

Dataset format:
  - combined_data_X.txt: MovieID: on one line, then UserID,Rating,Date per line
  - movie_titles.csv: MovieID,Year,Title
"""

import os
import pandas as pd
import numpy as np
from typing import Tuple, Optional
from sklearn.model_selection import train_test_split
import logging

logger = logging.getLogger(__name__)


class NetflixDataLoader:
    """
    Loads and preprocesses the Netflix Prize Dataset.
    
    Supports full-dataset loading and configurable random sampling
    for reproducible experiments under memory constraints.
    """

    def __init__(self, data_dir: str, random_state: int = 42):
        """
        Args:
            data_dir: Path to the directory containing Netflix Prize files.
            random_state: Seed for reproducibility.
        """
        self.data_dir = data_dir
        self.random_state = random_state
        self.ratings_df: Optional[pd.DataFrame] = None
        self.movies_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load_movies(self) -> pd.DataFrame:
        path = os.path.join(self.data_dir, "movie_titles.csv")

        data = []
        with open(path, encoding="latin-1") as f:
            for line in f:
                parts = line.strip().split(",", 2)  # 👈 KEY FIX

                if len(parts) < 3:
                    continue  # skip bad rows safely

                movie_id, year, title = parts
                data.append((movie_id, year, title))

        movies = pd.DataFrame(data, columns=["movie_id", "year", "title"])

        # Clean types
        movies["movie_id"] = pd.to_numeric(movies["movie_id"], errors="coerce")
        movies["year"] = pd.to_numeric(movies["year"], errors="coerce")

        movies = movies.dropna(subset=["movie_id"])
        movies["movie_id"] = movies["movie_id"].astype(int)

        self.movies_df = movies
        logger.info(f"Loaded {len(movies)} movies.")
        return movies

    def load_ratings(
        self,
        files: Optional[list] = None,
        nrows_per_file: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Parse Netflix combined_data_X.txt files into a flat DataFrame.

        Args:
            files: List of filenames to load. Defaults to all 4 files.
            nrows_per_file: If set, only this many rating rows are read
                            per file (useful for quick experiments).

        Returns:
            DataFrame with columns [user_id, movie_id, rating, date].
        """
        if files is None:
            files = [
                "combined_data_1.txt",
                "combined_data_2.txt",
                "combined_data_3.txt",
                "combined_data_4.txt",
            ]

        records = []
        current_movie = None

        for fname in files:
            fpath = os.path.join(self.data_dir, fname)
            if not os.path.exists(fpath):
                logger.warning(f"File not found: {fpath}. Skipping.")
                continue

            logger.info(f"Parsing {fname} …")
            count = 0
            with open(fpath, "r") as f:
                for line in f:
                    line = line.strip()
                    if line.endswith(":"):
                        current_movie = int(line[:-1])
                    else:
                        if nrows_per_file and count >= nrows_per_file:
                            break
                        parts = line.split(",")
                        records.append(
                            (int(parts[0]), current_movie, int(parts[1]), parts[2])
                        )
                        count += 1

        df = pd.DataFrame(records, columns=["user_id", "movie_id", "rating", "date"])
        df["date"] = pd.to_datetime(df["date"])
        df["rating"] = df["rating"].astype(np.int8)
        logger.info(f"Loaded {len(df):,} ratings.")
        self.ratings_df = df
        return df

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def sample_active_users(
        self,
        df: pd.DataFrame,
        min_ratings: int = 20,
        max_users: int = 50_000,
        max_movies: int = 5_000,
    ) -> pd.DataFrame:
        """
        Filter to a representative subset of active users and popular movies.
        This keeps the collaborative signal strong while staying tractable.

        Args:
            df: Full ratings DataFrame.
            min_ratings: Minimum number of ratings a user must have.
            max_users: Maximum users to include after filtering.
            max_movies: Maximum movies to include (by popularity).

        Returns:
            Filtered, index-reset DataFrame.
        """
        # Filter by minimum activity
        user_counts = df["user_id"].value_counts()
        active_users = user_counts[user_counts >= min_ratings].index
        df = df[df["user_id"].isin(active_users)]

        # Restrict to most popular movies first (improves matrix density)
        top_movies = df["movie_id"].value_counts().head(max_movies).index
        df = df[df["movie_id"].isin(top_movies)]

        # Sample users if still too large
        unique_users = df["user_id"].unique()
        if len(unique_users) > max_users:
            rng = np.random.default_rng(self.random_state)
            unique_users = rng.choice(unique_users, size=max_users, replace=False)
            df = df[df["user_id"].isin(unique_users)]

        df = df.reset_index(drop=True)
        logger.info(
            f"After sampling: {df['user_id'].nunique():,} users, "
            f"{df['movie_id'].nunique():,} movies, {len(df):,} ratings."
        )
        return df

    # ------------------------------------------------------------------
    # Splitting
    # ------------------------------------------------------------------

    @staticmethod
    def temporal_split(
        df: pd.DataFrame,
        test_ratio: float = 0.2,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Chronological train/test split: the most recent `test_ratio` fraction
        of each user's ratings goes to the test set.

        This simulates the real deployment scenario where we train on historical
        interactions and evaluate on future preferences.
        """
        df = df.sort_values(["user_id", "date"])
        train_rows, test_rows = [], []

        for _, group in df.groupby("user_id"):
            n = len(group)
            split = max(1, int(n * (1 - test_ratio)))
            train_rows.append(group.iloc[:split])
            test_rows.append(group.iloc[split:])

        train = pd.concat(train_rows).reset_index(drop=True)
        test = pd.concat(test_rows).reset_index(drop=True)

        # Only keep test users/movies that appear in training (cold-start guard)
        test = test[
            test["user_id"].isin(train["user_id"])
            & test["movie_id"].isin(train["movie_id"])
        ].reset_index(drop=True)

        logger.info(
            f"Train: {len(train):,} ratings  |  Test: {len(test):,} ratings"
        )
        return train, test

    @staticmethod
    def random_split(
        df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Standard random 80/20 stratified-by-user split."""
        train, test = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=df["user_id"]
        )
        train = train.reset_index(drop=True)
        test = test.reset_index(drop=True)

        # Cold-start guard
        test = test[
            test["user_id"].isin(train["user_id"])
            & test["movie_id"].isin(train["movie_id"])
        ].reset_index(drop=True)

        logger.info(
            f"Train: {len(train):,} ratings  |  Test: {len(test):,} ratings"
        )
        return train, test

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def get_user_item_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """Pivot to user×movie matrix (sparse, NaN for unrated)."""
        return df.pivot_table(
            index="user_id", columns="movie_id", values="rating"
        )

    def encode_ids(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, dict, dict]:
        """
        Map raw user/movie IDs to contiguous integer indices [0, N).
        Returns updated DataFrame and two lookup dicts.
        """
        users = {u: i for i, u in enumerate(df["user_id"].unique())}
        movies = {m: i for i, m in enumerate(df["movie_id"].unique())}
        df = df.copy()
        df["user_idx"] = df["user_id"].map(users)
        df["movie_idx"] = df["movie_id"].map(movies)
        return df, users, movies

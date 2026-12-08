"""
Collaborative Filtering & Popularity Engine for IntelliShop.

How it works (in simple terms):
1. We build a User-Item interaction matrix where rows are users, columns are
   products, and values reflect engagement strength (view=1, like=2, cart=3, purchase=5).
2. Scikit-learn's NearestNeighbors (using Cosine distance) finds users whose
   shopping behaviour matches the active user—strictly based on interaction
   patterns, never age or gender.
3. Products heavily engaged with by those similar shoppers (that the active user
   hasn't already bought) receive high collaborative scores.
4. Incremental updates: when a user clicks or buys an item, we update that user's
   row in the matrix directly in memory without rebuilding the TF-IDF catalog.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


class CollaborativeRecommender:
    """User-based NearestNeighbors collaborative filtering + popularity baseline."""

    def __init__(self, n_neighbors: int = 8) -> None:
        self.n_neighbors = n_neighbors
        self.product_ids: list[int] = []
        self.product_id_to_col: dict[int, int] = {}
        self.user_ids: list[int] = []
        self.user_id_to_row: dict[int, int] = {}
        self.matrix: np.ndarray = np.zeros((0, 0), dtype=float)
        self.nn_model: NearestNeighbors | None = None
        self.popularity_scores: dict[int, float] = {}

    def fit(
        self,
        products_df: pd.DataFrame,
        interactions_df: pd.DataFrame,
    ) -> "CollaborativeRecommender":
        """Construct the User-Item matrix, fit NearestNeighbors, and compute popularity."""
        self.product_ids = [int(pid) for pid in products_df["id"].tolist()]
        self.product_id_to_col = {pid: idx for idx, pid in enumerate(self.product_ids)}

        if not self.product_ids:
            self.matrix = np.zeros((0, 0), dtype=float)
            self.popularity_scores = {}
            self.nn_model = None
            return self

        if interactions_df.empty:
            self.user_ids = []
            self.user_id_to_row = {}
            self.matrix = np.zeros((0, len(self.product_ids)), dtype=float)
            self.popularity_scores = {pid: 0.0 for pid in self.product_ids}
            self.nn_model = None
            return self

        grouped = (
            interactions_df.groupby(["user_id", "product_id"], as_index=False)["weight"]
            .sum()
        )
        self.user_ids = sorted(int(uid) for uid in grouped["user_id"].unique())
        self.user_id_to_row = {uid: idx for idx, uid in enumerate(self.user_ids)}

        self.matrix = np.zeros((len(self.user_ids), len(self.product_ids)), dtype=float)
        for _, row in grouped.iterrows():
            uid = int(row["user_id"])
            pid = int(row["product_id"])
            if uid in self.user_id_to_row and pid in self.product_id_to_col:
                self.matrix[self.user_id_to_row[uid], self.product_id_to_col[pid]] = max(
                    0.0, float(row["weight"])
                )

        self._rebuild_nn_and_popularity()
        return self

    def _rebuild_nn_and_popularity(self) -> None:
        """Fit NearestNeighbors index and normalized popularity vector."""
        col_sums = self.matrix.sum(axis=0) if self.matrix.size > 0 else np.zeros(len(self.product_ids))
        max_pop = float(col_sums.max()) if len(col_sums) > 0 else 0.0
        self.popularity_scores = {
            pid: (float(col_sums[idx]) / max_pop if max_pop > 0 else 0.0)
            for idx, pid in enumerate(self.product_ids)
        }

        if len(self.user_ids) >= 2:
            k = min(self.n_neighbors + 1, len(self.user_ids))
            self.nn_model = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute")
            self.nn_model.fit(self.matrix)
        else:
            self.nn_model = None

    def incremental_update(self, user_id: int, product_id: int, weight_delta: float) -> None:
        """
        Incrementally update a single user's interaction vector without a full DB reload.
        """
        if product_id not in self.product_id_to_col:
            return
        col = self.product_id_to_col[product_id]
        if user_id not in self.user_id_to_row:
            self.user_id_to_row[user_id] = len(self.user_ids)
            self.user_ids.append(user_id)
            new_row = np.zeros((1, len(self.product_ids)), dtype=float)
            if self.matrix.size == 0:
                self.matrix = new_row
            else:
                self.matrix = np.vstack([self.matrix, new_row])
        row = self.user_id_to_row[user_id]
        self.matrix[row, col] = max(0.0, self.matrix[row, col] + float(weight_delta))
        self._rebuild_nn_and_popularity()

    def score_all_for_user(self, user_id: int) -> tuple[dict[int, float], float]:
        """
        Return (scores_by_product_id, confidence_in_[0,1]) for a given user.

        If the user has no interaction history (cold-start), returns empty scores
        with confidence = 0.0 so the Hybrid layer relies on content + popularity.
        """
        if (
            self.nn_model is None
            or user_id not in self.user_id_to_row
            or not self.product_ids
        ):
            return {pid: 0.0 for pid in self.product_ids}, 0.0

        row_idx = self.user_id_to_row[user_id]
        user_vec = self.matrix[row_idx : row_idx + 1]
        if float(user_vec.sum()) <= 0.0:
            return {pid: 0.0 for pid in self.product_ids}, 0.0

        distances, indices = self.nn_model.kneighbors(user_vec)
        weighted_scores = np.zeros(len(self.product_ids), dtype=float)
        sim_sum = 0.0

        for dist, neighbor_idx in zip(distances[0], indices[0]):
            if int(neighbor_idx) == row_idx:
                continue
            similarity = max(0.0, 1.0 - float(dist))
            if similarity <= 0.01:
                continue
            weighted_scores += similarity * self.matrix[int(neighbor_idx)]
            sim_sum += similarity

        if sim_sum <= 0.0 or float(weighted_scores.max()) <= 0.0:
            return {pid: 0.0 for pid in self.product_ids}, 0.0

        weighted_scores = weighted_scores / float(weighted_scores.max())
        # Confidence scales smoothly with how many interactions the user has (maxes at ~10 weight)
        confidence = float(min(1.0, user_vec.sum() / 15.0))
        scores = {
            pid: float(weighted_scores[col_idx])
            for col_idx, pid in enumerate(self.product_ids)
        }
        return scores, confidence

    def get_popularity_ranking(self, limit: int = 10) -> list[int]:
        """Return top-N product IDs ranked strictly by aggregate interaction weight."""
        ranked = sorted(
            self.popularity_scores.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        return [pid for pid, _ in ranked[:limit]]

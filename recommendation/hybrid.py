"""
Hybrid Recommendation Engine for IntelliShop.

Combines:
1. Content-Based Filtering (TF-IDF + Cosine Similarity)
2. Collaborative Filtering (User-Item Matrix + NearestNeighbors)
3. Cold-Start Handling (onboarding interests + category popularity for new users;
   feature similarity for new products)
4. Category Diversity Re-ranking (prevents single-category echo chambers)
5. Truthful Explanations tied directly to the winning score component
6. Incremental Updates (avoids retraining TF-IDF on every click)
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import pandas as pd

from database.db import (
    DEFAULT_DB_PATH,
    get_all_products_df,
    get_engine_state,
    get_interactions_df,
    get_recent_searches,
    get_user_by_id,
    get_user_preferences,
    get_wishlist_items,
    set_engine_state,
)
from recommendation.collaborative import CollaborativeRecommender
from recommendation.content_based import ContentBasedRecommender


class HybridRecommender:
    """Weighted Hybrid Recommender with cold-start, diversity, and incremental updates."""

    def __init__(
        self,
        content_weight: float | None = None,
        collab_weight: float | None = None,
        max_per_category: int | None = None,
    ) -> None:
        cw = float(
            content_weight
            if content_weight is not None
            else os.getenv("INTELLISHOP_HYBRID_CONTENT_WEIGHT", "0.50")
        )
        kw = float(
            collab_weight
            if collab_weight is not None
            else os.getenv("INTELLISHOP_HYBRID_COLLAB_WEIGHT", "0.50")
        )
        total = cw + kw if (cw + kw) > 0 else 1.0
        self.content_weight = cw / total
        self.collab_weight = kw / total
        self.max_per_category = int(
            max_per_category
            if max_per_category is not None
            else os.getenv("INTELLISHOP_DIVERSITY_MAX_PER_CATEGORY", "4")
        )

        self.content_model = ContentBasedRecommender()
        self.collab_model = CollaborativeRecommender()
        self.products_df: pd.DataFrame = pd.DataFrame()
        self.interactions_df: pd.DataFrame = pd.DataFrame()
        self.last_refreshed_at: float = 0.0

    def fit(
        self,
        products_df: pd.DataFrame,
        interactions_df: pd.DataFrame,
    ) -> "HybridRecommender":
        """Fit both underlying models on provided DataFrames (used directly in evaluation too)."""
        self.products_df = products_df.copy()
        self.interactions_df = interactions_df.copy()
        self.content_model.fit(self.products_df)
        self.collab_model.fit(self.products_df, self.interactions_df)
        self.last_refreshed_at = time.time()
        return self

    def sync_with_db(
        self,
        db_path: str | Path = DEFAULT_DB_PATH,
        force: bool = False,
    ) -> dict[str, bool]:
        """
        Incrementally synchronize models with SQLite without unnecessary retraining.
        - Catalog TF-IDF only retrains when products change (catalog_dirty == '1').
        - Collaborative matrix refreshes only when interactions changed (interactions_dirty == '1').
        """
        catalog_dirty = get_engine_state("catalog_dirty", "1", db_path=db_path) == "1"
        inter_dirty = get_engine_state("interactions_dirty", "1", db_path=db_path) == "1"

        rebuilt_content = False
        rebuilt_collab = False

        if force or self.products_df.empty or catalog_dirty:
            self.products_df = get_all_products_df(db_path=db_path)
            self.content_model.fit(self.products_df)
            set_engine_state("catalog_dirty", "0", db_path=db_path)
            rebuilt_content = True
            # If product columns changed, collaborative column alignment also updates
            inter_dirty = True

        if force or rebuilt_content or inter_dirty:
            self.interactions_df = get_interactions_df(db_path=db_path)
            self.collab_model.fit(self.products_df, self.interactions_df)
            set_engine_state("interactions_dirty", "0", db_path=db_path)
            rebuilt_collab = True

        self.last_refreshed_at = time.time()
        return {"rebuilt_content": rebuilt_content, "rebuilt_collab": rebuilt_collab}

    def record_incremental_interaction(
        self,
        user_id: int,
        product_id: int,
        weight_delta: float,
    ) -> None:
        """
        Fast O(1) in-memory update on new click/cart/order without refitting TF-IDF.
        """
        self.collab_model.incremental_update(user_id, product_id, weight_delta)

    def recommend_for_user(
        self,
        user_id: int,
        preferred_categories: list[str] | None = None,
        interest_tags: list[str] | None = None,
        top_n: int = 10,
        exclude_purchased: bool = True,
        exclude_product_ids: set[int] | None = None,
        apply_diversity: bool = True,
        db_path: str | Path | None = DEFAULT_DB_PATH,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """
        Produce top-N explainable, diverse hybrid recommendations for a user.

        Returns:
            (recommendations_list, metadata_dict_with_latency_and_mode)
        """
        t0 = time.perf_counter()

        if self.products_df.empty:
            return [], {"latency_ms": 0.0, "mode": "empty", "is_cold_start": True}

        if preferred_categories is None or interest_tags is None:
            if db_path is not None:
                prefs = get_user_preferences(user_id, db_path=db_path)
                preferred_categories = prefs["categories"]
                interest_tags = prefs["interest_tags"]
            else:
                preferred_categories = preferred_categories or []
                interest_tags = interest_tags or []

        user_inter = (
            self.interactions_df[self.interactions_df["user_id"] == user_id]
            if not self.interactions_df.empty
            else pd.DataFrame()
        )
        purchased_ids = (
            set(
                user_inter[user_inter["interaction_type"] == "purchase"]["product_id"]
                .astype(int)
                .tolist()
            )
            if not user_inter.empty
            else set()
        )
        all_interacted_products = (
            set(self.interactions_df["product_id"].astype(int).tolist())
            if not self.interactions_df.empty
            else set()
        )

        search_queries: list[str] = []
        wishlist_pids: list[int] = []
        user_profile: dict[str, Any] | None = None
        if db_path is not None:
            search_queries = get_recent_searches(user_id, limit=8, db_path=db_path)
            wish_df = get_wishlist_items(user_id, db_path=db_path)
            if not wish_df.empty:
                wishlist_pids = wish_df["product_id"].astype(int).tolist()
            user_profile = get_user_by_id(user_id, db_path=db_path)

        content_data = self.content_model.score_all_for_user(
            preferred_categories=preferred_categories,
            interest_tags=interest_tags,
            user_interactions_df=user_inter,
            search_queries=search_queries,
            wishlist_product_ids=wishlist_pids,
            user_profile=user_profile,
        )
        collab_scores, collab_confidence = self.collab_model.score_all_for_user(user_id)
        pop_scores = self.collab_model.popularity_scores

        is_cold_start = collab_confidence <= 0.01
        pref_cat_set = {c.lower() for c in preferred_categories}

        candidates: list[dict[str, Any]] = []
        excluded = exclude_product_ids or set()
        for _, row in self.products_df.iterrows():
            pid = int(row["id"])
            if pid in excluded or (exclude_purchased and pid in purchased_ids):
                continue

            c_info = content_data.get(pid, {"score": 0.0, "reason": "", "driver": "content_preference"})
            c_score = float(c_info["score"])
            k_score = float(collab_scores.get(pid, 0.0))
            p_score = float(pop_scores.get(pid, 0.0))
            cat = str(row["category"])
            is_new_product = pid not in all_interacted_products

            if is_cold_start:
                # Cold-start blend: 70% onboarding content match + 30% popularity within interest.
                # For brand-new products (0 interactions), rely strictly on content match so
                # zero popularity does not suppress relevant new arrivals.
                if is_new_product and c_score >= 0.25:
                    hybrid_score = c_score
                    reason = f"New arrival matching your interest in {cat}."
                    strategy = "New Product Match"
                else:
                    cat_pop = p_score if cat.lower() in pref_cat_set else p_score * 0.35
                    hybrid_score = 0.70 * c_score + 0.30 * cat_pop
                    if cat.lower() in pref_cat_set and p_score > 0.35 and c_score < 0.45:
                        reason = f"Popular in {cat} among shoppers with similar tastes."
                        strategy = "Cold-Start Popularity"
                    else:
                        reason = c_info["reason"] or f"Recommended because you like {cat}."
                        strategy = "Cold-Start Content"
            else:
                eff_collab_w = self.collab_weight * collab_confidence
                eff_content_w = 1.0 - eff_collab_w

                if is_new_product and c_score >= 0.45:
                    hybrid_score = max(eff_content_w * c_score, 0.55 * c_score)
                    reason = f"New arrival in {cat} based on your recent browsing."
                    strategy = "New Product Match"
                else:
                    hybrid_score = eff_content_w * c_score + eff_collab_w * k_score
                    c_contrib = eff_content_w * c_score
                    k_contrib = eff_collab_w * k_score
                    if k_contrib > c_contrib and k_score > 0.15:
                        reason = "Popular among customers with similar interests."
                        strategy = "Collaborative"
                    else:
                        reason = c_info["reason"] or f"Recommended because you like {cat}."
                        strategy = "Hybrid" if k_score > 0.1 else "Content-Based"

            item = row.to_dict()
            item["product_id"] = pid
            item["hybrid_score"] = round(float(hybrid_score), 4)
            item["content_score"] = round(c_score, 4)
            item["collab_score"] = round(k_score, 4)
            item["popularity_score"] = round(p_score, 4)
            item["profile_bonus"] = round(float(c_info.get("profile_bonus", 0.0)), 4)
            item["reason"] = reason
            item["strategy_tag"] = strategy
            candidates.append(item)

        candidates.sort(key=lambda x: (x["hybrid_score"], x["popularity_score"]), reverse=True)

        if apply_diversity:
            selected = self._apply_category_diversity(
                candidates, top_n=top_n, max_per_category=self.max_per_category
            )
        else:
            selected = candidates[:top_n]

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        eff_collab_used = 0.0 if is_cold_start else round(self.collab_weight * collab_confidence, 3)
        eff_content_used = 0.70 if is_cold_start else round(1.0 - eff_collab_used, 3)
        meta = {
            "latency_ms": elapsed_ms,
            "is_cold_start": is_cold_start,
            "collab_confidence": round(collab_confidence, 3),
            "effective_content_weight": eff_content_used,
            "effective_collab_weight": eff_collab_used,
            "search_signals_used": len(search_queries),
            "wishlist_signals_used": len(wishlist_pids),
            "mode": "Cold-Start (Onboarding + Category Popularity)" if is_cold_start else "Hybrid (Content + Collaborative)",
        }
        return selected, meta

    @staticmethod
    def _apply_category_diversity(
        ranked_items: list[dict[str, Any]],
        top_n: int,
        max_per_category: int = 4,
    ) -> list[dict[str, Any]]:
        """
        Ensure the top-N recommendations include multiple relevant categories
        instead of letting one category fill every slot.
        """
        if len(ranked_items) <= top_n:
            return ranked_items

        selected: list[dict[str, Any]] = []
        deferred: list[dict[str, Any]] = []
        cat_counts: dict[str, int] = {}

        for item in ranked_items:
            cat = str(item["category"])
            if cat_counts.get(cat, 0) < max_per_category:
                selected.append(item)
                cat_counts[cat] = cat_counts.get(cat, 0) + 1
                if len(selected) == top_n:
                    return selected
            else:
                deferred.append(item)

        # If category caps left fewer than top_n items, top up with highest-scoring deferred items
        for item in deferred:
            selected.append(item)
            if len(selected) == top_n:
                break
        return selected

    def get_trending_products(self, top_n: int = 8) -> list[dict[str, Any]]:
        """Return trending products ranked by interaction popularity with clear labels."""
        if self.products_df.empty:
            return []
        pop_scores = self.collab_model.popularity_scores
        items = []
        for _, row in self.products_df.iterrows():
            pid = int(row["id"])
            item = row.to_dict()
            item["product_id"] = pid
            item["popularity_score"] = round(float(pop_scores.get(pid, 0.0)), 4)
            item["reason"] = "Trending among IntelliShop customers."
            item["strategy_tag"] = "Trending"
            items.append(item)
        items.sort(key=lambda x: (x["popularity_score"], float(x.get("rating") or 0.0)), reverse=True)
        return self._apply_category_diversity(items, top_n=top_n, max_per_category=3)

    def get_similar_products(self, product_id: int, top_n: int = 4) -> list[dict[str, Any]]:
        """Return content-similar products hydrated with full product fields."""
        sims = self.content_model.similar_products(product_id, top_n=top_n)
        if not sims or self.products_df.empty:
            return []
        by_id = self.products_df.set_index("id")
        results: list[dict[str, Any]] = []
        for s in sims:
            pid = int(s["product_id"])
            if pid not in by_id.index:
                continue
            item = by_id.loc[pid].to_dict()
            item["product_id"] = pid
            item["similarity_score"] = round(float(s["score"]), 4)
            item["reason"] = s["reason"]
            item["strategy_tag"] = "Similar Item"
            results.append(item)
        return results

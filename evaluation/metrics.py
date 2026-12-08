"""
Recommendation Evaluation & Benchmarking Suite for IntelliShop.

Implements:
- Chronological (time-aware) train/test split so future interactions are NEVER
  used to predict past behaviour.
- Precision@K, Recall@K, NDCG@K, Catalogue Coverage (%), and average Latency (ms).
- Head-to-head comparison of:
  1. Popularity Baseline
  2. Content-Based Filtering
  3. Collaborative Filtering
  4. Hybrid Recommendation
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from database.db import (
    DEFAULT_DB_PATH,
    get_all_products_df,
    get_interactions_df,
    get_user_preferences,
)
from recommendation.collaborative import CollaborativeRecommender
from recommendation.content_based import ContentBasedRecommender
from recommendation.hybrid import HybridRecommender


def precision_at_k(recommended: list[int], relevant: set[int], k: int = 10) -> float:
    """Fraction of top-K recommended items that are relevant."""
    if k <= 0:
        return 0.0
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for pid in top_k if pid in relevant)
    return hits / float(k)


def recall_at_k(recommended: list[int], relevant: set[int], k: int = 10) -> float:
    """Fraction of all relevant items captured in the top-K list."""
    if not relevant or k <= 0:
        return 0.0
    hits = sum(1 for pid in recommended[:k] if pid in relevant)
    return hits / float(len(relevant))


def ndcg_at_k(recommended: list[int], relevant: set[int], k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain at K (binary relevance)."""
    if not relevant or k <= 0:
        return 0.0
    dcg = 0.0
    for rank, pid in enumerate(recommended[:k], start=1):
        if pid in relevant:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def catalogue_coverage(
    all_recommended: list[list[int]],
    total_products: int,
) -> float:
    """Percentage of total catalogue items recommended across evaluated users."""
    if total_products <= 0 or not all_recommended:
        return 0.0
    unique_items = {pid for rec_list in all_recommended for pid in rec_list}
    return round((len(unique_items) / float(total_products)) * 100.0, 2)


def temporal_train_test_split(
    interactions_df: pd.DataFrame,
    train_ratio: float = 0.75,
    min_user_items: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split each user's unique item interactions chronologically.
    Earlier interactions -> train_df; later interactions -> test_df.
    """
    if interactions_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    sorted_df = interactions_df.sort_values(["created_at", "id"] if "id" in interactions_df.columns else ["created_at"]).copy()

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, user_df in sorted_df.groupby("user_id"):
        # Deduplicate item sequence by first appearance time to evaluate new-item discovery
        ordered_pids = list(dict.fromkeys(user_df["product_id"].astype(int).tolist()))
        if len(ordered_pids) < min_user_items:
            train_parts.append(user_df)
            continue

        split_idx = max(1, min(len(ordered_pids) - 1, int(len(ordered_pids) * train_ratio)))
        train_pids = set(ordered_pids[:split_idx])
        test_pids = set(ordered_pids[split_idx:])

        train_parts.append(user_df[user_df["product_id"].isin(train_pids)])
        test_parts.append(user_df[user_df["product_id"].isin(test_pids)])

    train_df = pd.concat(train_parts, ignore_index=True) if train_parts else pd.DataFrame()
    test_df = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame()
    return train_df, test_df


def run_benchmark_evaluation(
    products_df: pd.DataFrame | None = None,
    interactions_df: pd.DataFrame | None = None,
    k: int = 10,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """
    Run offline evaluation comparing Popularity, Content-Based, Collaborative, and Hybrid.
    Returns summary DataFrame and split statistics.
    """
    if products_df is None:
        products_df = get_all_products_df(db_path=db_path)
    if interactions_df is None:
        interactions_df = get_interactions_df(db_path=db_path)

    if products_df.empty or interactions_df.empty:
        return {
            "metrics_df": pd.DataFrame(),
            "evaluated_users": 0,
            "train_rows": 0,
            "test_rows": 0,
        }

    train_df, test_df = temporal_train_test_split(interactions_df)
    if train_df.empty or test_df.empty:
        return {
            "metrics_df": pd.DataFrame(),
            "evaluated_users": 0,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
        }

    all_pids = [int(pid) for pid in products_df["id"].tolist()]
    total_products = len(all_pids)

    # Fit models ONLY on train_df (zero future leakage)
    content_model = ContentBasedRecommender().fit(products_df)
    collab_model = CollaborativeRecommender().fit(products_df, train_df)
    hybrid_model = HybridRecommender().fit(products_df, train_df)

    # Pre-compute global popularity ranking from train_df
    pop_ranked_all = collab_model.get_popularity_ranking(limit=total_products)

    eval_users = sorted(int(uid) for uid in test_df["user_id"].unique())
    user_prefs_cache: dict[int, dict[str, list[str]]] = {}
    for uid in eval_users:
        user_prefs_cache[uid] = get_user_preferences(uid, db_path=db_path)

    results_by_model: dict[str, dict[str, list[Any]]] = {
        name: {"p": [], "r": [], "ndcg": [], "recs": [], "ms": []}
        for name in ["Popularity Baseline", "Content-Based", "Collaborative Filtering", "Hybrid"]
    }

    for uid in eval_users:
        relevant = set(test_df[test_df["user_id"] == uid]["product_id"].astype(int).tolist())
        train_user_df = train_df[train_df["user_id"] == uid]
        seen_in_train = set(train_user_df["product_id"].astype(int).tolist())
        prefs = user_prefs_cache[uid]

        # 1. Popularity Baseline
        t0 = time.perf_counter()
        pop_rec = [pid for pid in pop_ranked_all if pid not in seen_in_train][:k]
        pop_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Content-Based
        t0 = time.perf_counter()
        c_scores = content_model.score_all_for_user(
            prefs["categories"], prefs["interest_tags"], train_user_df
        )
        c_sorted = sorted(
            ((pid, info["score"]) for pid, info in c_scores.items() if pid not in seen_in_train),
            key=lambda x: x[1],
            reverse=True,
        )
        content_rec = [pid for pid, _ in c_sorted[:k]]
        content_ms = (time.perf_counter() - t0) * 1000.0

        # 3. Collaborative Filtering
        t0 = time.perf_counter()
        k_scores, _ = collab_model.score_all_for_user(uid)
        k_sorted = sorted(
            ((pid, sc) for pid, sc in k_scores.items() if pid not in seen_in_train),
            key=lambda x: x[1],
            reverse=True,
        )
        collab_rec = [pid for pid, _ in k_sorted[:k]]
        collab_ms = (time.perf_counter() - t0) * 1000.0

        # 4. Hybrid
        t0 = time.perf_counter()
        h_items, _ = hybrid_model.recommend_for_user(
            user_id=uid,
            preferred_categories=prefs["categories"],
            interest_tags=prefs["interest_tags"],
            top_n=k,
            exclude_purchased=False,
            exclude_product_ids=seen_in_train,
            apply_diversity=True,
            db_path=None,
        )
        h_filtered = [int(it["product_id"]) for it in h_items][:k]
        hybrid_ms = (time.perf_counter() - t0) * 1000.0

        for model_name, rec_list, ms in [
            ("Popularity Baseline", pop_rec, pop_ms),
            ("Content-Based", content_rec, content_ms),
            ("Collaborative Filtering", collab_rec, collab_ms),
            ("Hybrid", h_filtered, hybrid_ms),
        ]:
            results_by_model[model_name]["p"].append(precision_at_k(rec_list, relevant, k))
            results_by_model[model_name]["r"].append(recall_at_k(rec_list, relevant, k))
            results_by_model[model_name]["ndcg"].append(ndcg_at_k(rec_list, relevant, k))
            results_by_model[model_name]["recs"].append(rec_list)
            results_by_model[model_name]["ms"].append(ms)

    summary_rows = []
    for model_name, data in results_by_model.items():
        summary_rows.append(
            {
                "Model": model_name,
                f"Precision@{k}": round(float(np.mean(data["p"])), 4),
                f"Recall@{k}": round(float(np.mean(data["r"])), 4),
                f"NDCG@{k}": round(float(np.mean(data["ndcg"])), 4),
                "Catalogue Coverage (%)": catalogue_coverage(data["recs"], total_products),
                "Avg Latency (ms)": round(float(np.mean(data["ms"])), 2),
            }
        )

    return {
        "metrics_df": pd.DataFrame(summary_rows),
        "evaluated_users": len(eval_users),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
    }

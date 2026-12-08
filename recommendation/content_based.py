"""
Content-Based Filtering Engine for IntelliShop.

How it works:
1. Each product is turned into a text profile combining its category,
   subcategory, brand, name, features, and description.
2. Scikit-learn's TfidfVectorizer converts those terms into weighted numeric vectors.
3. Cosine Similarity matches products against:
   - Explicit onboarding preferences (categories + interest tags)
   - Recent search history queries
   - Positive product interactions (views, wishlist likes, cart adds, purchases, 3-5★ reviews)
   - Negative dampening for low-rated reviews (1-2★)
   - Light contextual profile affinity (age bracket & optional gender cue, <= 10% tie-breaker)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedRecommender:
    """TF-IDF + Cosine Similarity content-based product recommender."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=3000,
        )
        self.products_df: pd.DataFrame = pd.DataFrame()
        self.tfidf_matrix = None
        self.product_id_to_idx: dict[int, int] = {}

    def fit(self, products_df: pd.DataFrame) -> "ContentBasedRecommender":
        """Build the TF-IDF matrix from the current product catalogue."""
        if products_df.empty:
            self.products_df = pd.DataFrame()
            self.tfidf_matrix = None
            self.product_id_to_idx = {}
            return self

        self.products_df = products_df.reset_index(drop=True).copy()
        self.product_id_to_idx = {
            int(pid): idx for idx, pid in enumerate(self.products_df["id"])
        }

        corpus = (
            (self.products_df["category"].fillna("") + " ") * 3
            + (self.products_df["subcategory"].fillna("") + " ") * 2
            + self.products_df["brand"].fillna("") + " "
            + (self.products_df["name"].fillna("") + " ") * 2
            + self.products_df["features"].fillna("") + " "
            + self.products_df["description"].fillna("")
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        return self

    def similar_products(
        self,
        product_id: int,
        top_n: int = 6,
    ) -> list[dict]:
        """Return the top-N most content-similar products to a given product_id."""
        if self.tfidf_matrix is None or product_id not in self.product_id_to_idx:
            return []

        idx = self.product_id_to_idx[product_id]
        sims = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).ravel()
        sims[idx] = -1.0

        ranked_indices = np.argsort(sims)[::-1][:top_n]
        source_row = self.products_df.iloc[idx]
        results: list[dict] = []
        for r_idx in ranked_indices:
            score = float(max(0.0, sims[r_idx]))
            row = self.products_df.iloc[r_idx]
            results.append(
                {
                    "product_id": int(row["id"]),
                    "score": score,
                    "reason": f"Similar in {row['category']} features to {source_row['name']}.",
                }
            )
        return results

    def _compute_profile_affinity(
        self,
        user_profile: dict[str, Any] | None,
    ) -> np.ndarray:
        """
        Compute a gentle contextual profile tie-breaker (0.0 to 0.12) from age & optional gender.
        Never overrides explicit user preferences, search queries, or behaviour.
        """
        n_products = len(self.products_df)
        bonus = np.zeros(n_products, dtype=float)
        if not user_profile or n_products == 0:
            return bonus

        gender = str(user_profile.get("gender") or "").strip().lower()
        age_raw = user_profile.get("age")
        age = int(age_raw) if age_raw is not None and pd.notna(age_raw) else None

        subcats = self.products_df["subcategory"].fillna("").str.lower()
        cats = self.products_df["category"].fillna("").str.lower()
        feats = (
            self.products_df["features"].fillna("") + " " + self.products_df["name"].fillna("")
        ).str.lower()

        if gender == "female":
            match_f = (
                subcats.isin(["women's fashion", "jewellery", "skincare", "hair care", "makeup", "bath & body"])
                | (cats == "beauty & wellness")
            ).to_numpy(dtype=float)
            bonus += 0.07 * match_f
        elif gender == "male":
            match_m = subcats.isin(["men's fashion"]).to_numpy(dtype=float)
            bonus += 0.07 * match_m

        if age is not None:
            if age <= 22:
                young_kw = r"(?:student|campus|earphones|smartwatch|sneakers|hoodie|backpack|stationery|sports)"
                bonus += 0.05 * feats.str.contains(young_kw, regex=True).to_numpy(dtype=float)
            elif age <= 34:
                pro_kw = r"(?:laptop|office|monitor|watch|coffee|wireless|shirt|chinos|serum)"
                bonus += 0.05 * feats.str.contains(pro_kw, regex=True).to_numpy(dtype=float)
            else:
                home_kw = r"(?:grocery|cookware|kitchen|atta|ghee|oil|puja|towels|storage|rice)"
                bonus += 0.05 * feats.str.contains(home_kw, regex=True).to_numpy(dtype=float)

        return np.clip(bonus, 0.0, 0.12)

    def score_all_for_user(
        self,
        preferred_categories: list[str],
        interest_tags: list[str],
        user_interactions_df: pd.DataFrame,
        search_queries: list[str] | None = None,
        wishlist_product_ids: list[int] | None = None,
        user_profile: dict[str, Any] | None = None,
    ) -> dict[int, dict]:
        """
        Compute normalized [0, 1] content-based scores and reason metadata for every product.
        Combines preferences, searches, reviews/interactions, wishlist, and light profile affinity.
        """
        if self.tfidf_matrix is None or self.products_df.empty:
            return {}

        n_products = len(self.products_df)
        pref_scores = np.zeros(n_products, dtype=float)
        history_scores = np.zeros(n_products, dtype=float)
        dislike_scores = np.zeros(n_products, dtype=float)
        search_scores = np.zeros(n_products, dtype=float)

        # 1. Explicit onboarding preferences query vector
        pref_terms = []
        for cat in preferred_categories:
            pref_terms.extend([cat] * 3)
        pref_terms.extend(interest_tags)
        pref_query = " ".join(pref_terms).strip()

        if pref_query:
            q_vec = self.vectorizer.transform([pref_query])
            pref_scores = cosine_similarity(q_vec, self.tfidf_matrix).ravel()
            pref_cat_set = {c.lower() for c in preferred_categories}
            cat_match = self.products_df["category"].str.lower().isin(pref_cat_set).to_numpy(dtype=float)
            pref_scores = np.clip(0.65 * pref_scores + 0.35 * cat_match, 0.0, 1.0)

        # 2. Recent search history query vector
        clean_searches = [s.strip() for s in (search_queries or []) if s.strip()]
        if clean_searches:
            s_vec = self.vectorizer.transform([" ".join(clean_searches)])
            search_scores = cosine_similarity(s_vec, self.tfidf_matrix).ravel()

        # 3. Positive & negative interaction/review vectors (vectorized)
        best_anchor_names: dict[int, tuple[str, str]] = {}
        pos_indices: list[int] = []
        pos_weights: list[float] = []
        neg_indices: list[int] = []
        neg_weights: list[float] = []
        anchor_map: dict[int, tuple[float, str, str]] = {}

        if not user_interactions_df.empty:
            has_type = "interaction_type" in user_interactions_df.columns
            types = (
                user_interactions_df["interaction_type"].astype(str).tolist()
                if has_type
                else ["view"] * len(user_interactions_df)
            )
            weights_col = (
                user_interactions_df["weight"].astype(float).tolist()
                if "weight" in user_interactions_df.columns
                else [1.0] * len(user_interactions_df)
            )
            for pid_val, w_val, itype in zip(
                user_interactions_df["product_id"].astype(int).tolist(),
                weights_col,
                types,
            ):
                if pid_val not in self.product_id_to_idx:
                    continue
                idx = self.product_id_to_idx[pid_val]
                if w_val > 0:
                    pos_indices.append(idx)
                    pos_weights.append(w_val)
                    prev = anchor_map.get(idx, (0.0, "", ""))
                    if w_val >= prev[0]:
                        anchor_map[idx] = (w_val, str(self.products_df.iloc[idx]["name"]), itype)
                elif w_val < 0:
                    neg_indices.append(idx)
                    neg_weights.append(abs(w_val))

        for w_pid in wishlist_product_ids or []:
            if int(w_pid) in self.product_id_to_idx:
                idx = self.product_id_to_idx[int(w_pid)]
                pos_indices.append(idx)
                pos_weights.append(2.5)
                if idx not in anchor_map:
                    anchor_map[idx] = (2.5, str(self.products_df.iloc[idx]["name"]), "like")

        if pos_indices:
            w_arr = np.asarray(pos_weights, dtype=float)[:, None]
            user_vec = np.asarray(self.tfidf_matrix[pos_indices].multiply(w_arr).sum(axis=0))
            if np.linalg.norm(user_vec) > 0:
                history_scores = cosine_similarity(user_vec, self.tfidf_matrix).ravel()
                top_anchors = sorted(
                    [(idx, w, nm, itype) for idx, (w, nm, itype) in anchor_map.items()],
                    key=lambda x: x[1],
                    reverse=True,
                )[:5]
                if top_anchors:
                    anchor_indices = [a[0] for a in top_anchors]
                    anchor_sims = cosine_similarity(
                        self.tfidf_matrix[anchor_indices], self.tfidf_matrix
                    )
                    best_a_per_col = np.argmax(anchor_sims, axis=0)
                    pids = self.products_df["id"].astype(int).tolist()
                    for col_idx, best_a in enumerate(best_a_per_col):
                        best_anchor_names[pids[col_idx]] = (
                            top_anchors[int(best_a)][2],
                            top_anchors[int(best_a)][3],
                        )

        if neg_indices:
            nw_arr = np.asarray(neg_weights, dtype=float)[:, None]
            neg_vec = np.asarray(self.tfidf_matrix[neg_indices].multiply(nw_arr).sum(axis=0))
            if np.linalg.norm(neg_vec) > 0:
                dislike_scores = cosine_similarity(neg_vec, self.tfidf_matrix).ravel()

        # 4. Contextual profile affinity (light tie-breaker from age & gender)
        profile_bonus = self._compute_profile_affinity(user_profile)

        has_history = bool(pos_indices) and float(history_scores.max()) > 0
        has_search = bool(clean_searches) and float(search_scores.max()) > 0

        if has_history and pref_query:
            combined = 0.38 * pref_scores + 0.47 * history_scores + (0.15 * search_scores if has_search else 0.0)
        elif has_history:
            combined = 0.85 * history_scores + (0.15 * search_scores if has_search else 0.0)
        elif pref_query and has_search:
            combined = 0.70 * pref_scores + 0.30 * search_scores
        elif has_search:
            combined = search_scores
        else:
            combined = pref_scores

        combined = np.clip(combined + profile_bonus - (0.25 * dislike_scores), 0.0, None)
        max_val = float(combined.max())
        if max_val > 0:
            combined = combined / max_val

        pref_cat_set = {c.lower() for c in preferred_categories}
        latest_search = clean_searches[0] if clean_searches else ""
        output: dict[int, dict] = {}
        for idx, row in self.products_df.iterrows():
            pid = int(row["id"])
            p_score = float(pref_scores[idx])
            h_score = float(history_scores[idx])
            s_score = float(search_scores[idx])
            pb_score = float(profile_bonus[idx])
            cat = str(row["category"])

            if has_search and s_score > max(p_score, h_score) and s_score > 0.2:
                reason = f"Matches your recent search for '{latest_search}'."
                driver = "content_search"
            elif h_score >= p_score and pid in best_anchor_names:
                anchor_name, anchor_type = best_anchor_names[pid]
                if anchor_type == "review":
                    reason = f"Similar to {anchor_name}, which you reviewed positively."
                else:
                    reason = f"Similar to {anchor_name} from your browsing & activity."
                driver = "content_history"
            elif cat.lower() in pref_cat_set:
                reason = f"Recommended because you selected {cat}."
                driver = "content_preference"
            elif pb_score > 0.04:
                reason = f"Picked for your profile in {cat}."
                driver = "content_profile"
            else:
                reason = f"Matches your interest profile in {cat}."
                driver = "content_preference"

            output[pid] = {
                "score": float(combined[idx]),
                "pref_score": p_score,
                "history_score": h_score,
                "search_score": s_score,
                "profile_bonus": pb_score,
                "reason": reason,
                "driver": driver,
            }
        return output

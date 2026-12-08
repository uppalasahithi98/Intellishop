"""
Basket Completion & Frequently Bought Together Engine using mlxtend.

How it works (in simple terms):
1. Each completed order is a "basket" of product IDs (e.g., [Bread, Butter, Jam]).
2. mlxtend's Apriori algorithm finds combinations of items that appear together
   frequently across customer orders.
3. Association Rules calculate:
   - Confidence: "Of all baskets containing Bread, what % also contain Butter?"
   - Lift: "How much more likely are Bread buyers to buy Butter than a random shopper?"
4. When a customer puts Bread in their cart, we recommend Butter and Jam with an
   exact explanation of the association rule.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


class BasketCompletionEngine:
    """Association-rule market basket recommender powered by mlxtend."""

    def __init__(
        self,
        min_support: float = 0.04,
        min_confidence: float = 0.3,
    ) -> None:
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.products_by_id: dict[int, dict[str, Any]] = {}
        self.rules_df: pd.DataFrame = pd.DataFrame()
        self.pair_counts: dict[int, Counter[int]] = defaultdict(Counter)

    def fit(
        self,
        products_df: pd.DataFrame,
        baskets: list[list[int]],
    ) -> "BasketCompletionEngine":
        """Mine frequent itemsets and association rules from historical baskets."""
        self.products_by_id = {
            int(row["id"]): row.to_dict() for _, row in products_df.iterrows()
        }
        self.pair_counts = defaultdict(Counter)
        self.rules_df = pd.DataFrame()

        clean_baskets = [list(dict.fromkeys(int(pid) for pid in b)) for b in baskets if len(b) >= 2]
        if not clean_baskets:
            return self

        for basket in clean_baskets:
            for a in basket:
                for b in basket:
                    if a != b:
                        self.pair_counts[a][b] += 1

        # Encode baskets into boolean matrix for mlxtend Apriori
        te = TransactionEncoder()
        encoded = te.fit(clean_baskets).transform(clean_baskets)
        basket_df = pd.DataFrame(encoded, columns=te.columns_)

        # Ensure support threshold works even when basket counts are small
        adaptive_support = max(self.min_support, 2.0 / len(clean_baskets))
        freq_sets = apriori(
            basket_df,
            min_support=min(adaptive_support, 0.5),
            use_colnames=True,
            max_len=3,
        )
        if freq_sets.empty:
            return self

        rules = association_rules(
            freq_sets,
            metric="confidence",
            min_threshold=self.min_confidence,
        )
        if not rules.empty:
            rules = rules.sort_values(["lift", "confidence"], ascending=[False, False]).reset_index(
                drop=True
            )
            self.rules_df = rules
        return self

    def recommend_for_cart(
        self,
        cart_product_ids: list[int],
        top_n: int = 4,
    ) -> list[dict[str, Any]]:
        """
        Recommend complementary items for the current shopping cart.
        Excludes items already present in cart_product_ids.
        """
        if not cart_product_ids:
            return []

        cart_set = {int(pid) for pid in cart_product_ids}
        suggestions: dict[int, dict[str, Any]] = {}

        # 1. Primary path: mlxtend association rules
        if not self.rules_df.empty:
            for _, rule in self.rules_df.iterrows():
                antecedents = {int(x) for x in rule["antecedents"]}
                consequents = {int(x) for x in rule["consequents"]}
                if not antecedents.issubset(cart_set):
                    continue
                for target_pid in consequents:
                    if target_pid in cart_set or target_pid not in self.products_by_id:
                        continue
                    conf = float(rule["confidence"])
                    lift = float(rule["lift"])
                    score = conf * lift

                    trigger_names = [
                        str(self.products_by_id[aid]["name"])
                        for aid in sorted(antecedents)
                        if aid in self.products_by_id
                    ]
                    trigger_text = ", ".join(trigger_names) if trigger_names else "your cart"

                    existing = suggestions.get(target_pid)
                    if existing is None or score > existing["rule_score"]:
                        item = dict(self.products_by_id[target_pid])
                        item["product_id"] = target_pid
                        item["rule_score"] = round(score, 4)
                        item["confidence"] = round(conf, 2)
                        item["lift"] = round(lift, 2)
                        item["reason"] = f"Frequently bought with {trigger_text}."
                        item["strategy_tag"] = "Basket Completion"
                        suggestions[target_pid] = item

        # 2. Fallback: direct pairwise co-occurrence if fewer than top_n rules matched
        if len(suggestions) < top_n:
            co_scores: Counter[int] = Counter()
            best_trigger: dict[int, int] = {}
            for cid in cart_set:
                for partner_id, cnt in self.pair_counts.get(cid, {}).items():
                    if partner_id not in cart_set and partner_id in self.products_by_id:
                        co_scores[partner_id] += cnt
                        if partner_id not in best_trigger:
                            best_trigger[partner_id] = cid

            for partner_id, cnt in co_scores.most_common():
                if partner_id in suggestions:
                    continue
                trigger_name = self.products_by_id[best_trigger[partner_id]]["name"]
                item = dict(self.products_by_id[partner_id])
                item["product_id"] = partner_id
                item["rule_score"] = float(cnt)
                item["confidence"] = 0.0
                item["lift"] = 1.0
                item["reason"] = (
                    f"Frequently purchased alongside {trigger_name} in past orders."
                )
                item["strategy_tag"] = "Frequently Bought Together"
                suggestions[partner_id] = item
                if len(suggestions) >= top_n:
                    break

        ranked = sorted(
            suggestions.values(),
            key=lambda x: (x.get("rule_score", 0.0), float(x.get("rating") or 0.0)),
            reverse=True,
        )
        return ranked[:top_n]

    def frequently_bought_together(
        self,
        product_id: int,
        top_n: int = 4,
    ) -> list[dict[str, Any]]:
        """Convenience wrapper for a single anchor product (Homepage / Details)."""
        return self.recommend_for_cart([product_id], top_n=top_n)

    def get_top_rules_summary(self, limit: int = 10) -> pd.DataFrame:
        """Return human-readable summary table of top mined association rules."""
        if self.rules_df.empty:
            return pd.DataFrame(
                columns=["If Customer Buys", "They Also Buy", "Support", "Confidence", "Lift"]
            )
        rows = []
        for _, r in self.rules_df.head(limit).iterrows():
            ant = ", ".join(
                str(self.products_by_id[int(pid)]["name"])
                for pid in r["antecedents"]
                if int(pid) in self.products_by_id
            )
            cons = ", ".join(
                str(self.products_by_id[int(pid)]["name"])
                for pid in r["consequents"]
                if int(pid) in self.products_by_id
            )
            rows.append(
                {
                    "If Customer Buys": ant,
                    "They Also Buy": cons,
                    "Support": round(float(r["support"]), 3),
                    "Confidence": round(float(r["confidence"]), 3),
                    "Lift": round(float(r["lift"]), 2),
                }
            )
        return pd.DataFrame(rows)

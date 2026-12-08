"""
Product Catalogue & Search Page for IntelliShop.
Supports search by name/brand/category/subcategory, category & subcategory filters,
brand filters, price range filtering, and sorting.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from database.db import get_all_products_df, get_user_preferences, log_search_query
from pages.ui_components import (
    get_hybrid_engine,
    render_back_button,
    render_product_card,
)


def render_products_page(user: dict[str, Any] | None) -> None:
    """Browse products filtered via the navbar category selector, search bar, or category/brand tiles."""
    render_back_button(default_fallback="home", key="products_back_btn")
    user_id = int(user["id"]) if user is not None else None
    products_df = get_all_products_df()
    engine = get_hybrid_engine()

    rec_lookup: dict[int, dict[str, Any]] = {}
    if user_id is not None:
        prefs = get_user_preferences(user_id)
        recs, _ = engine.recommend_for_user(
            user_id=user_id,
            preferred_categories=prefs["categories"],
            interest_tags=prefs["interest_tags"],
            top_n=len(products_df),
            exclude_purchased=False,
            apply_diversity=False,
        )
        rec_lookup = {int(r["product_id"]): r for r in recs}

    selected_cat = st.session_state.get("catalogue_category_filter", "All")
    selected_sub = st.session_state.get("catalogue_subcategory_filter", "All")
    selected_brand = st.session_state.get("catalogue_brand_filter", "All")
    query = str(st.session_state.get("catalogue_search_query", "") or "")

    if (
        user_id is not None
        and query.strip()
        and len(query.strip()) >= 2
        and st.session_state.get("last_logged_search") != query.strip().lower()
    ):
        log_search_query(user_id, query.strip())
        st.session_state["last_logged_search"] = query.strip().lower()

    st.markdown(
        """
        <div class="instamart-banner">
            <h1>Explore Products</h1>
            <p>Browse our curated Indian retail catalogue across categories and search results.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    filtered = products_df.copy()
    if selected_cat != "All":
        filtered = filtered[filtered["category"] == selected_cat]
    if selected_sub != "All":
        filtered = filtered[filtered["subcategory"] == selected_sub]
    if selected_brand != "All":
        filtered = filtered[filtered["brand"] == selected_brand]

    if query.strip():
        q_low = query.strip().lower()
        mask = (
            filtered["name"].str.lower().str.contains(q_low, na=False)
            | filtered["brand"].str.lower().str.contains(q_low, na=False)
            | filtered["subcategory"].str.lower().str.contains(q_low, na=False)
            | filtered["category"].str.lower().str.contains(q_low, na=False)
            | filtered["features"].str.lower().str.contains(q_low, na=False)
            | filtered["description"].str.lower().str.contains(q_low, na=False)
        )
        filtered = filtered[mask]

    enriched: list[dict[str, Any]] = []
    for _, row in filtered.iterrows():
        pid = int(row["id"])
        rec_info = rec_lookup.get(pid, {})
        item = row.to_dict()
        item["product_id"] = pid
        item["hybrid_score"] = rec_info.get("hybrid_score", 0.0)
        item["reason"] = rec_info.get("reason", "")
        enriched.append(item)

    if user_id is not None:
        enriched.sort(key=lambda x: x["hybrid_score"], reverse=True)
    else:
        enriched.sort(key=lambda x: str(x["name"]))

    active_parts = []
    if selected_cat != "All":
        active_parts.append(selected_cat)
    if selected_sub != "All":
        active_parts.append(selected_sub)
    if selected_brand != "All":
        active_parts.append(selected_brand)
    if query.strip():
        active_parts.append(f'Search: "{query.strip()}"')
    scope_txt = " · ".join(active_parts) if active_parts else "All Categories"
    st.caption(f"Showing {len(enriched)} product(s) · {scope_txt}")

    if not enriched:
        st.warning("No matching products found. Try another category or search term in the navigation bar.")
        return

    cols_per_row = 4
    for start in range(0, len(enriched), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, item in zip(cols, enriched[start : start + cols_per_row]):
            with col:
                render_product_card(
                    item,
                    user_id=user_id,
                    key_prefix="cat",
                    show_reason=(user_id is not None),
                )

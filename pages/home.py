"""
Personalised Customer Homepage for IntelliShop.
Sections:
- Welcome message
- Recommended For You
- Shop by Category (image-based tiles)
- Trending Products
- Popular Brands
- Recently Viewed
- Best Sellers
- Frequently Bought Together

Note: Zero internal algorithm names or technical scores are displayed here.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from database.db import (
    get_all_products_df,
    get_cart_items,
    get_recent_searches,
    get_recently_viewed,
    get_user_preferences,
    get_user_reviewed_products,
)
from pages.ui_components import (
    get_basket_engine,
    get_hybrid_engine,
    render_brand_strip,
    render_category_grid,
    render_product_card,
)


def _render_grid(
    items: list[dict[str, Any]],
    user_id: int,
    prefix: str,
    cols_per_row: int = 4,
    show_reason: bool = True,
) -> None:
    if not items:
        st.caption("No items to display in this section yet.")
        return
    for start in range(0, len(items), cols_per_row):
        row_items = items[start : start + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, item in zip(cols, row_items):
            with col:
                render_product_card(
                    item,
                    user_id=user_id,
                    key_prefix=prefix,
                    show_reason=show_reason,
                )


def render_home_page(user: dict[str, Any]) -> None:
    """Render natural personalised e-commerce homepage."""
    user_id = int(user["id"])
    prefs = get_user_preferences(user_id)
    engine = get_hybrid_engine()
    basket_engine = get_basket_engine()

    recs, _ = engine.recommend_for_user(
        user_id=user_id,
        preferred_categories=prefs["categories"],
        interest_tags=prefs["interest_tags"],
        top_n=8,
        apply_diversity=True,
    )

    first_name = user["name"].split(" ")[0]
    cats_label = ", ".join(prefs["categories"]) if prefs["categories"] else "all categories"
    profile_parts = []
    if user.get("age") is not None:
        profile_parts.append(f"Age {int(user['age'])}")
    if user.get("gender") and str(user.get("gender")) != "Prefer not to say":
        profile_parts.append(str(user["gender"]))
    if user.get("occupation"):
        profile_parts.append(str(user["occupation"]))
    profile_note = f" · {' · '.join(profile_parts)}" if profile_parts else ""

    # 1. Welcome message
    st.markdown(
        f"""
        <div class="instamart-banner">
            <span class="hero-pill">Personalised Storefront{profile_note}</span>
            <h1>Welcome back, {first_name}</h1>
            <p>Curated picks across <b>{cats_label}</b> tailored to your preferences, recent searches, and product reviews.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Recommended For You
    st.markdown('<div class="section-heading">Recommended For You</div>', unsafe_allow_html=True)
    _render_grid(recs, user_id=user_id, prefix="home_rec", cols_per_row=4, show_reason=True)

    # 3. Shop by Category (Image-based 6+6 tiles)
    st.markdown('<div class="section-heading">Shop by Category</div>', unsafe_allow_html=True)
    products_df = get_all_products_df()
    render_category_grid(products_df, key_prefix="home_catrow")

    # 4. Trending Products
    st.markdown('<div class="section-heading">Trending Products</div>', unsafe_allow_html=True)
    trending = engine.get_trending_products(top_n=4)
    _render_grid(trending, user_id=user_id, prefix="home_trend", cols_per_row=4, show_reason=True)

    # 5. Featured Brands
    st.markdown('<div class="section-heading">Featured Brands</div>', unsafe_allow_html=True)
    render_brand_strip(key_prefix="home_brand", limit=6)

    # 5a. Based on Your Recent Searches
    recent_searches = get_recent_searches(user_id, limit=5)
    if recent_searches:
        search_matches: list[dict[str, Any]] = []
        seen_search_ids: set[int] = set()
        if engine.content_model.vectorizer is not None and engine.content_model.tfidf_matrix is not None:
            from sklearn.metrics.pairwise import cosine_similarity

            q_vec = engine.content_model.vectorizer.transform([" ".join(recent_searches)])
            q_sims = cosine_similarity(q_vec, engine.content_model.tfidf_matrix).flatten()
            for idx in q_sims.argsort()[::-1]:
                if float(q_sims[idx]) <= 0.08:
                    break
                row = engine.content_model.products_df.iloc[idx]
                pid = int(row["id"])
                if pid not in seen_search_ids:
                    item = row.to_dict()
                    item["product_id"] = pid
                    item["reason"] = f"Matches your recent search for '{recent_searches[0]}'."
                    search_matches.append(item)
                    seen_search_ids.add(pid)
                if len(search_matches) >= 4:
                    break
        if search_matches:
            st.markdown('<div class="section-heading">Based on Your Recent Searches</div>', unsafe_allow_html=True)
            st.caption(f"Recent searches: {', '.join(recent_searches[:4])}")
            _render_grid(search_matches, user_id=user_id, prefix="home_search", cols_per_row=4, show_reason=True)

    # 5b. Inspired by Products You Reviewed
    reviewed_df = get_user_reviewed_products(user_id)
    if not reviewed_df.empty:
        liked_reviews = reviewed_df[reviewed_df["rating"] >= 3.5]
        if not liked_reviews.empty:
            anchor_row = liked_reviews.iloc[0]
            anchor_pid = int(anchor_row["product_id"])
            reviewed_ids = set(reviewed_df["product_id"].astype(int).tolist())
            review_recs = [
                it for it in engine.get_similar_products(anchor_pid, top_n=8)
                if int(it["product_id"]) not in reviewed_ids
            ][:4]
            for it in review_recs:
                it["reason"] = f"Similar to {anchor_row['name']}, which you rated {float(anchor_row['rating']):.0f}★."
            if review_recs:
                st.markdown('<div class="section-heading">Inspired by Products You Reviewed</div>', unsafe_allow_html=True)
                _render_grid(review_recs, user_id=user_id, prefix="home_rev", cols_per_row=4, show_reason=True)

    # 6. Recently Viewed
    st.markdown('<div class="section-heading">Recently Viewed</div>', unsafe_allow_html=True)
    recent_df = get_recently_viewed(user_id, limit=4)
    if recent_df.empty:
        st.caption("Products you open will appear here for quick access.")
    else:
        recent_list = []
        for _, row in recent_df.iterrows():
            item = row.to_dict()
            item["product_id"] = int(row["id"])
            item["reason"] = "Based on your recent browsing."
            recent_list.append(item)
        _render_grid(recent_list, user_id=user_id, prefix="home_recent", cols_per_row=4, show_reason=True)

    # 7. Best Sellers
    st.markdown('<div class="section-heading">Best Sellers</div>', unsafe_allow_html=True)
    pop_ids = engine.collab_model.get_popularity_ranking(limit=10)
    by_id = products_df.set_index("id")
    best_sellers = []
    seen_trend = {int(t["product_id"]) for t in trending}
    for pid in pop_ids:
        if pid in by_id.index and pid not in seen_trend:
            item = by_id.loc[pid].to_dict()
            item["product_id"] = int(pid)
            item["reason"] = "Popular among IntelliShop customers."
            best_sellers.append(item)
        if len(best_sellers) == 4:
            break
    if not best_sellers:
        best_sellers = trending[:4]
    _render_grid(best_sellers, user_id=user_id, prefix="home_best", cols_per_row=4, show_reason=True)

    # 8. Frequently Bought Together
    st.markdown('<div class="section-heading">Frequently Bought Together</div>', unsafe_allow_html=True)
    cart_df = get_cart_items(user_id)
    fbt_items: list[dict[str, Any]] = []
    anchor_label = ""
    if not cart_df.empty:
        cart_ids = cart_df["product_id"].astype(int).tolist()
        fbt_items = basket_engine.recommend_for_cart(cart_ids, top_n=4)
        anchor_label = "items in your cart"
    elif recs:
        anchor_pid = int(recs[0]["product_id"])
        fbt_items = basket_engine.frequently_bought_together(anchor_pid, top_n=4)
        anchor_label = recs[0]["name"]

    if fbt_items:
        st.caption(f"Customers who bought {anchor_label} also frequently bought:")
        _render_grid(fbt_items, user_id=user_id, prefix="home_fbt", cols_per_row=4, show_reason=True)
    else:
        st.caption("Add items to your cart to discover popular product pairings.")

    # 9. Special Offers & Everyday Value Picks (honestly priced without fabricated MRP discounts)
    st.markdown('<div class="section-heading">Special Value Picks & Everyday Bundles</div>', unsafe_allow_html=True)
    value_df = (
        products_df[products_df["price"] <= 350.0]
        .sort_values("price", ascending=True)
        .groupby("category", as_index=False)
        .first()
        .head(4)
    )
    if not value_df.empty:
        value_items = []
        for _, row in value_df.iterrows():
            it = row.to_dict()
            it["product_id"] = int(row["id"])
            it["reason"] = f"Everyday value pick in {row['category']} under ₹350."
            value_items.append(it)
        _render_grid(value_items, user_id=user_id, prefix="home_value", cols_per_row=4, show_reason=True)

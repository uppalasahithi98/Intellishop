"""
Wishlist Page for IntelliShop.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from database.db import (
    INTERACTION_WEIGHTS,
    add_to_cart,
    get_wishlist_items,
    remove_from_wishlist,
)
from pages.ui_components import (
    format_inr,
    get_hybrid_engine,
    navigate_to,
    render_back_button,
    render_product_image_html,
)


def render_wishlist_page(user: dict[str, Any]) -> None:
    """Display user's saved wishlist items with Move to Cart & Remove actions."""
    render_back_button(default_fallback="home", key="wishlist_back_btn")
    user_id = int(user["id"])
    st.markdown(
        """
        <div class="store-banner">
            <h1>Your Wishlist</h1>
            <p>Items you have saved for later. Move them straight to your cart anytime.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    wish_df = get_wishlist_items(user_id)
    if wish_df.empty:
        st.info("Your wishlist is empty. Click the heart icon on any product card to save it here.")
        if st.button("Explore Products", type="primary"):
            navigate_to("products")
            st.rerun()
        return

    cols_per_row = 4
    rows = wish_df.to_dict(orient="records")
    for start in range(0, len(rows), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, item in zip(cols, rows[start : start + cols_per_row]):
            pid = int(item["product_id"])
            with col:
                with st.container(border=True):
                    render_product_image_html(
                        str(item["image_url"]),
                        alt_text=str(item["name"]),
                        category=str(item["category"]),
                        height_px=180,
                    )
                    st.markdown(
                        f"""
                        <div class="p-brand">{item['category']} · {item['brand']}</div>
                        <div class="p-title">{item['name']}</div>
                        <div class="p-price">{format_inr(float(item['price']))}</div>
                        """,
                        unsafe_allow_html=True,
                    )
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("🛒 Move to Cart", key=f"wish_cart_{pid}", type="primary", width="stretch"):
                            add_to_cart(user_id, pid, quantity=1)
                            remove_from_wishlist(user_id, pid)
                            get_hybrid_engine().record_incremental_interaction(
                                user_id, pid, INTERACTION_WEIGHTS["cart_add"]
                            )
                            st.toast(f"Moved {item['name']} to cart.")
                            st.rerun()
                    with c2:
                        if st.button("Remove", key=f"wish_rm_{pid}", width="stretch"):
                            remove_from_wishlist(user_id, pid)
                            st.rerun()

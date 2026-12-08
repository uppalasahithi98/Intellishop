"""
Dedicated Categories Directory Page for IntelliShop.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from database.db import get_all_products_df
from pages.ui_components import (
    ALL_CATEGORIES,
    CATEGORY_SUBCATEGORIES,
    navigate_to,
    render_back_button,
    render_category_grid,
)


def render_categories_page(user: dict[str, Any] | None) -> None:
    """Display image-based category tiles plus quick subcategory chips."""
    render_back_button(default_fallback="home", key="cat_page_back_btn")

    st.markdown(
        """
        <div class="instamart-banner">
            <span class="hero-pill">Browse by Department</span>
            <h1>Shop by Category</h1>
            <p>Pick a category or jump straight into any subcategory across Grocery, Electronics, Fashion, Home, and more.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    products_df = get_all_products_df()
    render_category_grid(products_df, key_prefix="catpage_grid")

    st.markdown('<div class="section-heading">Browse Subcategories</div>', unsafe_allow_html=True)
    cols = st.columns(3)
    for idx, cat in enumerate(ALL_CATEGORIES):
        subcats = CATEGORY_SUBCATEGORIES.get(cat, [])
        if not subcats:
            continue
        with cols[idx % 3]:
            with st.container(border=True):
                st.markdown(f"**{cat}**")
                for sub in subcats:
                    if st.button(sub, key=f"catsub_{cat}_{sub}", width="stretch"):
                        st.session_state["catalogue_category_filter"] = cat
                        st.session_state["catalogue_subcategory_filter"] = sub
                        st.session_state["catalogue_brand_filter"] = "All"
                        navigate_to("products")
                        st.rerun()

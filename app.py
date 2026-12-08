"""
IntelliShop – Personalised Indian E-Commerce & Quick-Commerce Platform
Main Streamlit entry point & router.
"""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="IntelliShop | Groceries, Electronics, Fashion & Daily Essentials",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

from data.prepare_data import prepare_and_seed_database
from database.db import get_all_products_df, get_user_by_session_token
from pages.admin import render_admin_page
from pages.cart import render_cart_page
from pages.categories import render_categories_page
from pages.chatbot import render_chatbot_page
from pages.checkout import render_checkout_page
from pages.floating_assistant import render_floating_assistant
from pages.home import render_home_page
from pages.login import render_login_page
from pages.onboarding import render_onboarding_page
from pages.product_details import render_product_details_page
from pages.products import render_products_page
from pages.settings import render_settings_page
from pages.signup import render_signup_page
from pages.ui_components import (
    COOKIE_NAME,
    apply_pending_cookie_script,
    get_hybrid_engine,
    inject_custom_css,
    navigate_to,
    render_brand_strip,
    render_category_grid,
    render_product_card,
    render_sidebar_navigation,
    render_store_footer,
    render_top_navbar,
)
from pages.wishlist import render_wishlist_page


def _ensure_initialized() -> None:
    """Initialize SQLite schema and sample demo catalogue once per server run."""
    if not st.session_state.get("db_bootstrapped"):
        prepare_and_seed_database(force_reseed=False)
        st.session_state["db_bootstrapped"] = True


def render_welcome_page() -> None:
    """Customer-facing Instamart-inspired landing page."""
    products_df = get_all_products_df()

    st.markdown(
        """
        <div class="instamart-banner">
            <span class="hero-pill">Grocery · Electronics · Fashion · Home</span>
            <h1>Fresh Groceries, Electronics & Everyday Essentials</h1>
            <p>Discover curated picks from Indian and international brands with transparent INR pricing and seamless basket checkout.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_cta, _ = st.columns([1.2, 4.0])
    with c_cta:
        if st.button("Explore All Products", type="primary", width="stretch"):
            st.session_state["catalogue_category_filter"] = "All"
            st.session_state["catalogue_brand_filter"] = "All"
            navigate_to("products")
            st.rerun()

    # Image-based Category Navigation (Instamart-style 2 balanced rows of 6)
    st.markdown('<div class="section-heading">Shop by Category</div>', unsafe_allow_html=True)
    render_category_grid(products_df, key_prefix="land_catrow")

    # Popular Brands
    st.markdown('<div class="section-heading">Featured Brands</div>', unsafe_allow_html=True)
    render_brand_strip(key_prefix="land_brand", limit=6)

    # Featured Products
    st.markdown('<div class="section-heading">Featured Products</div>', unsafe_allow_html=True)
    engine = get_hybrid_engine()
    featured = engine.get_trending_products(top_n=8)
    for start in range(0, len(featured), 4):
        cols = st.columns(4)
        for col, item in zip(cols, featured[start : start + 4]):
            with col:
                render_product_card(item, user_id=None, key_prefix="land_feat", show_reason=False)


def main() -> None:
    """Main application router."""
    inject_custom_css()
    _ensure_initialized()

    # Restore persistent Remember Me or active browser session on page refresh
    if st.session_state.get("user") is None:
        cookie_token = st.context.cookies.get(COOKIE_NAME)
        if cookie_token:
            restored_user = get_user_by_session_token(cookie_token)
            if restored_user is not None:
                st.session_state["user"] = restored_user
                st.session_state["session_token"] = cookie_token
                st.session_state["session_remember_me"] = bool(restored_user.get("remember_me"))

    user = st.session_state.get("user")
    if "page" not in st.session_state:
        qp_view = str(st.query_params.get("view", "") or "").strip()
        allowed_views = {
            "home",
            "welcome",
            "categories",
            "products",
            "product_details",
            "wishlist",
            "cart",
            "checkout",
            "onboarding",
            "settings",
            "chatbot",
            "admin",
            "login",
            "signup",
        }
        if qp_view in allowed_views:
            if user is None and qp_view in {"home", "wishlist", "cart", "checkout", "onboarding", "chatbot", "admin"}:
                st.session_state["page"] = "welcome"
            else:
                st.session_state["page"] = qp_view
                if qp_view == "product_details" and st.query_params.get("pid"):
                    try:
                        st.session_state["selected_product_id"] = int(st.query_params["pid"])
                    except ValueError:
                        pass
        else:
            st.session_state["page"] = "home" if user else "welcome"

    page = st.session_state["page"]
    if st.query_params.get("view") != page:
        st.query_params["view"] = page
    if page == "product_details" and st.session_state.get("selected_product_id") is not None:
        st.query_params["pid"] = str(st.session_state["selected_product_id"])
    elif "pid" in st.query_params:
        del st.query_params["pid"]

    render_sidebar_navigation(user)
    render_top_navbar(user)

    if user is None:
        if page == "login":
            render_login_page()
        elif page == "signup":
            render_signup_page()
        elif page == "categories":
            render_categories_page(user=None)
        elif page == "products":
            render_products_page(user=None)
        elif page == "product_details":
            render_product_details_page(user=None)
        elif page == "settings":
            render_settings_page(user=None)
        else:
            render_welcome_page()
        render_floating_assistant(user=None)
        render_store_footer(user=None)
        apply_pending_cookie_script()
        return

    if page == "onboarding":
        render_onboarding_page(user)
    elif page == "categories":
        render_categories_page(user)
    elif page == "products":
        render_products_page(user)
    elif page == "product_details":
        render_product_details_page(user)
    elif page == "wishlist":
        render_wishlist_page(user)
    elif page == "cart":
        render_cart_page(user)
    elif page == "checkout":
        render_checkout_page(user)
    elif page == "settings":
        render_settings_page(user)
    elif page == "chatbot":
        render_chatbot_page(user)
    elif page == "admin":
        render_admin_page(user)
    else:
        render_home_page(user)

    render_floating_assistant(user=user)
    render_store_footer(user)
    apply_pending_cookie_script()


if __name__ == "__main__":
    main()

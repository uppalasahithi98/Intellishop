"""
Shared UI components, Swiggy Instamart-inspired storefront styling,
INR currency formatting, verified image rendering, header, and product cards.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from database.db import (
    INTERACTION_WEIGHTS,
    add_to_cart,
    create_saved_device_profile,
    create_user_session,
    get_all_products_df,
    get_cart_items,
    get_order_baskets,
    get_wishlist_items,
    is_in_wishlist,
    log_interaction,
    log_search_query,
    revoke_saved_device_profile,
    revoke_session_token,
    toggle_wishlist,
)
from recommendation.basket_completion import BasketCompletionEngine
from recommendation.hybrid import HybridRecommender

ALL_CATEGORIES = [
    "Grocery",
    "Electronics",
    "Fashion",
    "Footwear",
    "Home & Kitchen",
    "Accessories",
    "Beauty & Wellness",
    "Toys & Stationery",
    "Pet Supplies",
    "Sports & Fitness",
    "Puja Store",
]

PRIMARY_CATEGORIES = [
    "Grocery",
    "Electronics",
    "Fashion",
    "Footwear",
    "Home & Kitchen",
    "Accessories",
    "Beauty & Wellness",
    "Sports & Fitness",
]

EXTRA_CATEGORIES = [
    "Toys & Stationery",
    "Pet Supplies",
    "Puja Store",
]

CATEGORY_SUBCATEGORIES: dict[str, list[str]] = {
    "Grocery": [
        "Fresh Vegetables",
        "Fresh Fruits",
        "Dairy, Bread & Eggs",
        "Atta, Rice & Dal",
        "Masalas",
        "Oils & Ghee",
        "Snacks & Drinks",
    ],
    "Electronics": [
        "Mobiles",
        "Laptops",
        "Earphones",
        "Smartwatches",
        "Speakers",
        "Accessories",
    ],
    "Fashion": [
        "Men's Fashion",
        "Women's Fashion",
        "Casual Wear",
        "Ethnic Wear",
        "Sportswear",
    ],
    "Footwear": [
        "Shoes",
        "Sandals",
        "Slippers",
        "Sports Shoes",
    ],
    "Home & Kitchen": [
        "Kitchen Appliances",
        "Cookware",
        "Home Essentials",
        "Cleaning Products",
    ],
    "Accessories": [
        "Watches",
        "Bags",
        "Wallets",
        "Jewellery",
    ],
    "Beauty & Wellness": [
        "Skincare",
        "Hair Care",
        "Makeup",
        "Bath & Body",
    ],
    "Toys & Stationery": ["Toys & Stationery"],
    "Pet Supplies": ["Pet Supplies"],
    "Sports & Fitness": ["Sports & Fitness"],
    "Puja Store": ["Puja Store"],
}

DELIVERY_LOCATIONS = [
    "Bengaluru · 560001",
    "Hyderabad · 500081",
    "Mumbai · 400001",
    "Delhi NCR · 110001",
    "Chennai · 600001",
    "Pune · 411001",
]

POPULAR_BRANDS = [
    ("Amul", "Grocery"),
    ("Tata Sampann", "Grocery"),
    ("Haldiram's", "Grocery"),
    ("Samsung", "Electronics"),
    ("Sony", "Electronics"),
    ("Nike", "Footwear"),
    ("Apple", "Electronics"),
    ("Adidas", "Fashion"),
    ("Aashirvaad", "Grocery"),
    ("Britannia", "Grocery"),
    ("Mother Dairy", "Grocery"),
    ("Dabur", "Grocery"),
    ("boAt", "Electronics"),
    ("Noise", "Electronics"),
    ("OnePlus", "Electronics"),
    ("JBL", "Electronics"),
    ("Levi's", "Fashion"),
    ("Puma", "Fashion"),
    ("Biba", "Fashion"),
    ("Titan", "Accessories"),
    ("Fastrack", "Accessories"),
    ("Wildcraft", "Accessories"),
    ("Nivea", "Beauty & Wellness"),
    ("Prestige", "Home & Kitchen"),
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def format_inr(amount: float) -> str:
    """Format a numeric price in Indian Rupees using Indian comma grouping (e.g., ₹12,999)."""
    negative = amount < 0
    n = int(round(abs(float(amount))))
    s = str(n)
    if len(s) > 3:
        last3 = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted = ",".join(reversed(groups)) + "," + last3
    else:
        formatted = s
    prefix = "-₹" if negative else "₹"
    return f"{prefix}{formatted}"


@st.cache_data(show_spinner=False)
def get_image_src(image_url: str, fallback_category: str = "Grocery") -> str:
    """Resolve local image path to base64 JPEG URI or return verified external URL."""
    fallback_map = {
        "Grocery": "data/images/GRO-001.jpg",
        "Electronics": "data/images/ELE-001.jpg",
        "Fashion": "data/images/FAS-001.jpg",
        "Footwear": "data/images/FTW-001.jpg",
        "Home & Kitchen": "data/images/HOM-001.jpg",
        "Accessories": "data/images/ACC-001.jpg",
        "Beauty & Wellness": "data/images/BEA-001.jpg",
        "Toys & Stationery": "data/images/TOY-001.jpg",
        "Pet Supplies": "data/images/PET-001.jpg",
        "Sports & Fitness": "data/images/SPT-001.jpg",
        "Puja Store": "data/images/PUJ-001.jpg",
    }

    candidate = (image_url or "").strip()
    if candidate.startswith("http://") or candidate.startswith("https://") or candidate.startswith("data:"):
        return candidate

    rel_path = candidate if candidate else fallback_map.get(fallback_category, "data/images/GRO-001.jpg")
    full_path = PROJECT_ROOT / rel_path
    if not full_path.exists():
        full_path = PROJECT_ROOT / fallback_map.get(fallback_category, "data/images/GRO-001.jpg")

    if full_path.exists():
        raw = full_path.read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    return ""


def get_fallback_image_src(category: str = "Grocery") -> str:
    """Return a verified fallback JPEG data URI if an external image URL fails to load."""
    return get_image_src("", fallback_category=category)


def render_product_image_html(
    image_url: str,
    alt_text: str,
    category: str = "Grocery",
    height_px: int = 165,
    rounded: bool = False,
) -> None:
    """Render a clean, uniform product image box using object-fit: contain and onerror fallback."""
    src = get_image_src(image_url, fallback_category=category)
    fallback_src = get_fallback_image_src(category)
    safe_alt = html.escape(alt_text)
    radius_css = "border-radius: 50%;" if rounded else "border-radius: 10px;"
    st.markdown(
        f"""
        <div class="product-img-wrap" style="height:{height_px}px;{radius_css}">
            <img src="{src}" alt="{safe_alt}"
                 onerror="this.onerror=null;if('{fallback_src}')this.src='{fallback_src}';" />
        </div>
        """,
        unsafe_allow_html=True,
    )


def inject_custom_css() -> None:
    """Inject clean Swiggy Instamart / Flipkart-inspired storefront CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }
        [data-testid="stToolbarActions"],
        [data-testid="stDecoration"],
        [data-testid="stStatusWidget"],
        [data-testid="InputInstructions"],
        #stChatInputInstructions,
        .stAppDeployButton {
            display: none !important;
            visibility: hidden !important;
        }
        header[data-testid="stHeader"] {
            height: 2.6rem !important;
            background: transparent !important;
        }
        section[data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E5E7EB !important;
        }
        .sidebar-brand-box {
            background: linear-gradient(135deg, #0F172A, #1E3A8A);
            color: #FFFFFF;
            padding: 0.85rem 1rem;
            border-radius: 12px;
            margin-bottom: 0.75rem;
        }
        .sidebar-brand-title {
            font-size: 1.5rem;
            font-weight: 800;
            letter-spacing: -0.02em;
            color: #FFFFFF;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.74rem;
            color: #CBD5E1;
            margin: 0.15rem 0 0 0;
        }
        .header-user-pill {
            display: flex;
            align-items: center;
            justify-content: center;
            height: 44px;
            border-radius: 12px;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            color: #0F172A;
            font-size: 0.88rem;
            font-weight: 700;
            padding: 0 0.75rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .stApp {
            background-color: #FFFFFF;
        }
        .block-container {
            padding-top: 0.55rem !important;
            padding-bottom: 5rem !important;
            max-width: 1280px !important;
        }
        /* Highlighted Sleek Instamart-style Header */
        .nav-bottom-divider {
            height: 1px;
            background: #F1F5F9;
            margin: 0.35rem 0 0.85rem 0;
        }
        .st-key-header_logo_home button {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            padding: 0.1rem 0.25rem !important;
            justify-content: flex-start !important;
            min-height: 46px !important;
        }
        .st-key-header_logo_home button p {
            font-size: 2.15rem !important;
            font-weight: 900 !important;
            letter-spacing: -0.04em !important;
            line-height: 1.05 !important;
            white-space: nowrap !important;
            background: linear-gradient(90deg, #EA580C 0%, #FC8019 45%, #0F172A 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0 !important;
        }
        .st-key-header_logo_home button:hover p {
            opacity: 0.9;
        }
        /* Highlighted Professional Search Bar & Vector Magnifying Glass Button */
        .st-key-header_search_box [data-baseweb="input"] {
            background: #FFFFFF !important;
            border: 1.5px solid #94A3B8 !important;
            border-radius: 12px !important;
            min-height: 48px !important;
            padding: 0 0.65rem !important;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08) !important;
            transition: all 0.2s ease !important;
        }
        .st-key-header_search_box [data-baseweb="input"]:focus-within {
            background: #FFFFFF !important;
            border-color: #0F172A !important;
            box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14) !important;
        }
        .st-key-header_search_box input {
            font-size: 0.98rem !important;
            font-weight: 500 !important;
            color: #0F172A !important;
        }
        .st-key-header_search_go button {
            min-height: 48px !important;
            border-radius: 12px !important;
            background-color: #0F172A !important;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='20' height='20' viewBox='0 0 24 24' fill='none' stroke='%23FFFFFF' stroke-width='2.25' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cpath d='m21 21-4.3-4.3'/%3E%3C/svg%3E") !important;
            background-repeat: no-repeat !important;
            background-position: center !important;
            background-size: 19px 19px !important;
            border: 1px solid #0F172A !important;
            color: transparent !important;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.14) !important;
            transition: transform 0.15s ease, background-color 0.15s ease !important;
        }
        .st-key-header_search_go button p {
            color: transparent !important;
            font-size: 0 !important;
        }
        .st-key-header_search_go button:hover {
            background-color: #1E293B !important;
            transform: translateY(-1px);
        }
        .st-key-header_login_btn button {
            min-height: 44px !important;
            border-radius: 12px !important;
            border: 1px solid #E2E8F0 !important;
            background: #FFFFFF !important;
            color: #0F172A !important;
            font-weight: 700 !important;
        }
        /* Clean Light Editorial Hero Strip */
        .instamart-banner {
            background: linear-gradient(120deg, #FFF7ED 0%, #FFFFFF 48%, #EFF6FF 100%);
            border: 1px solid #F1F5F9;
            border-radius: 18px;
            padding: 1.35rem 1.75rem;
            margin: 0.2rem 0 1.15rem 0;
            box-shadow: 0 4px 20px rgba(15, 23, 42, 0.04);
        }
        .hero-pill {
            display: inline-block;
            background: #FFF7ED;
            color: #EA580C;
            border: 1px solid #FDBA74;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 3px 10px;
            border-radius: 999px;
            margin-bottom: 0.45rem;
        }
        .instamart-banner h1 {
            color: #0F172A !important;
            font-size: 1.65rem !important;
            font-weight: 800 !important;
            margin: 0 0 0.25rem 0 !important;
            letter-spacing: -0.025em;
        }
        .instamart-banner p {
            color: #475569;
            font-size: 0.95rem;
            margin: 0;
        }
        /* Smooth hover elevation on product & info cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border-radius: 16px !important;
            border-color: #EEF2F6 !important;
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:hover {
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
            border-color: #CBD5E1 !important;
        }
        /* Instamart-Style Borderless Pastel Category Tile */
        .cat-squircle {
            width: 100%;
            height: 108px;
            margin: 0 auto 4px auto;
            border-radius: 18px;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 12px;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
            overflow: hidden;
        }
        .cat-squircle img {
            max-width: 100%;
            max-height: 100%;
            width: auto;
            height: auto;
            object-fit: contain;
            display: block;
            transition: transform 0.2s ease;
        }
        .cat-tile-wrap:hover .cat-squircle {
            transform: translateY(-3px);
            box-shadow: 0 8px 18px rgba(15, 23, 42, 0.08);
        }
        .cat-tile-wrap:hover .cat-squircle img {
            transform: scale(1.07);
        }
        /* Clean borderless Instamart-style category label below tile */
        [class*="st-key-land_catrow_"] button,
        [class*="st-key-home_catrow_"] button,
        [class*="st-key-catpage_grid_"] button,
        [class*="st-key-catstrip_"] button {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            border-radius: 8px !important;
            padding: 0.15rem 0.15rem !important;
            min-height: 30px !important;
            transition: color 0.15s ease !important;
        }
        [class*="st-key-land_catrow_"] button p,
        [class*="st-key-home_catrow_"] button p,
        [class*="st-key-catpage_grid_"] button p,
        [class*="st-key-catstrip_"] button p {
            white-space: normal !important;
            line-height: 1.25 !important;
            text-align: center !important;
            font-size: 0.84rem !important;
            font-weight: 600 !important;
            color: #1F2937 !important;
            margin: 0 !important;
        }
        [class*="st-key-land_catrow_"] button:hover,
        [class*="st-key-home_catrow_"] button:hover,
        [class*="st-key-catpage_grid_"] button:hover,
        [class*="st-key-catstrip_"] button:hover {
            background: #FFF7ED !important;
        }
        [class*="st-key-land_catrow_"] button:hover p,
        [class*="st-key-home_catrow_"] button:hover p,
        [class*="st-key-catpage_grid_"] button:hover p,
        [class*="st-key-catstrip_"] button:hover p {
            color: #EA580C !important;
        }
        /* Brand Strip Polish */
        .brand-avatar {
            width: 44px;
            height: 44px;
            border-radius: 50%;
            margin: 0 auto 6px auto;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 1.05rem;
            color: #FFFFFF;
            background: linear-gradient(135deg, #0F172A, #2563EB);
        }
        [class*="st-key-land_brand_"] button,
        [class*="st-key-home_brand_"] button,
        [class*="st-key-brandstrip_"] button {
            background: #F8FAFC !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 999px !important;
            min-height: 32px !important;
            padding: 0.2rem 0.5rem !important;
        }
        [class*="st-key-land_brand_"] button p,
        [class*="st-key-home_brand_"] button p,
        [class*="st-key-brandstrip_"] button p {
            white-space: nowrap !important;
            font-size: 0.78rem !important;
            font-weight: 700 !important;
            color: #1E293B !important;
            margin: 0 !important;
        }
        [class*="st-key-land_brand_"] button:hover,
        [class*="st-key-home_brand_"] button:hover,
        [class*="st-key-brandstrip_"] button:hover {
            background: #EFF6FF !important;
            border-color: #2563EB !important;
        }
        /* Product Image Container */
        .product-img-wrap {
            width: 100%;
            background: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 8px;
            border: 1px solid #F1F5F9;
            margin-bottom: 0.45rem;
            overflow: hidden;
        }
        .product-img-wrap img {
            max-width: 100%;
            max-height: 100%;
            width: auto;
            height: auto;
            object-fit: contain;
            display: block;
            transition: transform 0.18s ease;
        }
        .product-img-wrap:hover img {
            transform: scale(1.04);
        }
        .p-brand {
            font-size: 0.74rem;
            font-weight: 700;
            color: #FC8019;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.12rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .p-title {
            font-size: 0.93rem;
            font-weight: 600;
            color: #111827;
            line-height: 1.32;
            min-height: 2.65em;
            margin-bottom: 0.22rem;
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
        }
        .p-sub {
            font-size: 0.74rem;
            color: #6B7280;
            margin-bottom: 0.28rem;
        }
        .p-price-row {
            display: flex;
            align-items: baseline;
            gap: 7px;
            margin-bottom: 0.3rem;
        }
        .p-price {
            font-size: 1.12rem;
            font-weight: 800;
            color: #111827;
        }
        .p-mrp {
            font-size: 0.82rem;
            color: #9CA3AF;
            text-decoration: line-through;
        }
        .p-off {
            font-size: 0.75rem;
            font-weight: 700;
            color: #15803D;
        }
        .rating-badge {
            display: inline-block;
            background: #15803D;
            color: #FFFFFF;
            font-size: 0.71rem;
            font-weight: 700;
            padding: 1px 6px;
            border-radius: 4px;
            margin-bottom: 0.25rem;
        }
        .p-reason {
            font-size: 0.76rem;
            color: #374151;
            background: #F8FAFC;
            border-left: 3px solid #FC8019;
            padding: 0.3rem 0.5rem;
            border-radius: 4px;
            margin-bottom: 0.45rem;
            min-height: 36px;
            line-height: 1.3;
        }
        .section-heading {
            font-size: 1.18rem;
            font-weight: 800;
            color: #111827;
            margin: 1.1rem 0 0.55rem 0;
            letter-spacing: -0.01em;
        }
        .store-footer {
            margin-top: 2.5rem;
            padding: 1rem 0;
            border-top: 1px solid #E5E7EB;
            color: #6B7280;
            font-size: 0.80rem;
            text-align: center;
        }
        /* Floating circular bottom-right Assistant button */
        .st-key-floating_ai_btn {
            position: fixed !important;
            bottom: 24px !important;
            right: 24px !important;
            z-index: 9999 !important;
            width: auto !important;
        }
        .st-key-floating_ai_btn button {
            width: 58px !important;
            height: 58px !important;
            border-radius: 50% !important;
            background: linear-gradient(135deg, #FC8019, #EA580C) !important;
            color: #FFFFFF !important;
            border: 2px solid #FFFFFF !important;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.26) !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            padding: 0 !important;
            transition: transform 0.2s ease, box-shadow 0.2s ease !important;
        }
        .st-key-floating_ai_btn button p {
            font-size: 0.95rem !important;
            font-weight: 800 !important;
            color: #FFFFFF !important;
            margin: 0 !important;
            line-height: 1 !important;
            letter-spacing: 0.02em !important;
        }
        .st-key-floating_ai_btn button:hover {
            transform: scale(1.08);
            box-shadow: 0 12px 28px rgba(234, 88, 12, 0.36) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def get_hybrid_engine() -> HybridRecommender:
    """Return session HybridRecommender, syncing incrementally if SQLite changed."""
    if "hybrid_engine" not in st.session_state:
        st.session_state["hybrid_engine"] = HybridRecommender()
    engine: HybridRecommender = st.session_state["hybrid_engine"]
    engine.sync_with_db()
    return engine


def get_basket_engine(force: bool = False) -> BasketCompletionEngine:
    """Return session BasketCompletionEngine fitted on completed order baskets."""
    if "basket_engine" not in st.session_state or force:
        products_df = get_all_products_df()
        baskets = get_order_baskets()
        engine = BasketCompletionEngine().fit(products_df, baskets)
        st.session_state["basket_engine"] = engine
    return st.session_state["basket_engine"]


def record_user_action(user_id: int, product_id: int, interaction_type: str) -> None:
    """Persist interaction in SQLite and incrementally update in-memory user vectors."""
    log_interaction(user_id=user_id, product_id=product_id, interaction_type=interaction_type)
    if "hybrid_engine" in st.session_state:
        st.session_state["hybrid_engine"].record_incremental_interaction(
            user_id=user_id,
            product_id=product_id,
            weight_delta=INTERACTION_WEIGHTS[interaction_type],
        )


COOKIE_NAME = "intellishop_session"
SAVED_PROFILES_COOKIE = "intellishop_saved_profiles"


def get_saved_profile_tokens() -> list[str]:
    """Read saved-account quick-login tokens stored in the browser cookie."""
    raw = str(st.context.cookies.get(SAVED_PROFILES_COOKIE) or "").strip()
    if not raw:
        return []
    return [t for t in raw.split("|") if t.strip()]


def issue_login_session(
    user: dict[str, Any],
    remember_me: bool = False,
    save_profile: bool = False,
) -> None:
    """Persist server-side session token, optional 1-click device profile, and schedule browser cookies."""
    raw_token, max_age = create_user_session(int(user["id"]), remember_me=remember_me)
    safe_user = dict(user)
    safe_user["remember_me"] = bool(remember_me)
    st.session_state["user"] = safe_user
    st.session_state["session_token"] = raw_token
    st.session_state["session_remember_me"] = bool(remember_me)
    st.session_state["pending_cookie_action"] = ("set", raw_token, max_age)
    if save_profile:
        saved_tok = create_saved_device_profile(int(user["id"]))
        existing = get_saved_profile_tokens()
        merged = [saved_tok] + [t for t in existing if t != saved_tok]
        st.session_state["pending_saved_cookie_action"] = "|".join(merged[:5])
    st.session_state["nav_history"] = []
    st.session_state.pop("chat_history", None)


def forget_saved_profile(raw_token: str) -> None:
    """Revoke a saved quick-login token and remove it from the browser's saved profiles cookie."""
    revoke_saved_device_profile(raw_token)
    remaining = [t for t in get_saved_profile_tokens() if t != raw_token]
    st.session_state["pending_saved_cookie_action"] = "|".join(remaining)


def logout_user() -> None:
    """Revoke active session token in SQLite, clear session state, and remove cookie."""
    raw_token = st.session_state.get("session_token") or st.context.cookies.get(COOKIE_NAME)
    revoke_session_token(raw_token)
    for k in [
        "user",
        "session_token",
        "session_remember_me",
        "selected_product_id",
        "chat_history",
        "nav_history",
        "header_search_query",
        "header_search_box",
        "catalogue_search_query",
        "catalogue_search_input",
        "buy_now_item",
        "last_logged_search",
    ]:
        st.session_state.pop(k, None)
    st.session_state["pending_cookie_action"] = ("clear", "", 0)
    st.session_state["page"] = "welcome"


def apply_pending_cookie_script() -> None:
    """Execute deferred cookie write/clear in the parent document without blocking reruns."""
    cookie_updates: list[str] = []

    action = st.session_state.pop("pending_cookie_action", None)
    if action:
        mode, token, max_age = action
        if mode == "set" and token:
            max_age_clause = f"; Max-Age={int(max_age)}" if int(max_age) > 0 else ""
            cookie_updates.append(f"{COOKIE_NAME}={token}; path=/; SameSite=Lax{max_age_clause}")
        elif mode == "clear":
            cookie_updates.append(f"{COOKIE_NAME}=; path=/; Max-Age=0; SameSite=Lax")

    saved_val = st.session_state.pop("pending_saved_cookie_action", None)
    if saved_val is not None:
        if saved_val:
            cookie_updates.append(
                f"{SAVED_PROFILES_COOKIE}={saved_val}; path=/; SameSite=Lax; Max-Age=7776000"
            )
        else:
            cookie_updates.append(
                f"{SAVED_PROFILES_COOKIE}=; path=/; Max-Age=0; SameSite=Lax"
            )

    if not cookie_updates:
        return

    components.html(
        f"""
        <script>
        (function() {{
            const updates = {cookie_updates!r};
            for (const c of updates) {{
                try {{
                    window.parent.document.cookie = c;
                }} catch (e) {{
                    document.cookie = c;
                }}
            }}
        }})();
        </script>
        """,
        height=0,
    )


def navigate_to(
    page: str,
    selected_product_id: int | None = None,
    *,
    push_history: bool = True,
) -> None:
    """Update session navigation target cleanly while preserving back-navigation trail."""
    prev_page = st.session_state.get("page")
    prev_pid = st.session_state.get("selected_product_id")
    if page in {"home", "welcome"}:
        st.session_state["nav_history"] = []
    elif push_history and prev_page and prev_page != page and prev_page not in {"login", "signup"}:
        history = list(st.session_state.get("nav_history", []))
        entry = (str(prev_page), int(prev_pid) if prev_pid is not None else None)
        if not history or history[-1] != entry:
            history.append(entry)
        st.session_state["nav_history"] = history[-15:]

    st.session_state["page"] = page
    if selected_product_id is not None:
        st.session_state["selected_product_id"] = int(selected_product_id)


def navigate_back(default_fallback: str = "home") -> None:
    """Return to the previous visited page without clearing cart, wishlist, or login state."""
    current = st.session_state.get("page")
    history = list(st.session_state.get("nav_history", []))
    target_page = default_fallback
    target_pid: int | None = None
    while history:
        cand_page, cand_pid = history.pop()
        if cand_page != current and cand_page not in {"login", "signup"}:
            target_page = cand_page
            target_pid = cand_pid
            break
    st.session_state["nav_history"] = history
    if target_page == "home" and st.session_state.get("user") is None:
        target_page = "welcome"
    st.session_state["page"] = target_page
    if target_pid is not None:
        st.session_state["selected_product_id"] = int(target_pid)


def render_back_button(default_fallback: str = "home", key: str = "page_back_btn") -> None:
    """Render a consistent Back button on inner pages (never shown on main homepage)."""
    current_page = st.session_state.get("page")
    if current_page in {"home", "welcome"}:
        return
    fallback = "welcome" if (default_fallback == "home" and st.session_state.get("user") is None) else default_fallback
    if st.button("← Back", key=key):
        navigate_back(default_fallback=fallback)
        st.rerun()


def render_sidebar_navigation(user: dict[str, Any] | None) -> None:
    """Render collapsible left sidebar navigation with IntelliShop logo, counts, and active state."""
    current_page = st.session_state.get("page", "home" if user else "welcome")
    cart_count = 0
    wish_count = 0
    if user is not None:
        uid = int(user["id"])
        cart_df = get_cart_items(uid)
        wish_df = get_wishlist_items(uid)
        cart_count = int(cart_df["quantity"].sum()) if not cart_df.empty else 0
        wish_count = len(wish_df)

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand-box">
                <div class="sidebar-brand-title">🛒 IntelliShop</div>
                <div class="sidebar-brand-sub">Personalised Indian Retail</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if user is not None:
            remember_note = "Remembered session" if user.get("remember_me") or st.session_state.get("session_remember_me") else "Standard session"
            st.caption(f"Signed in as **{user['name']}** · {remember_note}")
        else:
            st.caption("Browsing as Guest")

        home_target = "home" if user is not None else "welcome"
        if st.button(
            "🏠 Home",
            key="nav_side_home",
            type="primary" if current_page in {"home", "welcome"} else "secondary",
            width="stretch",
        ):
            st.session_state["catalogue_category_filter"] = "All"
            navigate_to(home_target, push_history=False)
            st.rerun()

        if st.button(
            "Categories",
            key="nav_side_categories",
            type="primary" if current_page == "categories" else "secondary",
            width="stretch",
        ):
            navigate_to("categories")
            st.rerun()

        if st.button(
            "All Products",
            key="nav_side_products",
            type="primary" if current_page in {"products", "product_details"} else "secondary",
            width="stretch",
        ):
            st.session_state["catalogue_category_filter"] = "All"
            st.session_state["catalogue_subcategory_filter"] = "All"
            st.session_state["catalogue_brand_filter"] = "All"
            st.session_state["catalogue_search_query"] = ""
            st.session_state["catalogue_search_input"] = ""
            navigate_to("products")
            st.rerun()

        wish_label = f"❤️ Wishlist ({wish_count})" if user is not None else "❤️ Wishlist"
        if st.button(
            wish_label,
            key="nav_side_wishlist",
            type="primary" if current_page == "wishlist" else "secondary",
            width="stretch",
        ):
            navigate_to("wishlist" if user is not None else "login")
            st.rerun()

        cart_label = f"🛒 My Cart ({cart_count})" if user is not None else "🛒 My Cart"
        if st.button(
            cart_label,
            key="nav_side_cart",
            type="primary" if current_page in {"cart", "checkout"} else "secondary",
            width="stretch",
        ):
            navigate_to("cart" if user is not None else "login")
            st.rerun()

        if st.button(
            "👤 My Profile",
            key="nav_side_profile",
            type="primary" if current_page == "onboarding" else "secondary",
            width="stretch",
        ):
            navigate_to("onboarding" if user is not None else "login")
            st.rerun()

        if st.button(
            "⚙️ Settings",
            key="nav_side_settings",
            type="primary" if current_page == "settings" else "secondary",
            width="stretch",
        ):
            navigate_to("settings")
            st.rerun()

        if user is not None and user.get("role") == "admin":
            if st.button(
                "📊 Admin Dashboard",
                key="nav_side_admin",
                type="primary" if current_page == "admin" else "secondary",
                width="stretch",
            ):
                navigate_to("admin")
                st.rerun()

        st.divider()
        if user is not None:
            if st.button("Logout", key="nav_side_logout", width="stretch"):
                logout_user()
                st.rerun()
        else:
            if st.button(
                "Sign In",
                key="nav_side_login",
                type="primary" if current_page in {"login", "signup"} else "secondary",
                width="stretch",
            ):
                navigate_to("login")
                st.rerun()


def render_top_navbar(user: dict[str, Any] | None) -> None:
    """
    Clean Instamart-inspired header strip:
    Highlighted IntelliShop Heading | Prominent Sleek Search Bar + Magnifying Glass | Sign in (or User Pill).
    """
    c_logo, c_search, c_go, c_auth = st.columns([1.85, 3.65, 0.55, 0.95], vertical_alignment="center")

    with c_logo:
        if st.button("IntelliShop", key="header_logo_home", width="stretch"):
            st.session_state["catalogue_category_filter"] = "All"
            navigate_to("home" if user else "welcome", push_history=False)
            st.rerun()

    with c_search:
        if "header_search_box" not in st.session_state:
            st.session_state["header_search_box"] = st.session_state.get("header_search_query", "")
        q = st.text_input(
            "Search",
            placeholder="Search products...",
            label_visibility="collapsed",
            key="header_search_box",
        )
        st.session_state["header_search_query"] = q

    with c_go:
        if st.button("Search", key="header_search_go", width="stretch", help="Search products"):
            clean_q = q.strip()
            if user is not None and clean_q:
                log_search_query(int(user["id"]), clean_q)
            st.session_state["catalogue_category_filter"] = "All"
            st.session_state["catalogue_subcategory_filter"] = "All"
            st.session_state["catalogue_brand_filter"] = "All"
            st.session_state["catalogue_search_query"] = clean_q
            st.session_state["catalogue_search_input"] = clean_q
            navigate_to("products")
            st.rerun()

    with c_auth:
        if user is None:
            if st.button("👤 Sign in", key="header_login_btn", width="stretch"):
                navigate_to("login")
                st.rerun()
        else:
            first_name = html.escape(user["name"].split(" ")[0])
            st.markdown(
                f'<div class="header-user-pill">Hi, {first_name}</div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="nav-bottom-divider"></div>', unsafe_allow_html=True)


CATEGORY_TILE_BG: dict[str, str] = {
    "Grocery": "#ECFDF5",
    "Electronics": "#EFF6FF",
    "Fashion": "#FDF2F8",
    "Footwear": "#FFFBEB",
    "Home & Kitchen": "#F5F3FF",
    "Accessories": "#F0F9FF",
    "Beauty & Wellness": "#FFF1F2",
    "Sports & Fitness": "#F0FDF4",
    "Toys & Stationery": "#FEFCE8",
    "Pet Supplies": "#FFF7ED",
    "Puja Store": "#FEF3C7",
    "All Products": "#F1F5F9",
}


def render_category_grid(
    products_df: pd.DataFrame,
    key_prefix: str = "catrow",
) -> None:
    """
    Render Swiggy Instamart-inspired two-row 6+6 image category tiles
    with fixed squircle thumbnails, single-line labels, and smooth hover effects.
    """
    row1 = [
        ("Grocery", "Grocery", "Grocery"),
        ("Electronics", "Electronics", "Electronics"),
        ("Fashion", "Fashion", "Fashion"),
        ("Footwear", "Footwear", "Footwear"),
        ("Home & Kitchen", "Home & Kitchen", "Home & Kitchen"),
        ("Accessories", "Accessories", "Accessories"),
    ]
    row2 = [
        ("Beauty & Care", "Beauty & Wellness", "Beauty & Wellness"),
        ("Sports & Fitness", "Sports & Fitness", "Sports & Fitness"),
        ("Toys & Stationery", "Toys & Stationery", "Toys & Stationery"),
        ("Pet Supplies", "Pet Supplies", "Pet Supplies"),
        ("Puja Store", "Puja Store", "Puja Store"),
        ("All Products", "All", "Grocery"),
    ]

    for r_idx, row_items in enumerate([row1, row2]):
        cols = st.columns(6)
        for c_idx, (col, (display_label, filter_cat, img_cat)) in enumerate(zip(cols, row_items)):
            sample = products_df[products_df["category"] == img_cat].head(1)
            img_url = str(sample.iloc[0]["image_url"]) if not sample.empty else ""
            src = get_image_src(img_url, fallback_category=img_cat)
            fallback_src = get_fallback_image_src(img_cat)
            bg = CATEGORY_TILE_BG.get(display_label, CATEGORY_TILE_BG.get(img_cat, "#F8FAFC"))
            safe_alt = html.escape(display_label)

            with col:
                st.markdown(
                    f"""
                    <div class="cat-tile-wrap">
                        <div class="cat-squircle" style="background:{bg};">
                            <img src="{src}" alt="{safe_alt}"
                                 onerror="this.onerror=null;if('{fallback_src}')this.src='{fallback_src}';" />
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(
                    display_label,
                    key=f"{key_prefix}_{r_idx}_{c_idx}",
                    width="stretch",
                ):
                    st.session_state["catalogue_category_filter"] = filter_cat
                    st.session_state["catalogue_subcategory_filter"] = "All"
                    st.session_state["catalogue_brand_filter"] = "All"
                    navigate_to("products")
                    st.rerun()


def render_category_strip(
    products_df: pd.DataFrame,
    categories: list[str] | None = None,
    key_prefix: str = "catstrip",
) -> None:
    """Backward-compatible wrapper rendering balanced 6-column image category tiles."""
    target_cats = categories or PRIMARY_CATEGORIES
    cols = st.columns(min(6, len(target_cats)))
    for idx, cat_name in enumerate(target_cats):
        col = cols[idx % len(cols)]
        sample = products_df[products_df["category"] == cat_name].head(1)
        img_url = str(sample.iloc[0]["image_url"]) if not sample.empty else ""
        src = get_image_src(img_url, fallback_category=cat_name)
        fallback_src = get_fallback_image_src(cat_name)
        bg = CATEGORY_TILE_BG.get(cat_name, "#F8FAFC")
        with col:
            st.markdown(
                f"""
                <div class="cat-tile-wrap">
                    <div class="cat-squircle" style="background:{bg};">
                        <img src="{src}" alt="{html.escape(cat_name)}"
                             onerror="this.onerror=null;if('{fallback_src}')this.src='{fallback_src}';" />
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(cat_name, key=f"{key_prefix}_{idx}_{cat_name}", width="stretch"):
                st.session_state["catalogue_category_filter"] = cat_name
                st.session_state["catalogue_subcategory_filter"] = "All"
                st.session_state["catalogue_brand_filter"] = "All"
                navigate_to("products")
                st.rerun()


@st.cache_data(show_spinner=False)
def get_brand_logo_src(brand_name: str) -> str:
    """Return base64 PNG data URI for a locally verified brand logo, or empty string."""
    slug = brand_name.lower().replace("'", "").replace("&", "and").replace(" ", "_")
    logo_path = PROJECT_ROOT / "data" / "brand_logos" / f"{slug}.png"
    if not logo_path.exists():
        return ""
    b64 = base64.b64encode(logo_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def render_brand_strip(key_prefix: str = "brandstrip", limit: int = 6) -> None:
    """Render popular Indian & global brand quick-filter cards with real brand logos."""
    chosen = POPULAR_BRANDS[:limit]
    cols = st.columns(6)
    for idx, (brand_name, primary_cat) in enumerate(chosen):
        col = cols[idx % 6]
        logo_src = get_brand_logo_src(brand_name)
        initial = html.escape(brand_name[0].upper())
        with col:
            with st.container(border=True):
                if logo_src:
                    visual_html = (
                        f'<div style="height:54px;display:flex;align-items:center;justify-content:center;'
                        f'background:#FFFFFF;border-radius:10px;padding:4px 8px;margin-bottom:6px;">'
                        f'<img src="{logo_src}" alt="{html.escape(brand_name)} logo" '
                        f'style="max-height:44px;max-width:100%;object-fit:contain;" /></div>'
                    )
                else:
                    visual_html = f'<div class="brand-avatar">{initial}</div>'
                st.markdown(
                    f'{visual_html}'
                    f'<div style="text-align:center;font-weight:800;font-size:0.90rem;color:#111827;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{html.escape(brand_name)}</div>'
                    f'<div style="text-align:center;font-size:0.72rem;color:#6B7280;margin-bottom:0.35rem;white-space:nowrap;">{html.escape(primary_cat)}</div>',
                    unsafe_allow_html=True,
                )
                if st.button("Explore", key=f"{key_prefix}_{idx}_{brand_name}", width="stretch"):
                    st.session_state["catalogue_brand_filter"] = brand_name
                    st.session_state["catalogue_category_filter"] = "All"
                    st.session_state["catalogue_subcategory_filter"] = "All"
                    navigate_to("products")
                    st.rerun()


def render_store_footer(user: dict[str, Any] | None) -> None:
    """Render clean footer bar without duplicate navigation buttons."""
    st.markdown(
        '<div class="store-footer">IntelliShop · Sample Demo Catalogue · Prices in INR (₹) · Simulated Checkout Sandbox</div>',
        unsafe_allow_html=True,
    )


def render_product_card(
    product: dict[str, Any],
    user_id: int | None,
    key_prefix: str,
    show_reason: bool = True,
) -> None:
    """
    Render a clean Instamart/Flipkart-inspired product card:
    Image -> Brand & Subcategory -> Name -> Verified Rating (if available) ->
    INR Price (and verified MRP/Discount if available) -> Add to Cart / Buy Now / Wishlist.
    """
    pid = int(product.get("product_id", product.get("id")))
    reason_text = html.escape(str(product.get("reason", "")).strip())
    price_str = format_inr(float(product["price"]))
    in_wish = is_in_wishlist(user_id, pid) if user_id is not None else False

    # Only display rating / reviews / original price / discount when genuinely present
    rating_val = product.get("rating")
    review_cnt = product.get("review_count")
    orig_price = product.get("original_price")
    disc_pct = product.get("discount_pct")

    rating_html = ""
    if rating_val is not None and pd.notna(rating_val):
        rev_txt = f" ({int(review_cnt)})" if review_cnt is not None and pd.notna(review_cnt) else ""
        rating_html = f'<span class="rating-badge">{float(rating_val):.1f} ★{rev_txt}</span>'

    mrp_html = ""
    if orig_price is not None and pd.notna(orig_price) and float(orig_price) > float(product["price"]):
        mrp_html = f'<span class="p-mrp">{format_inr(float(orig_price))}</span>'
    off_html = ""
    if disc_pct is not None and pd.notna(disc_pct) and int(disc_pct) > 0:
        off_html = f'<span class="p-off">{int(disc_pct)}% off</span>'

    with st.container(border=True):
        render_product_image_html(
            str(product.get("image_url", "")),
            alt_text=str(product["name"]),
            category=str(product["category"]),
            height_px=165,
        )
        st.markdown(
            f"""
            <div class="p-brand">{html.escape(str(product['brand']))}</div>
            <div class="p-title">{html.escape(str(product['name']))}</div>
            <div class="p-sub">{html.escape(str(product.get('subcategory', product['category'])))}</div>
            {rating_html}
            <div class="p-price-row">
                <span class="p-price">{price_str}</span>
                {mrp_html}
                {off_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if show_reason and reason_text:
            st.markdown(f'<div class="p-reason">{reason_text}</div>', unsafe_allow_html=True)

        # Action row 1: Add to Cart + Wishlist heart
        c_add, c_wish = st.columns([3.0, 1.0])
        with c_add:
            if st.button("🛒 Add to Cart", key=f"{key_prefix}_cart_{pid}", type="primary", width="stretch"):
                if user_id is None:
                    navigate_to("login")
                    st.rerun()
                add_to_cart(user_id, pid, quantity=1)
                get_hybrid_engine().record_incremental_interaction(
                    user_id, pid, INTERACTION_WEIGHTS["cart_add"]
                )
                st.toast(f"Added {product['name']} to your cart.")
                st.rerun()
        with c_wish:
            wish_icon = "♥" if in_wish else "♡"
            if st.button(wish_icon, key=f"{key_prefix}_wish_{pid}", width="stretch", help="Wishlist"):
                if user_id is None:
                    navigate_to("login")
                    st.rerun()
                now_saved = toggle_wishlist(user_id, pid)
                if now_saved:
                    get_hybrid_engine().record_incremental_interaction(
                        user_id, pid, INTERACTION_WEIGHTS["like"]
                    )
                st.toast("Saved to Wishlist" if now_saved else "Removed from Wishlist")
                st.rerun()

        # Action row 2: View Details + Buy Now
        c_view, c_buy = st.columns(2)
        with c_view:
            if st.button("Details", key=f"{key_prefix}_view_{pid}", width="stretch"):
                if user_id is not None:
                    record_user_action(user_id, pid, "view")
                navigate_to("product_details", selected_product_id=pid)
                st.rerun()
        with c_buy:
            if st.button("Buy Now", key=f"{key_prefix}_buy_{pid}", width="stretch"):
                if user_id is None:
                    navigate_to("login")
                    st.rerun()
                st.session_state["buy_now_item"] = {"product_id": pid, "quantity": 1}
                navigate_to("checkout")
                st.rerun()

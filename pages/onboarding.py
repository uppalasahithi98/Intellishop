"""
User Onboarding & Editable Shopping Preferences Page for IntelliShop.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from database.db import get_user_preferences, save_user_onboarding
from pages.ui_components import ALL_CATEGORIES, navigate_to, render_back_button

CATEGORY_DESCRIPTIONS: dict[str, str] = {
    "Grocery": "Vegetables, fruits, dairy, atta, masalas, oils & snacks",
    "Electronics": "Mobiles, laptops, earphones, smartwatches & speakers",
    "Fashion": "Men's, women's, casual, ethnic & sportswear",
    "Footwear": "Shoes, sandals, slippers & sports shoes",
    "Home & Kitchen": "Kitchen appliances, cookware, essentials & cleaning",
    "Accessories": "Watches, bags, wallets & jewellery",
    "Beauty & Wellness": "Skincare, hair care, makeup & bath & body",
    "Toys & Stationery": "Toys, learning sets & stationery",
    "Pet Supplies": "Dog & cat food and care essentials",
    "Sports & Fitness": "Yoga mats, fitness gear & cricket equipment",
    "Puja Store": "Brass diyas, agarbatti & festive essentials",
}

INTEREST_SUGGESTIONS = [
    "Fresh Groceries & Dairy",
    "Atta, Rice & Indian Staples",
    "Earphones & Audio",
    "Mobiles & Laptops",
    "Smartwatches & Watches",
    "Casual & Ethnic Fashion",
    "Running & Sports Shoes",
    "Kitchen Appliances & Cookware",
    "Skincare & Hair Care",
    "Backpacks & Travel Gear",
]


def render_onboarding_page(user: dict[str, Any]) -> None:
    """Collect or update profile info & multi-category shopping interests."""
    if user.get("onboarding_completed"):
        render_back_button(default_fallback="home", key="profile_back_btn")
    prefs = get_user_preferences(int(user["id"]))
    existing_cats = set(prefs["categories"] or ["Grocery"])
    existing_tags = prefs["interest_tags"]

    st.markdown(
        """
        <div class="instamart-banner">
            <h1>Your Shopping Profile & Interests</h1>
            <p>Select the categories and interests you shop for. You can edit these preferences anytime.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("onboarding_form"):
        st.subheader("Profile Details")
        c1, c2 = st.columns(2)
        with c1:
            name = st.text_input("Full Name", value=user.get("name", ""))
            age = st.number_input(
                "Age",
                min_value=13,
                max_value=100,
                value=int(user["age"]) if user.get("age") else 24,
            )
        with c2:
            gender_options = ["Prefer not to say", "Female", "Male", "Non-binary"]
            current_gender = user.get("gender") or "Prefer not to say"
            g_idx = gender_options.index(current_gender) if current_gender in gender_options else 0
            gender = st.selectbox("Gender (optional)", gender_options, index=g_idx)
            occupation = st.text_input(
                "Occupation",
                value=user.get("occupation") or "",
                placeholder="e.g., Student, Engineer, Homemaker",
            )

        st.subheader("Preferred Categories")
        cat_checks: dict[str, bool] = {}
        cols = st.columns(3)
        for idx, cat in enumerate(ALL_CATEGORIES):
            with cols[idx % 3]:
                with st.container(border=True):
                    cat_checks[cat] = st.checkbox(
                        f"**{cat}**",
                        value=(cat in existing_cats),
                        key=f"onb_cat_{cat}",
                    )
                    st.caption(CATEGORY_DESCRIPTIONS.get(cat, cat))

        st.subheader("Specific Shopping Interests")
        default_tags = [t for t in existing_tags if t in INTEREST_SUGGESTIONS]
        selected_tags = st.multiselect(
            "Select topics you'd like to discover",
            options=INTEREST_SUGGESTIONS,
            default=default_tags,
        )

        st.caption(
            "Age and gender are stored strictly for your profile and are never used to stereotype your product recommendations."
        )

        submitted = st.form_submit_button(
            "Save Preferences & Continue Shopping",
            type="primary",
            width="stretch",
        )

    if submitted:
        selected_categories = [cat for cat, checked in cat_checks.items() if checked]
        if not name.strip():
            st.error("Please enter your name.")
        elif not selected_categories:
            st.error("Please select at least one category.")
        else:
            updated_user = save_user_onboarding(
                user_id=int(user["id"]),
                name=name,
                age=int(age),
                gender=gender,
                occupation=occupation or "Shopper",
                preferred_categories=selected_categories,
                interest_tags=selected_tags or selected_categories,
            )
            st.session_state["user"] = updated_user
            st.success("Your shopping preferences have been updated.")
            navigate_to("home")
            st.rerun()

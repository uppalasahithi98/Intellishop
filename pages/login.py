"""
Customer Login Page for IntelliShop.
"""

from __future__ import annotations

import streamlit as st

from database.db import (
    authenticate_user,
    authenticate_with_saved_profile,
    get_saved_profiles_from_tokens,
    get_user_by_email,
)
from pages.ui_components import (
    forget_saved_profile,
    get_saved_profile_tokens,
    issue_login_session,
    navigate_to,
)

DEMO_ACCOUNTS = [
    ("Customer A — Maya (Grocery & Home)", "mother@intellishop.demo"),
    ("Customer B — Raj (Electronics & Gadgets)", "father@intellishop.demo"),
    ("Customer C — Aarav (Watches, Fashion, Footwear)", "student@intellishop.demo"),
    ("Cold-Start User — Kiran (0 History)", "newuser@intellishop.demo"),
    ("Admin — Analytics & Evaluation", "admin@intellishop.demo"),
]


def render_login_page() -> None:
    """Render clean email & password login screen."""
    _, col_mid, _ = st.columns([1.0, 1.3, 1.0])

    with col_mid:
        with st.container(border=True):
            st.markdown("## Sign In")
            st.caption("Welcome back. Use a saved profile or enter your email and password.")

            saved_profiles = get_saved_profiles_from_tokens(get_saved_profile_tokens())
            if saved_profiles:
                st.markdown("**Saved Accounts on This Computer**")
                for idx, sp in enumerate(saved_profiles):
                    c_btn, c_rm = st.columns([4.0, 1.0])
                    with c_btn:
                        if st.button(
                            f"Continue as {sp['name']} ({sp['email']})",
                            key=f"saved_login_{idx}_{sp['id']}",
                            type="primary",
                            width="stretch",
                        ):
                            matched = authenticate_with_saved_profile(sp["saved_token"])
                            if matched is not None:
                                issue_login_session(matched, remember_me=True, save_profile=False)
                                needs_onboarding = matched.get("role") != "admin" and (
                                    not matched.get("onboarding_completed") or matched.get("age") is None
                                )
                                next_page = (
                                    "admin"
                                    if matched.get("role") == "admin"
                                    else ("onboarding" if needs_onboarding else "home")
                                )
                                navigate_to(next_page, push_history=False)
                                st.rerun()
                    with c_rm:
                        if st.button("Remove", key=f"saved_forget_{idx}_{sp['id']}", width="stretch"):
                            forget_saved_profile(sp["saved_token"])
                            st.rerun()
                st.divider()

            with st.form("login_form"):
                email = st.text_input("Email address", placeholder="name@example.com")
                password = st.text_input("Password", type="password", placeholder="Enter your password")
                remember_me = st.checkbox(
                    "Save login & remember me on this computer",
                    value=False,
                    help="Keep your session active and save this account for 1-click sign-in next time. Leave unchecked on shared computers.",
                )
                submitted = st.form_submit_button("Sign In", type="primary", width="stretch")

            if submitted:
                user = authenticate_user(email, password)
                if user is None:
                    st.error("Incorrect email or password. Please try again.")
                else:
                    issue_login_session(
                        user,
                        remember_me=bool(remember_me),
                        save_profile=bool(remember_me),
                    )
                    needs_onboarding = user.get("role") != "admin" and (
                        not user.get("onboarding_completed") or user.get("age") is None
                    )
                    next_page = "admin" if user.get("role") == "admin" else ("onboarding" if needs_onboarding else "home")
                    navigate_to(next_page, push_history=False)
                    st.rerun()

            st.divider()
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Back to Store", width="stretch"):
                    navigate_to("welcome")
                    st.rerun()
            with c2:
                if st.button("Create an Account", width="stretch"):
                    navigate_to("signup")
                    st.rerun()

            with st.expander("Hackathon Mentor Demo Accounts (Optional)", expanded=False):
                st.caption("Switch directly into a pre-seeded demo account for PS-06 evaluation.")
                selected = st.selectbox("Demo Profile", [lbl for lbl, _ in DEMO_ACCOUNTS])
                target_email = dict(DEMO_ACCOUNTS)[selected]
                if st.button("Sign In as Selected Demo Account", width="stretch"):
                    demo_user = get_user_by_email(target_email)
                    if demo_user:
                        issue_login_session(demo_user, remember_me=False)
                        next_page = "admin" if demo_user.get("role") == "admin" else "home"
                        navigate_to(next_page, push_history=False)
                        st.rerun()

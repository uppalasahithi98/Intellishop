"""
Customer Sign-Up Page for IntelliShop.
"""

from __future__ import annotations

import streamlit as st

from database.db import create_user
from pages.ui_components import issue_login_session, navigate_to


def render_signup_page() -> None:
    """Render clean account registration screen."""
    _, col_mid, _ = st.columns([1.0, 1.3, 1.0])

    with col_mid:
        with st.container(border=True):
            st.markdown("## Create Account")
            st.caption("Join IntelliShop for personalised product discovery and fast checkout.")

            with st.form("signup_form"):
                name = st.text_input("Full Name", placeholder="e.g., Ananya Sharma")
                email = st.text_input("Email Address", placeholder="ananya@example.com")
                password = st.text_input("Password (minimum 6 characters)", type="password")
                confirm = st.text_input("Confirm Password", type="password")
                save_account = st.checkbox(
                    "Save my account on this computer (1-click sign-in next time without re-typing)",
                    value=True,
                    help="Saves an encrypted device token on this browser so you can sign back in with 1 click.",
                )
                submitted = st.form_submit_button("Create Account", type="primary", width="stretch")

            if submitted:
                if not name.strip() or not email.strip() or "@" not in email:
                    st.error("Please enter your full name and a valid email address.")
                elif len(password) < 6:
                    st.error("Password must be at least 6 characters long.")
                elif password != confirm:
                    st.error("Passwords do not match.")
                else:
                    try:
                        user = create_user(name=name, email=email, password=password)
                        issue_login_session(
                            user,
                            remember_me=bool(save_account),
                            save_profile=bool(save_account),
                        )
                        navigate_to("onboarding", push_history=False)
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

            st.divider()
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Back to Store", width="stretch"):
                    navigate_to("welcome")
                    st.rerun()
            with c2:
                if st.button("Already have an account? Sign In", width="stretch"):
                    navigate_to("login")
                    st.rerun()

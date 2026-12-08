"""
Account & Store Settings Page for IntelliShop.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from database.db import revoke_all_user_sessions, update_user_password
from pages.ui_components import (
    DELIVERY_LOCATIONS,
    logout_user,
    navigate_to,
    render_back_button,
)


def render_settings_page(user: dict[str, Any] | None) -> None:
    """Render store preferences, session / Remember Me status, password update, and sign-out controls."""
    render_back_button(default_fallback="home", key="settings_back_btn")

    st.markdown(
        """
        <div class="instamart-banner">
            <span class="hero-pill">Preferences & Security</span>
            <h1>Settings</h1>
            <p>Manage delivery location, active login sessions, and account security.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader("Delivery Location")
        current_loc = st.session_state.get("delivery_location", DELIVERY_LOCATIONS[0])
        loc_idx = DELIVERY_LOCATIONS.index(current_loc) if current_loc in DELIVERY_LOCATIONS else 0
        chosen_loc = st.selectbox("Default Delivery City & PIN", options=DELIVERY_LOCATIONS, index=loc_idx)
        if chosen_loc != current_loc:
            st.session_state["delivery_location"] = chosen_loc
            st.success(f"Default delivery location set to {chosen_loc}.")

    if user is None:
        with st.container(border=True):
            st.subheader("Account & Session")
            st.info("Sign in to manage your saved profile, active sessions, and password settings.")
            if st.button("Sign In", type="primary"):
                navigate_to("login")
                st.rerun()
        return

    c_sess, c_pwd = st.columns(2, gap="large")
    with c_sess:
        with st.container(border=True):
            st.subheader("Session & Remember Me")
            remember_active = bool(user.get("remember_me") or st.session_state.get("session_remember_me"))
            st.write(f"**Signed in as:** {user['name']} (`{user['email']}`)")
            st.write(
                f"**Session Mode:** {'Remembered on this computer (30-day persistent cookie)' if remember_active else 'Browser-session only (clears when browser closes)'}"
            )
            st.caption("Never use Remember Me on shared or public computers.")

            c_b1, c_b2 = st.columns(2)
            with c_b1:
                if st.button("Logout This Device", type="primary", width="stretch"):
                    logout_user()
                    st.rerun()
            with c_b2:
                if st.button("Sign Out All Devices", width="stretch"):
                    revoke_all_user_sessions(int(user["id"]))
                    logout_user()
                    st.rerun()

    with c_pwd:
        with st.container(border=True):
            st.subheader("Change Password")
            with st.form("settings_password_form"):
                curr_pw = st.text_input("Current Password", type="password")
                new_pw = st.text_input("New Password (minimum 6 characters)", type="password")
                confirm_pw = st.text_input("Confirm New Password", type="password")
                pw_sub = st.form_submit_button("Update Password", width="stretch")

            if pw_sub:
                if new_pw != confirm_pw:
                    st.error("New passwords do not match.")
                else:
                    try:
                        ok = update_user_password(int(user["id"]), curr_pw, new_pw)
                        if ok:
                            st.success("Password updated and securely hashed.")
                        else:
                            st.error("Current password is incorrect.")
                    except ValueError as exc:
                        st.error(str(exc))

    with st.container(border=True):
        st.subheader("Analytics & Evaluation Access")
        st.caption("Open the Hackathon Admin & Recommendation Inspector separately from customer shopping.")
        if st.button("Open Admin & Analytics Dashboard", key="settings_open_admin"):
            navigate_to("admin")
            st.rerun()

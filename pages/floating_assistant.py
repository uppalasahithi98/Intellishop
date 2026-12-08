"""
Floating Bottom-Right Circular Chatbot Launcher & Modal Dialog for IntelliShop Assistant.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from chatbot.assistant import SmartShoppingAssistant
from database.db import (
    INTERACTION_WEIGHTS,
    add_to_cart,
    get_all_products_df,
    get_cart_items,
    get_product_by_id,
    get_user_preferences,
)
from pages.ui_components import (
    get_basket_engine,
    get_hybrid_engine,
    navigate_to,
    render_product_card,
)

QUICK_PROMPTS = [
    "Show me watches",
    "Suggest something for me",
    "Suggest something with bread",
    "What is in my cart?",
]


@st.dialog("IntelliShop Assistant", width="large")
def _assistant_dialog(user: dict[str, Any] | None) -> None:
    """Modal chat panel grounded strictly in IntelliShop's live catalogue & cart."""
    user_id = int(user["id"]) if user is not None else None
    first_name = (user or {}).get("name", "there").split(" ")[0]

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "text": (
                    f"Hi {first_name}! Ask me to find products, search brands, compare items, "
                    "or suggest pairings for your cart."
                ),
                "products": [],
                "suggested_page": None,
                "suggested_page_label": None,
            }
        ]

    st.caption("Try asking:")
    chip_cols = st.columns(2)
    triggered_prompt: str | None = None
    for idx, prompt_text in enumerate(QUICK_PROMPTS):
        with chip_cols[idx % 2]:
            if st.button(prompt_text, key=f"dlg_chip_{idx}", width="stretch"):
                triggered_prompt = prompt_text

    chat_box = st.container(height=340)
    with chat_box:
        for m_idx, msg in enumerate(st.session_state["chat_history"]):
            with st.chat_message(msg["role"]):
                st.markdown(msg["text"])
                if msg.get("products"):
                    cols = st.columns(min(2, len(msg["products"])))
                    for col, item in zip(cols, msg["products"][:2]):
                        with col:
                            render_product_card(
                                item,
                                user_id=user_id,
                                key_prefix=f"dlg_chat_{m_idx}",
                                show_reason=False,
                            )
                if msg.get("suggested_page"):
                    if st.button(
                        msg.get("suggested_page_label") or "Open Page",
                        key=f"dlg_nav_{m_idx}_{msg['suggested_page']}",
                        type="primary",
                    ):
                        navigate_to(msg["suggested_page"])
                        st.rerun()

    user_input = st.chat_input("Ask IntelliShop Assistant...", key="floating_dialog_input")
    active_query = triggered_prompt or user_input

    if active_query:
        st.session_state["chat_history"].append(
            {"role": "user", "text": active_query, "products": []}
        )
        products_df = get_all_products_df()
        recs: list[dict[str, Any]] = []
        cart_df = get_cart_items(user_id) if user_id is not None else products_df.iloc[0:0]
        if user_id is not None:
            prefs = get_user_preferences(user_id)
            recs, _ = get_hybrid_engine().recommend_for_user(
                user_id=user_id,
                preferred_categories=prefs["categories"],
                interest_tags=prefs["interest_tags"],
                top_n=6,
            )
        basket_engine = get_basket_engine()
        selected_pid = st.session_state.get("selected_product_id")
        selected_prod = get_product_by_id(int(selected_pid)) if selected_pid else None
        context_prods: list[dict[str, Any]] = []
        for prev in reversed(st.session_state["chat_history"]):
            if prev.get("products"):
                context_prods = prev["products"]
                break

        reply = SmartShoppingAssistant().reply(
            query=active_query,
            user=user,
            products_df=products_df,
            recommendations=recs,
            cart_df=cart_df,
            basket_engine=basket_engine,
            context_products=context_prods,
            selected_product=selected_prod,
        )
        if reply.cart_action_product_id is not None and user_id is not None:
            add_to_cart(user_id, int(reply.cart_action_product_id), quantity=1)
            get_hybrid_engine().record_incremental_interaction(
                user_id, int(reply.cart_action_product_id), INTERACTION_WEIGHTS["cart_add"]
            )
            st.toast("Added item to your cart!")

        st.session_state["chat_history"].append(
            {
                "role": "assistant",
                "text": reply.text,
                "products": reply.products,
                "suggested_page": reply.suggested_page,
                "suggested_page_label": reply.suggested_page_label,
            }
        )
        st.rerun(scope="fragment")


def render_floating_assistant(user: dict[str, Any] | None) -> None:
    """Render the small circular button fixed at the bottom-right corner on every page."""
    if st.button("AI", key="floating_ai_btn", help="Open IntelliShop Assistant"):
        _assistant_dialog(user)

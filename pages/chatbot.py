"""
Shopping Assistant Page for IntelliShop.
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
    render_back_button,
    render_product_card,
)

STARTER_PROMPTS = [
    "Show me watches",
    "Suggest something for me",
    "Suggest something with bread",
    "Show me electronics under ₹3000",
    "What is in my cart?",
]


def render_chatbot_page(user: dict[str, Any]) -> None:
    """Customer-friendly shopping assistant integrated with live catalog and recommendations."""
    render_back_button(default_fallback="home", key="chatbot_back_btn")
    user_id = int(user["id"])
    st.markdown(
        """
        <div class="store-banner">
            <h1>Shopping Assistant</h1>
            <p>Ask for product suggestions, budget filters, item pairings, or help navigating IntelliShop.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "chat_history" not in st.session_state:
        first_name = user["name"].split(" ")[0]
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "text": (
                    f"Hello {first_name}. How can I help you shop today? "
                    "You can pick a quick question below or ask me anything."
                ),
                "products": [],
                "suggested_page": None,
                "suggested_page_label": None,
            }
        ]

    st.caption("Quick questions:")
    chip_cols = st.columns(len(STARTER_PROMPTS))
    triggered_prompt: str | None = None
    for idx, (col, prompt_text) in enumerate(zip(chip_cols, STARTER_PROMPTS)):
        with col:
            if st.button(prompt_text, key=f"chip_{idx}", width="stretch"):
                triggered_prompt = prompt_text

    for m_idx, msg in enumerate(st.session_state["chat_history"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["text"])
            if msg.get("products"):
                cols = st.columns(min(4, len(msg["products"])))
                for col, item in zip(cols, msg["products"]):
                    with col:
                        render_product_card(
                            item,
                            user_id=user_id,
                            key_prefix=f"chat_{m_idx}",
                            show_reason=True,
                        )
            if msg.get("suggested_page"):
                if st.button(
                    msg.get("suggested_page_label") or "Open Page",
                    key=f"chat_nav_{m_idx}_{msg['suggested_page']}",
                    type="primary",
                ):
                    navigate_to(msg["suggested_page"])
                    st.rerun()

    user_input = st.chat_input("Ask IntelliShop Assistant...")
    active_query = triggered_prompt or user_input

    if active_query:
        st.session_state["chat_history"].append(
            {"role": "user", "text": active_query, "products": []}
        )
        prefs = get_user_preferences(user_id)
        engine = get_hybrid_engine()
        recs, _ = engine.recommend_for_user(
            user_id=user_id,
            preferred_categories=prefs["categories"],
            interest_tags=prefs["interest_tags"],
            top_n=6,
        )
        products_df = get_all_products_df()
        cart_df = get_cart_items(user_id)
        basket_engine = get_basket_engine()

        assistant = SmartShoppingAssistant()
        selected_pid = st.session_state.get("selected_product_id")
        selected_prod = get_product_by_id(int(selected_pid)) if selected_pid else None
        context_prods: list[dict[str, Any]] = []
        for prev in reversed(st.session_state["chat_history"]):
            if prev.get("products"):
                context_prods = prev["products"]
                break

        reply = assistant.reply(
            query=active_query,
            user=user,
            products_df=products_df,
            recommendations=recs,
            cart_df=cart_df,
            basket_engine=basket_engine,
            context_products=context_prods,
            selected_product=selected_prod,
        )
        if reply.cart_action_product_id is not None:
            add_to_cart(user_id, int(reply.cart_action_product_id), quantity=1)
            engine.record_incremental_interaction(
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
        st.rerun()

"""
Shopping Cart & Frequently Bought Together Page for IntelliShop.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from database.db import (
    get_cart_items,
    remove_from_cart,
    update_cart_quantity,
)
from pages.checkout import FREE_DELIVERY_THRESHOLD, STANDARD_DELIVERY_FEE
from pages.ui_components import (
    format_inr,
    get_basket_engine,
    navigate_to,
    render_back_button,
    render_product_card,
    render_product_image_html,
)


def render_cart_page(user: dict[str, Any]) -> None:
    """Display shopping cart, −/+ quantity steppers, size badges, checkout, and FBT."""
    render_back_button(default_fallback="home", key="cart_back_btn")
    user_id = int(user["id"])
    st.markdown(
        """
        <div class="instamart-banner">
            <span class="hero-pill">Shopping Bag</span>
            <h1>Shopping Cart</h1>
            <p>Review your items, adjust quantities, or proceed to simulated UPI / card / COD checkout.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cart_df = get_cart_items(user_id)
    if cart_df.empty:
        st.info("Your shopping cart is empty.")
        if st.button("Continue Shopping", type="primary"):
            navigate_to("products")
            st.rerun()
        return

    col_items, col_summary = st.columns([1.85, 1.0], gap="large")

    with col_items:
        st.subheader(f"Items in Cart ({int(cart_df['quantity'].sum())})")
        for _, item in cart_df.iterrows():
            pid = int(item["product_id"])
            qty = int(item["quantity"])
            size_val = str(item.get("selected_size") or "").strip()
            size_txt = f" · Size: **{size_val}**" if size_val else ""

            with st.container(border=True):
                c_img, c_desc, c_qty, c_rm = st.columns([0.8, 2.1, 1.25, 0.75])
                with c_img:
                    render_product_image_html(
                        str(item["image_url"]),
                        alt_text=str(item["name"]),
                        category=str(item["category"]),
                        height_px=92,
                    )
                with c_desc:
                    st.markdown(f"**{item['name']}**")
                    st.caption(f"{item['brand']} · {item['subcategory']}{size_txt}")
                    st.write(
                        f"Price: {format_inr(float(item['price']))} &nbsp;|&nbsp; "
                        f"Subtotal: **{format_inr(float(item['line_total']))}**"
                    )
                with c_qty:
                    st.caption("Quantity")
                    qm, qv, qp = st.columns([1, 1, 1])
                    with qm:
                        if st.button("−", key=f"cart_dec_{pid}", width="stretch"):
                            update_cart_quantity(user_id, pid, qty - 1)
                            st.rerun()
                    with qv:
                        st.markdown(
                            f'<div style="text-align:center;font-weight:700;padding:0.35rem 0;">{qty}</div>',
                            unsafe_allow_html=True,
                        )
                    with qp:
                        if st.button("＋", key=f"cart_inc_{pid}", width="stretch", disabled=(qty >= 50)):
                            update_cart_quantity(user_id, pid, qty + 1)
                            st.rerun()
                with c_rm:
                    st.write("")
                    if st.button("Remove", key=f"cart_rm_{pid}", width="stretch"):
                        remove_from_cart(user_id, pid)
                        st.rerun()

        if st.button("← Continue Shopping"):
            navigate_to("products")
            st.rerun()

    with col_summary:
        subtotal = float(cart_df["line_total"].sum())
        delivery_fee = 0.0 if subtotal >= FREE_DELIVERY_THRESHOLD else STANDARD_DELIVERY_FEE
        total = subtotal + delivery_fee

        with st.container(border=True):
            st.subheader("Order Summary")
            st.write(f"**Items:** {int(cart_df['quantity'].sum())}")
            st.write(f"**Item Total:** {format_inr(subtotal)}")
            fee_txt = "FREE" if delivery_fee == 0 else format_inr(delivery_fee)
            st.write(f"**Delivery Fee:** {fee_txt}")
            st.divider()
            st.markdown(f"### Total: {format_inr(total)}")

            if st.button("Proceed to Checkout", type="primary", width="stretch"):
                st.session_state.pop("buy_now_item", None)
                navigate_to("checkout")
                st.rerun()

    basket_engine = get_basket_engine()
    cart_ids = cart_df["product_id"].astype(int).tolist()
    suggestions = basket_engine.recommend_for_cart(cart_ids, top_n=4)

    if suggestions:
        st.markdown('<div class="section-heading">Frequently Bought Together</div>', unsafe_allow_html=True)
        cols = st.columns(4)
        for col, item in zip(cols, suggestions):
            with col:
                render_product_card(item, user_id=user_id, key_prefix="cart_comp", show_reason=True)

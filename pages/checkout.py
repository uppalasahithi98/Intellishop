"""
Checkout & Simulated UPI Payment Sandbox Page for IntelliShop.
Supports both full-cart checkout and single-item Buy Now orders.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from database.db import (
    checkout_cart,
    create_direct_order,
    get_cart_items,
    get_product_by_id,
)
from integrations.payment_gateway import is_live_gateway_configured, process_checkout_payment
from pages.ui_components import (
    format_inr,
    get_basket_engine,
    get_hybrid_engine,
    navigate_to,
    render_back_button,
    render_product_image_html,
)

FREE_DELIVERY_THRESHOLD = 499.0
STANDARD_DELIVERY_FEE = 40.0


def render_checkout_page(user: dict[str, Any]) -> None:
    """Render delivery address, order summary, delivery fee, and sandbox payment selection."""
    render_back_button(default_fallback="cart", key="checkout_back_btn")
    user_id = int(user["id"])
    buy_now_info = st.session_state.get("buy_now_item")

    st.markdown(
        """
        <div class="instamart-banner">
            <h1>Checkout & Payment</h1>
            <p>Confirm your delivery address, review your order summary, and choose a payment option.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.get("last_order_confirmation"):
        conf = st.session_state.pop("last_order_confirmation")
        st.success(f"Order **{conf['order_id']}** confirmed! {conf['message']}")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Continue Shopping", type="primary", width="stretch"):
                navigate_to("products")
                st.rerun()
        with c2:
            if st.button("Go to Home", width="stretch"):
                navigate_to("home")
                st.rerun()
        return

    # Build item list (either Buy Now single item or Cart items)
    items: list[dict[str, Any]] = []
    is_buy_now = False
    if buy_now_info:
        prod = get_product_by_id(int(buy_now_info["product_id"]))
        if prod is not None:
            qty = int(buy_now_info.get("quantity", 1))
            items.append(
                {
                    "product_id": int(prod["id"]),
                    "name": prod["name"],
                    "brand": prod["brand"],
                    "category": prod["category"],
                    "image_url": prod["image_url"],
                    "price": float(prod["price"]),
                    "quantity": qty,
                    "selected_size": str(buy_now_info.get("selected_size") or ""),
                    "line_total": float(prod["price"]) * qty,
                }
            )
            is_buy_now = True

    if not items:
        cart_df = get_cart_items(user_id)
        if cart_df.empty:
            st.info("You have no items to check out yet.")
            if st.button("Browse Products", type="primary"):
                navigate_to("products")
                st.rerun()
            return
        items = cart_df.to_dict(orient="records")

    item_total = sum(float(it["line_total"]) for it in items)
    delivery_fee = 0.0 if item_total >= FREE_DELIVERY_THRESHOLD else STANDARD_DELIVERY_FEE
    final_total = item_total + delivery_fee

    if not is_live_gateway_configured():
        st.info(
            "**Payment Sandbox Mode:** Live payment gateway API keys are not configured. "
            "Orders placed here use a safe simulated checkout—no real UPI PIN, card CVV, or money is charged."
        )

    col_left, col_right = st.columns([1.45, 1.0], gap="large")

    with col_left:
        with st.container(border=True):
            st.subheader("1. Delivery Address")
            default_city = st.session_state.get("delivery_location", "Bengaluru · 560001")
            c_name, c_phone = st.columns(2)
            with c_name:
                rec_name = st.text_input("Recipient Name", value=user["name"])
            with c_phone:
                phone = st.text_input("Mobile Number", placeholder="10-digit mobile number")
            street = st.text_input(
                "Flat / House No., Building, Street",
                placeholder="e.g., 42, Indiranagar 100 Feet Road",
            )
            c_city, c_pin = st.columns(2)
            with c_city:
                city = st.text_input("City / Area", value=default_city.split("·")[0].strip())
            with c_pin:
                pincode = st.text_input(
                    "PIN Code",
                    value=default_city.split("·")[1].strip() if "·" in default_city else "560001",
                )

        with st.container(border=True):
            st.subheader("2. Payment Method")
            payment_method = st.radio(
                "Select Payment Option",
                ["UPI", "Credit / Debit Card", "Cash on Delivery"],
                horizontal=True,
            )

            upi_app: str | None = None
            upi_id: str | None = None
            if payment_method == "UPI":
                st.caption("Simulated UPI Sandbox Apps (no real UPI PIN is collected):")
                upi_app = st.radio(
                    "Choose UPI App",
                    ["Google Pay", "PhonePe", "Paytm"],
                    horizontal=True,
                )
                upi_id = st.text_input(
                    "Demo UPI ID (optional)",
                    value="shopper@okaxis",
                    help="Simulated UPI handle only—no real bank authentication happens.",
                )
            elif payment_method == "Credit / Debit Card":
                st.text_input("Cardholder Name (Sandbox)", value=user["name"])
                st.caption("Sandbox simulation only — do not enter real card numbers or CVVs.")
            else:
                st.caption("Pay on delivery (simulated demo order).")

    with col_right:
        with st.container(border=True):
            st.subheader("Order Summary")
            for it in items:
                c_img, c_txt = st.columns([0.65, 2.0])
                with c_img:
                    render_product_image_html(
                        str(it["image_url"]),
                        alt_text=str(it["name"]),
                        category=str(it["category"]),
                        height_px=56,
                    )
                with c_txt:
                    sz = str(it.get("selected_size") or "").strip()
                    sz_txt = f" · Size {sz}" if sz else ""
                    st.markdown(f"**{it['name']}**")
                    st.caption(f"{it['brand']}{sz_txt} · Qty {int(it['quantity'])} · {format_inr(float(it['line_total']))}")

            st.divider()
            st.write(f"**Item Total:** {format_inr(item_total)}")
            fee_label = "FREE" if delivery_fee == 0 else format_inr(delivery_fee)
            st.write(f"**Delivery Fee:** {fee_label}")
            if delivery_fee > 0:
                st.caption(f"Add {format_inr(FREE_DELIVERY_THRESHOLD - item_total)} more for free delivery.")
            st.divider()
            st.markdown(f"### Final Total: {format_inr(final_total)}")

            btn_label = (
                f"Simulate {payment_method} Order ({format_inr(final_total)})"
                if not is_live_gateway_configured()
                else f"Pay {format_inr(final_total)}"
            )
            if st.button(btn_label, type="primary", width="stretch"):
                if not rec_name.strip() or not street.strip() or not city.strip():
                    st.error("Please fill in your recipient name, street address, and city.")
                else:
                    pay_res = process_checkout_payment(
                        amount_inr=final_total,
                        payment_method=payment_method,
                        upi_app=upi_app,
                        upi_id=upi_id,
                    )
                    if not pay_res.success:
                        st.error(pay_res.message)
                    else:
                        full_addr = f"{rec_name.strip()}, {street.strip()}, {city.strip()} - {pincode.strip()} ({phone.strip()})"
                        if is_buy_now:
                            order_id = create_direct_order(
                                user_id=user_id,
                                product_id=int(items[0]["product_id"]),
                                quantity=int(items[0]["quantity"]),
                                selected_size=str(items[0].get("selected_size") or ""),
                                delivery_address=full_addr,
                                delivery_fee=delivery_fee,
                                payment_method=pay_res.payment_method,
                                payment_status=pay_res.status_label,
                                transaction_ref=pay_res.transaction_ref,
                            )
                            st.session_state.pop("buy_now_item", None)
                        else:
                            order_id = checkout_cart(
                                user_id=user_id,
                                delivery_address=full_addr,
                                delivery_fee=delivery_fee,
                                payment_method=pay_res.payment_method,
                                payment_status=pay_res.status_label,
                                transaction_ref=pay_res.transaction_ref,
                            )
                        get_hybrid_engine().sync_with_db()
                        get_basket_engine(force=True)
                        st.session_state["last_order_confirmation"] = {
                            "order_id": order_id,
                            "message": pay_res.message,
                        }
                        st.rerun()

            if is_buy_now:
                if st.button("Cancel Buy Now & Return to Cart", width="stretch"):
                    st.session_state.pop("buy_now_item", None)
                    navigate_to("cart")
                    st.rerun()

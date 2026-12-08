"""
Product Details Page for IntelliShop.
Includes:
- Interactive − / + quantity stepper
- Fashion (S, M, L, XL, XXL) & Footwear (UK 6–11) size selection
- Structured Product Features, Highlights & Item Specifications
- Add to Cart, Buy Now, Wishlist, Similar Products & Frequently Bought Together
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from database.db import (
    INTERACTION_WEIGHTS,
    add_to_cart,
    get_product_by_id,
    get_product_reviews,
    is_in_wishlist,
    submit_product_review,
    toggle_wishlist,
)
from pages.ui_components import (
    format_inr,
    get_basket_engine,
    get_hybrid_engine,
    navigate_to,
    render_back_button,
    render_product_card,
    render_product_image_html,
)

FASHION_SIZES = ["S", "M", "L", "XL", "XXL"]
FOOTWEAR_SIZES = ["UK 6", "UK 7", "UK 8", "UK 9", "UK 10", "UK 11"]


def _get_size_options(category: str) -> list[str]:
    if category == "Fashion":
        return FASHION_SIZES
    if category == "Footwear":
        return FOOTWEAR_SIZES
    return []


def _build_product_highlights(product: dict[str, Any], size_options: list[str]) -> list[str]:
    """Generate structured, honest feature highlights from actual product attributes."""
    cat = str(product["category"])
    subcat = str(product["subcategory"])
    brand = str(product["brand"])
    desc = str(product["description"]).strip()

    highlights = [
        f"**Overview:** {desc}",
        f"**Brand & Category:** {brand} — {subcat}",
    ]
    if size_options:
        highlights.append(f"**Available Sizes:** {', '.join(size_options)}")

    if cat == "Fashion":
        highlights.append(f"**Styling & Fit:** Designed under {subcat} for everyday comfort and easy layering.")
    elif cat == "Footwear":
        highlights.append(f"**Use Case:** Everyday {subcat.lower()} built for daily wear and comfort.")
    elif cat == "Grocery":
        highlights.append(f"**Category & Usage:** {subcat} staple suitable for daily kitchen and pantry prep.")
    elif cat == "Electronics":
        highlights.append(f"**Category & Compatibility:** {subcat} accessory/device built for everyday personal or desk setups.")
    elif cat == "Home & Kitchen":
        highlights.append(f"**Home Utility:** Practical {subcat.lower()} item suited for daily household use.")
    elif cat == "Beauty & Wellness":
        highlights.append(f"**Care Routine:** Daily {subcat.lower()} essential.")
    else:
        highlights.append(f"**Category:** Everyday {subcat.lower()} pick under {cat}.")

    raw_tags = [t.strip().capitalize() for t in str(product.get("features", "")).split() if len(t.strip()) > 2]
    unique_tags = list(dict.fromkeys(raw_tags))[:6]
    if unique_tags:
        highlights.append("**Product Tags:** " + ", ".join(unique_tags))
    return highlights


def render_product_details_page(user: dict[str, Any] | None) -> None:
    """Render detailed product page with size selector, −/+ stepper, features & specs."""
    user_id = int(user["id"]) if user is not None else None
    pid = st.session_state.get("selected_product_id")
    if pid is None:
        st.info("Select a product from the catalogue to view its details.")
        if st.button("Browse Catalogue", type="primary"):
            navigate_to("products")
            st.rerun()
        return

    product = get_product_by_id(int(pid))
    if product is None:
        st.error("Product not found.")
        return

    render_back_button(default_fallback="products", key="detail_back_btn")

    availability = product.get("availability") or "Sample Demo Item"
    model_str = product.get("model") or product["sku"]
    rating_val = product.get("rating")
    review_cnt = product.get("review_count")
    orig_price = product.get("original_price")
    disc_pct = product.get("discount_pct")
    category = str(product["category"])
    size_options = _get_size_options(category)

    # Persistent quantity & size state per product
    qty_key = f"detail_qty_{pid}"
    if qty_key not in st.session_state:
        st.session_state[qty_key] = 1

    size_key = f"detail_size_{pid}"
    if size_options:
        if size_key not in st.session_state or st.session_state[size_key] not in size_options:
            st.session_state[size_key] = "M" if "M" in size_options else size_options[0]
        chosen_size = str(st.session_state[size_key])
    else:
        chosen_size = ""

    with st.container(border=True):
        col_img, col_info = st.columns([1.0, 1.4], gap="large")
        with col_img:
            render_product_image_html(
                str(product.get("image_url", "")),
                alt_text=str(product["name"]),
                category=category,
                height_px=350,
            )
            st.caption(f"Source: {product['data_source']}")
            if product.get("product_url"):
                st.markdown(f"[Official Product Link]({product['product_url']})")

        with col_info:
            st.caption(f"{category} / {product['subcategory']}")
            st.title(product["name"])
            meta_parts = [
                f"**Brand:** {product['brand']}",
                f"**Status:** {availability}",
            ]
            if rating_val is not None and pd.notna(rating_val):
                rev = f" ({int(review_cnt)} reviews)" if review_cnt is not None and pd.notna(review_cnt) else ""
                meta_parts.append(f"**Rating:** {float(rating_val):.1f} ★{rev}")
            st.markdown(" &nbsp;|&nbsp; ".join(meta_parts))

            price_line = f"## {format_inr(float(product['price']))}"
            if orig_price is not None and pd.notna(orig_price) and float(orig_price) > float(product["price"]):
                price_line += f" &nbsp; ~~{format_inr(float(orig_price))}~~"
            if disc_pct is not None and pd.notna(disc_pct) and int(disc_pct) > 0:
                price_line += f" &nbsp; ({int(disc_pct)}% off)"
            st.markdown(price_line)
            st.write(product["description"])

            # Size selector for Fashion & Footwear
            if size_options:
                st.markdown(f"**Select Size:** `{chosen_size}`")
                s_cols = st.columns(len(size_options))
                for s_col, sz in zip(s_cols, size_options):
                    with s_col:
                        btn_t = "primary" if chosen_size == sz else "secondary"
                        if st.button(sz, key=f"sz_btn_{pid}_{sz}", type=btn_t, width="stretch"):
                            st.session_state[size_key] = sz
                            st.rerun()

            # Interactive − / + Quantity Stepper
            qty = int(st.session_state[qty_key])
            st.markdown("**Quantity:**")
            q_minus, q_val, q_plus, q_sub = st.columns([0.45, 0.55, 0.45, 2.0])
            with q_minus:
                if st.button("−", key=f"qty_dec_{pid}", width="stretch", disabled=(qty <= 1)):
                    st.session_state[qty_key] = max(1, qty - 1)
                    st.rerun()
            with q_val:
                st.markdown(
                    f'<div style="text-align:center;font-weight:800;font-size:1.05rem;padding:0.4rem 0;border:1px solid #E5E7EB;border-radius:8px;background:#F8FAFC;">{qty}</div>',
                    unsafe_allow_html=True,
                )
            with q_plus:
                if st.button("＋", key=f"qty_inc_{pid}", width="stretch", disabled=(qty >= 20)):
                    st.session_state[qty_key] = min(20, qty + 1)
                    st.rerun()
            with q_sub:
                st.markdown(
                    f'<div style="padding:0.45rem 0;color:#374151;font-size:0.92rem;">Subtotal: <b>{format_inr(float(product["price"]) * qty)}</b></div>',
                    unsafe_allow_html=True,
                )

            st.write("")
            c_add, c_buy, c_wish = st.columns([1.25, 1.15, 0.95])
            with c_add:
                if st.button("🛒 Add to Cart", type="primary", width="stretch"):
                    if user_id is None:
                        navigate_to("login")
                        st.rerun()
                    add_to_cart(user_id, int(pid), quantity=qty, selected_size=chosen_size)
                    get_hybrid_engine().record_incremental_interaction(
                        user_id, int(pid), INTERACTION_WEIGHTS["cart_add"]
                    )
                    size_note = f" (Size {chosen_size})" if chosen_size else ""
                    st.success(f"Added {qty} × {product['name']}{size_note} to your cart.")
            with c_buy:
                if st.button("Buy Now", width="stretch"):
                    if user_id is None:
                        navigate_to("login")
                        st.rerun()
                    st.session_state["buy_now_item"] = {
                        "product_id": int(pid),
                        "quantity": qty,
                        "selected_size": chosen_size,
                    }
                    navigate_to("checkout")
                    st.rerun()
            with c_wish:
                in_wish = is_in_wishlist(user_id, int(pid)) if user_id is not None else False
                wish_label = "♥ Saved" if in_wish else "♡ Wishlist"
                if st.button(wish_label, width="stretch"):
                    if user_id is None:
                        navigate_to("login")
                        st.rerun()
                    now_saved = toggle_wishlist(user_id, int(pid))
                    if now_saved:
                        get_hybrid_engine().record_incremental_interaction(
                            user_id, int(pid), INTERACTION_WEIGHTS["like"]
                        )
                    st.toast("Saved to Wishlist" if now_saved else "Removed from Wishlist")
                    st.rerun()

    # Proper Features & Item Details Section
    st.markdown('<div class="section-heading">Product Features & Item Details</div>', unsafe_allow_html=True)
    c_feat, c_spec = st.columns([1.25, 1.0], gap="large")
    with c_feat:
        with st.container(border=True):
            st.subheader("Key Features & Highlights")
            for bullet in _build_product_highlights(product, size_options):
                st.markdown(f"- {bullet}")

    with c_spec:
        with st.container(border=True):
            st.subheader("Item Specifications")
            spec_rows = [
                {"Attribute": "Product Name", "Details": product["name"]},
                {"Attribute": "Brand", "Details": product["brand"]},
                {"Attribute": "Category", "Details": category},
                {"Attribute": "Subcategory", "Details": product["subcategory"]},
                {"Attribute": "Price (INR)", "Details": format_inr(float(product["price"]))},
                {"Attribute": "Catalogue Status", "Details": availability},
            ]
            if size_options:
                spec_rows.insert(4, {"Attribute": "Available Sizes", "Details": ", ".join(size_options)})
                spec_rows.insert(5, {"Attribute": "Selected Size", "Details": chosen_size})
            st.dataframe(pd.DataFrame(spec_rows), width="stretch", hide_index=True)

    engine = get_hybrid_engine()

    # Customer Reviews & Ratings Section
    st.markdown('<div class="section-heading">Customer Reviews & Ratings</div>', unsafe_allow_html=True)
    reviews_df = get_product_reviews(int(pid))
    c_rev_list, c_rev_form = st.columns([1.3, 1.0], gap="large")
    with c_rev_list:
        with st.container(border=True):
            if reviews_df.empty:
                st.caption("No customer reviews yet. Share your experience with this product.")
            else:
                for _, rev in reviews_df.iterrows():
                    stars = "★" * int(round(float(rev["rating"]))) + "☆" * (5 - int(round(float(rev["rating"]))))
                    st.markdown(f"**{rev['reviewer_name']}** · {stars} ({float(rev['rating']):.1f}/5)")
                    if str(rev.get("review_text") or "").strip():
                        st.write(str(rev["review_text"]).strip())
                    st.caption(f"Reviewed on {str(rev['created_at'])[:10]}")
                    st.divider()
    with c_rev_form:
        with st.container(border=True):
            st.subheader("Write a Review")
            if user_id is None:
                st.caption("Sign in to rate and review this item.")
                if st.button("Sign In to Review", key=f"rev_signin_{pid}", width="stretch"):
                    navigate_to("login")
                    st.rerun()
            else:
                rating_labels = {
                    5: "5 ★ — Excellent",
                    4: "4 ★ — Very Good",
                    3: "3 ★ — Good",
                    2: "2 ★ — Fair",
                    1: "1 ★ — Poor",
                }
                with st.form(f"review_form_{pid}"):
                    chosen_rating = st.selectbox(
                        "Your Rating",
                        options=[5, 4, 3, 2, 1],
                        format_func=lambda x: rating_labels[x],
                    )
                    review_text = st.text_area(
                        "Your Review (optional)",
                        placeholder="Share what you liked or disliked about quality, fit, or performance...",
                        height=90,
                    )
                    rev_submitted = st.form_submit_button("Submit Review", type="primary", width="stretch")
                if rev_submitted:
                    applied_weight = submit_product_review(
                        user_id=user_id,
                        product_id=int(pid),
                        rating=float(chosen_rating),
                        review_text=review_text,
                    )
                    engine.record_incremental_interaction(user_id, int(pid), applied_weight)
                    st.toast("Thank you! Your review has been saved and used to refine your recommendations.")
                    st.rerun()

    st.markdown('<div class="section-heading">Similar Products</div>', unsafe_allow_html=True)
    similar = engine.get_similar_products(int(pid), top_n=4)
    if similar:
        cols = st.columns(4)
        for col, item in zip(cols, similar):
            with col:
                render_product_card(item, user_id=user_id, key_prefix="detail_sim", show_reason=True)

    basket_engine = get_basket_engine()
    fbt = basket_engine.frequently_bought_together(int(pid), top_n=4)
    if fbt:
        st.markdown('<div class="section-heading">Frequently Bought Together</div>', unsafe_allow_html=True)
        cols = st.columns(4)
        for col, item in zip(cols, fbt):
            with col:
                render_product_card(item, user_id=user_id, key_prefix="detail_fbt", show_reason=True)

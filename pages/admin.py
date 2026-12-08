"""
Admin & Recommendation Analytics Dashboard (Separate from Customer Shopping UI).

Demonstrates to Hackathon Mentors:
A. User Analytics (registered users, interests, preferences, search & interaction history)
B. Recommendation Analytics (Content Score, Collaborative Score, Final Hybrid Score, Reasons)
C. Model Evaluation (Precision@10, Recall@10, NDCG@10, Catalogue Coverage % vs Popularity Baseline)
D. Performance (Response latency < 200ms, catalogue size, interactions, incremental vs retrain info)
E. Demo Testing (Interactive Customer A / B / C / Cold-Start comparison)
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from data.prepare_data import resolve_product_image
from database.db import (
    add_product,
    get_all_products_df,
    get_all_users_df,
    get_db_stats,
    get_interactions_df,
    get_recent_searches,
    get_user_by_email,
    get_user_by_id,
    get_user_interaction_history,
    get_user_preferences,
    get_user_reviewed_products,
    upsert_products_df,
)
from evaluation.metrics import run_benchmark_evaluation
from integrations.catalog_providers import (
    fetch_flipkart_affiliate_products,
    get_catalog_provider_statuses,
    load_authorised_csv_feed,
)
from integrations.payment_gateway import is_live_gateway_configured
from pages.ui_components import (
    ALL_CATEGORIES,
    format_inr,
    get_basket_engine,
    get_hybrid_engine,
    navigate_to,
)
from recommendation.hybrid import HybridRecommender


def render_admin_page(user: dict[str, Any]) -> None:
    """Render the dedicated Admin & AI Recommendation Analytics Dashboard."""
    c_title, c_back = st.columns([3.5, 1.0])
    with c_title:
        st.markdown(
            """
            <div class="instamart-banner">
                <h1>Admin & Recommendation Analytics Dashboard</h1>
                <p>Technical model inspection, user analytics, offline evaluation benchmarks, and mentor demo testing.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_back:
        st.write("")
        st.write("")
        if st.button("← Storefront View", width="stretch"):
            navigate_to("home")
            st.rerun()

    stats = get_db_stats()
    products_df = get_all_products_df()
    interactions_df = get_interactions_df()
    users_df = get_all_users_df()
    engine = get_hybrid_engine()

    # D. Performance & Platform KPIs
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Registered Users", stats["total_users"])
    k2.metric("Catalogue Size", stats["total_products"])
    k3.metric("Total Interactions", stats["total_interactions"])
    k4.metric("Completed Orders", stats["total_orders"])

    tab_demo, tab_users, tab_eval, tab_catalog = st.tabs(
        [
            "Recommendation Analytics & Demo Testing",
            "User & Brand Analytics",
            "Model Evaluation & Latency",
            "API Integrations & Catalogue Tools",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: B & E — Recommendation Analytics + Demo Testing
    # ------------------------------------------------------------------
    with tab_demo:
        st.subheader("Live Hybrid Recommendation Inspector")
        st.caption(
            "Adjust Content-Based vs Collaborative weights and inspect exact scores & explanations for any customer."
        )

        c_user, c_w, c_n = st.columns([1.8, 1.4, 0.8])
        user_options = {
            f"{r['name']} ({r['email']})": int(r["id"])
            for _, r in users_df.iterrows()
        }
        with c_user:
            selected_label = st.selectbox("Select Customer", list(user_options.keys()))
            target_uid = user_options[selected_label]
        with c_w:
            cw = st.slider(
                "Content-Based Weight (Collaborative = 1 - Content)",
                min_value=0.0,
                max_value=1.0,
                value=0.50,
                step=0.05,
            )
            kw = round(1.0 - cw, 2)
            st.caption(f"Formula: `{cw:.2f} × Content + {kw:.2f} × Collaborative`")
        with c_n:
            top_n = st.number_input("Top K", min_value=5, max_value=20, value=10)

        custom_engine = HybridRecommender(content_weight=cw, collab_weight=kw)
        custom_engine.products_df = engine.products_df
        custom_engine.interactions_df = engine.interactions_df
        custom_engine.content_model = engine.content_model
        custom_engine.collab_model = engine.collab_model

        recs, meta = custom_engine.recommend_for_user(target_uid, top_n=int(top_n))
        prefs = get_user_preferences(target_uid)
        target_user = get_user_by_id(target_uid) or {}
        recent_searches = get_recent_searches(target_uid, limit=8)
        reviewed_df = get_user_reviewed_products(target_uid)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Response Latency", f"{meta['latency_ms']} ms", delta="< 200 ms target")
        m2.metric("Cold-Start Mode", "Yes" if meta["is_cold_start"] else "No")
        m3.metric("Effective Weights", f"{meta['effective_content_weight']} / {meta['effective_collab_weight']}")
        m4.metric("Search / Wishlist Signals", f"{meta['search_signals_used']} / {meta['wishlist_signals_used']}")

        age_lbl = str(target_user.get("age")) if target_user.get("age") is not None else "Unset"
        gender_lbl = str(target_user.get("gender") or "Unset")
        occ_lbl = str(target_user.get("occupation") or "Unset")
        searches_lbl = ", ".join(recent_searches) if recent_searches else "None"
        st.write(
            f"**Profile:** Age `{age_lbl}` · Gender `{gender_lbl}` · Occupation `{occ_lbl}` · "
            f"**Preferred Categories:** `{', '.join(prefs['categories']) or 'None'}` · "
            f"**Recent Searches:** `{searches_lbl}` · **Mode:** `{meta['mode']}`"
        )

        if recs:
            rec_rows = []
            for idx, r in enumerate(recs, start=1):
                rec_rows.append(
                    {
                        "Rank": idx,
                        "Product": r["name"],
                        "Brand": r["brand"],
                        "Category": r["category"],
                        "Price": format_inr(float(r["price"])),
                        "Content Score": r["content_score"],
                        "Collab Score": r["collab_score"],
                        "Profile Bonus": r.get("profile_bonus", 0.0),
                        "Final Hybrid Score": r["hybrid_score"],
                        "Strategy": r["strategy_tag"],
                        "Reason": r["reason"],
                    }
                )
            st.dataframe(pd.DataFrame(rec_rows), width="stretch", hide_index=True)

        if not reviewed_df.empty:
            with st.expander(f"Products Reviewed by Customer ({len(reviewed_df)})"):
                st.dataframe(
                    reviewed_df[["name", "brand", "category", "rating", "review_text", "created_at"]].rename(
                        columns={
                            "name": "Product",
                            "brand": "Brand",
                            "category": "Category",
                            "rating": "Rating",
                            "review_text": "Review",
                            "created_at": "Reviewed At",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

        st.divider()
        st.subheader("Cross-Customer Personalisation Proof (Customer A vs B vs C vs Cold-Start)")
        demo_emails = [
            ("Customer A (Grocery & Home)", "mother@intellishop.demo"),
            ("Customer B (Electronics)", "father@intellishop.demo"),
            ("Customer C (Watches, Fashion, Footwear)", "student@intellishop.demo"),
            ("Cold-Start User (0 History)", "newuser@intellishop.demo"),
        ]
        demo_cols = st.columns(len(demo_emails))
        for col, (title, em) in zip(demo_cols, demo_emails):
            u = get_user_by_email(em)
            with col:
                with st.container(border=True):
                    st.markdown(f"**{title}**")
                    if u is None:
                        st.caption("Not found")
                        continue
                    d_recs, d_meta = custom_engine.recommend_for_user(int(u["id"]), top_n=5)
                    st.caption(f"{d_meta['mode']} · {d_meta['latency_ms']} ms")
                    for idx, it in enumerate(d_recs, start=1):
                        st.write(f"{idx}. **{it['name']}** ({it['category']}) — `{it['hybrid_score']:.2f}`")

    # ------------------------------------------------------------------
    # TAB 2: A — User Analytics, Category & Brand Popularity
    # ------------------------------------------------------------------
    with tab_users:
        st.subheader("Customer Profile, Preferences & Interaction History")
        u_opts = {f"{r['name']} ({r['email']})": int(r["id"]) for _, r in users_df.iterrows()}
        sel_u_label = st.selectbox("Inspect Customer Activity", list(u_opts.keys()), key="admin_u_inspect")
        sel_uid = u_opts[sel_u_label]
        sel_prefs = get_user_preferences(sel_uid)
        sel_searches = get_recent_searches(sel_uid, limit=10)
        sel_history = get_user_interaction_history(sel_uid, limit=25)

        st.write(
            f"- **Selected Categories:** `{', '.join(sel_prefs['categories']) or 'None'}`\n"
            f"- **Interest Tags:** `{', '.join(sel_prefs['interest_tags']) or 'None'}`\n"
            f"- **Recent Search History:** `{', '.join(sel_searches) or 'No searches yet'}`"
        )
        if not sel_history.empty:
            st.dataframe(sel_history, width="stretch", hide_index=True)
        else:
            st.info("This user has zero recorded product interactions (Cold-Start state).")

        st.divider()
        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Category Distribution")
            cat_counts = (
                products_df.groupby("category", as_index=False)["id"]
                .count()
                .rename(columns={"id": "Products", "category": "Category"})
                .sort_values("Products", ascending=False)
            )
            fig_cat = px.bar(
                cat_counts, x="Category", y="Products", color="Category", text="Products", template="plotly_white"
            )
            fig_cat.update_layout(showlegend=False, height=340, margin=dict(t=20, b=20))
            st.plotly_chart(fig_cat, width="stretch")

        with c_right:
            st.subheader("Popular Brands (Weighted Engagement)")
            if not interactions_df.empty:
                merged = interactions_df.merge(
                    products_df[["id", "brand"]], left_on="product_id", right_on="id", how="left"
                )
                brand_pop = (
                    merged.groupby("brand", as_index=False)["weight"]
                    .sum()
                    .sort_values("weight", ascending=False)
                    .head(10)
                    .rename(columns={"brand": "Brand", "weight": "Engagement Score"})
                )
                fig_brand = px.bar(
                    brand_pop.sort_values("Engagement Score", ascending=True),
                    x="Engagement Score",
                    y="Brand",
                    orientation="h",
                    template="plotly_white",
                )
                fig_brand.update_layout(height=340, margin=dict(t=20, b=20))
                st.plotly_chart(fig_brand, width="stretch")

        st.subheader("Popular Products & Interaction Types")
        c_p1, c_p2 = st.columns([1.3, 1.0])
        with c_p1:
            if not interactions_df.empty:
                pop_df = (
                    interactions_df.groupby(["product_name", "category"], as_index=False)["weight"]
                    .sum()
                    .sort_values("weight", ascending=False)
                    .head(10)
                    .rename(columns={"product_name": "Product", "weight": "Engagement Score"})
                )
                fig_pop = px.bar(
                    pop_df.sort_values("Engagement Score", ascending=True),
                    x="Engagement Score",
                    y="Product",
                    color="category",
                    orientation="h",
                    template="plotly_white",
                )
                fig_pop.update_layout(height=350, margin=dict(t=20, b=20))
                st.plotly_chart(fig_pop, width="stretch")
        with c_p2:
            if not interactions_df.empty:
                type_counts = (
                    interactions_df.groupby("interaction_type", as_index=False)["id"]
                    .count()
                    .rename(columns={"id": "Events", "interaction_type": "Action"})
                )
                fig_types = px.pie(
                    type_counts, names="Action", values="Events", hole=0.45, template="plotly_white"
                )
                fig_types.update_layout(height=350, margin=dict(t=20, b=20))
                st.plotly_chart(fig_types, width="stretch")

    # ------------------------------------------------------------------
    # TAB 3: C & D — Model Evaluation & Performance Architecture
    # ------------------------------------------------------------------
    with tab_eval:
        st.subheader("Offline Evaluation vs Popularity Baseline (Chronological Split)")
        st.caption(
            "Evaluated strictly on held-out future interactions (earlier 75% train, later 25% test per user—zero leakage)."
        )

        if st.button("Run Live Benchmark Evaluation", type="primary") or "last_eval_result" not in st.session_state:
            st.session_state["last_eval_result"] = run_benchmark_evaluation(k=10)

        eval_res = st.session_state["last_eval_result"]
        metrics_df: pd.DataFrame = eval_res.get("metrics_df", pd.DataFrame())
        if not metrics_df.empty:
            st.write(
                f"Evaluated across **{eval_res['evaluated_users']}** users "
                f"(`{eval_res['train_rows']}` train events, `{eval_res['test_rows']}` held-out test events)."
            )
            st.dataframe(metrics_df, width="stretch", hide_index=True)

            melted = metrics_df.melt(
                id_vars=["Model"],
                value_vars=["Precision@10", "Recall@10", "NDCG@10"],
                var_name="Metric",
                value_name="Score",
            )
            fig_eval = px.bar(
                melted,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                template="plotly_white",
                title="Ranking Performance Comparison",
            )
            fig_eval.update_layout(height=350)
            st.plotly_chart(fig_eval, width="stretch")

        st.subheader("Model Architecture & Incremental Update Behavior")
        st.info(
            "- **Content-Based Model:** `TfidfVectorizer` (up to 3,000 n-grams) + Cosine Similarity. Retrains **only** when `catalog_dirty == 1` (a product is added/edited).\n"
            "- **Collaborative Model:** `NearestNeighbors(metric='cosine')` over User-Item engagement weights. Views, likes, searches, and cart adds perform **O(1) incremental user-vector updates** without retraining TF-IDF.\n"
            "- **Basket Completion:** `mlxtend` Apriori + Association Rules over `order_id` purchase baskets."
        )

        rules_summary = get_basket_engine().get_top_rules_summary(limit=10)
        if not rules_summary.empty:
            st.subheader("Top Mined Association Rules (mlxtend)")
            st.dataframe(rules_summary, width="stretch", hide_index=True)

    # ------------------------------------------------------------------
    # TAB 4: API Status & New-Product Cold-Start Demo
    # ------------------------------------------------------------------
    with tab_catalog:
        col_api, col_add = st.columns([1.15, 0.85], gap="large")
        with col_api:
            st.subheader("External API & Gateway Integration Status")
            provider_rows = [
                {
                    "Integration": p.name,
                    "Status": "Configured" if p.configured else "Awaiting API Credentials",
                    "Required Env Vars": ", ".join(p.required_env_vars),
                }
                for p in get_catalog_provider_statuses()
            ]
            provider_rows.append(
                {
                    "Integration": "Payment Gateway (Razorpay / Live UPI)",
                    "Status": "Configured" if is_live_gateway_configured() else "Sandbox Simulation Active",
                    "Required Env Vars": "RAZORPAY_KEY_ID, RAZORPAY_KEY_SECRET",
                }
            )
            st.dataframe(pd.DataFrame(provider_rows), width="stretch", hide_index=True)

            with st.expander("Import Authorised CSV Feed or Flipkart Affiliate API"):
                st.caption(
                    "Connect official Flipkart Affiliate / Amazon Creators keys in .env or upload an authorised CSV feed "
                    "(columns: sku, name, brand, category, price, image_url) to import real product prices and brand photos without scraping."
                )
                uploaded_feed = st.file_uploader("Upload Authorised Product CSV", type=["csv"])
                if uploaded_feed is not None and st.button("Import CSV Feed & Retrain Model"):
                    try:
                        feed_df = load_authorised_csv_feed(uploaded_feed)
                        imported = upsert_products_df(feed_df)
                        sync_msg = get_hybrid_engine().sync_with_db()
                        st.success(f"Imported {imported} authorised product(s). Sync: {sync_msg}.")
                    except Exception as exc:
                        st.error(f"Feed import failed: {exc}")

                fk_url = st.text_input(
                    "Official Flipkart Affiliate Category Feed URL",
                    placeholder="https://affiliate-api.flipkart.net/affiliate/1.0/feeds/...",
                )
                if st.button("Fetch Official Flipkart Feed") and fk_url.strip():
                    try:
                        fk_df = fetch_flipkart_affiliate_products(fk_url.strip())
                        if fk_df.empty:
                            st.warning("No eligible products returned from the feed URL.")
                        else:
                            imported = upsert_products_df(fk_df)
                            sync_msg = get_hybrid_engine().sync_with_db()
                            st.success(f"Synced {imported} Flipkart Affiliate product(s). Sync: {sync_msg}.")
                    except Exception as exc:
                        st.error(f"Flipkart Affiliate sync skipped/failed: {exc}")

            st.subheader("Registered Accounts Overview")
            st.dataframe(
                users_df[["id", "name", "email", "role", "occupation", "onboarding_completed"]],
                width="stretch",
                hide_index=True,
            )

        with col_add:
            st.subheader("Add New Demo Product (New-Product Cold-Start)")
            with st.form("add_new_product_form"):
                sku = st.text_input("SKU", value=f"NEW-{stats['total_products'] + 1:03d}")
                name = st.text_input("Product Name", placeholder="e.g., Masala Oats Classic")
                category = st.selectbox("Category", ALL_CATEGORIES)
                subcategory = st.text_input("Subcategory", value="Snacks & Drinks")
                brand = st.text_input("Brand", value="Tata Sampann")
                price = st.number_input("Price (INR ₹)", min_value=10.0, max_value=250000.0, value=199.0)
                description = st.text_area("Description", placeholder="Describe the product...")
                features = st.text_input("Keywords", placeholder="e.g., oats breakfast masala healthy")
                submitted = st.form_submit_button("Add Product & Retrain TF-IDF", type="primary", width="stretch")

            if submitted:
                if not name.strip() or not description.strip():
                    st.error("Please enter both a product name and description.")
                else:
                    try:
                        img = resolve_product_image(sku, category)
                        new_pid = add_product(
                            sku=sku,
                            name=name,
                            category=category,
                            subcategory=subcategory or category,
                            brand=brand or "Demo",
                            price=float(price),
                            description=description,
                            features=features or f"{category} {name}",
                            image_url=img,
                        )
                        sync_info = get_hybrid_engine().sync_with_db()
                        st.success(f"Added **{name}** (ID `{new_pid}`). Model sync: `{sync_info}`.")
                    except Exception as exc:
                        st.error(f"Could not add product: {exc}")

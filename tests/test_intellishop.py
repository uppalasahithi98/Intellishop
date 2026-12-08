"""
Comprehensive End-to-End Test Suite for IntelliShop (PS-06).
Uses isolated temporary SQLite databases so live app data is never touched.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from chatbot.assistant import SmartShoppingAssistant
from data.prepare_data import clean_products_dataframe, prepare_and_seed_database
from database.db import (
    add_product,
    add_to_cart,
    authenticate_user,
    checkout_cart,
    create_user,
    get_all_products_df,
    get_cart_items,
    get_interactions_df,
    get_order_baskets,
    get_recent_searches,
    get_user_by_email,
    get_user_interaction_history,
    get_user_preferences,
    get_wishlist_items,
    init_db,
    is_in_wishlist,
    log_interaction,
    log_search_query,
    remove_from_wishlist,
    save_user_onboarding,
    toggle_wishlist,
)
from evaluation.metrics import (
    catalogue_coverage,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    run_benchmark_evaluation,
    temporal_train_test_split,
)
from recommendation.basket_completion import BasketCompletionEngine
from recommendation.hybrid import HybridRecommender


@pytest.fixture()
def seeded_db(tmp_path: Path) -> Path:
    """Create and seed an isolated temporary SQLite database for each test."""
    db_file = tmp_path / "test_intellishop.db"
    prepare_and_seed_database(db_path=db_file, force_reseed=True)
    return db_file


def test_auth_hashing_and_onboarding(tmp_path: Path) -> None:
    db_file = tmp_path / "auth.db"
    init_db(db_file)

    created = create_user("Test User", "test@example.com", "Secret123!", db_path=db_file)
    assert "password_hash" not in created
    assert created["email"] == "test@example.com"

    assert authenticate_user("test@example.com", "WrongPass", db_path=db_file) is None
    authed = authenticate_user("test@example.com", "Secret123!", db_path=db_file)
    assert authed is not None and authed["id"] == created["id"]

    updated = save_user_onboarding(
        user_id=created["id"],
        name="Test User",
        age=22,
        gender="Prefer not to say",
        occupation="Student",
        preferred_categories=["Grocery", "Electronics"],
        interest_tags=["Coffee", "Earbuds"],
        db_path=db_file,
    )
    assert updated["onboarding_completed"] is True
    prefs = get_user_preferences(created["id"], db_path=db_file)
    assert prefs["categories"] == ["Grocery", "Electronics"]


def test_pandas_cleaning_removes_duplicates_and_fixes_nulls() -> None:
    raw = pd.DataFrame(
        [
            {
                "sku": "TST-1",
                "name": "  Fresh Bread ",
                "category": "Grocery",
                "subcategory": None,
                "brand": None,
                "price": "4.50",
                "description": "Baked fresh",
                "features": "bread",
                "image_url": "",
                "stock": None,
                "rating": 4.9,
            },
            {
                "sku": "TST-1",
                "name": "Duplicate Bread",
                "category": "Grocery",
                "subcategory": "Bakery",
                "brand": "BakeCo",
                "price": 5.0,
                "description": "Dup",
                "features": "bread",
                "image_url": "",
                "stock": 10,
                "rating": 4.5,
            },
        ]
    )
    cleaned = clean_products_dataframe(raw)
    assert len(cleaned) == 1
    assert cleaned.iloc[0]["name"] == "Fresh Bread"
    assert cleaned.iloc[0]["brand"] == "Generic"
    assert cleaned.iloc[0]["price"] == 4.50


def test_family_personalisation_and_cold_start(seeded_db: Path) -> None:
    engine = HybridRecommender()
    engine.sync_with_db(db_path=seeded_db)

    mother = get_user_by_email("mother@intellishop.demo", db_path=seeded_db)
    father = get_user_by_email("father@intellishop.demo", db_path=seeded_db)
    student = get_user_by_email("student@intellishop.demo", db_path=seeded_db)
    cold_user = get_user_by_email("newuser@intellishop.demo", db_path=seeded_db)
    assert mother and father and student and cold_user

    m_recs, m_meta = engine.recommend_for_user(mother["id"], top_n=8, db_path=seeded_db)
    f_recs, f_meta = engine.recommend_for_user(father["id"], top_n=8, db_path=seeded_db)
    s_recs, _ = engine.recommend_for_user(student["id"], top_n=8, db_path=seeded_db)
    c_recs, c_meta = engine.recommend_for_user(cold_user["id"], top_n=8, db_path=seeded_db)

    # All latency measurements well below 200ms target
    assert m_meta["latency_ms"] < 200.0
    assert f_meta["latency_ms"] < 200.0
    assert c_meta["latency_ms"] < 200.0

    # Personalisation differs meaningfully across family members
    m_cats = {r["category"] for r in m_recs[:4]}
    f_cats = {r["category"] for r in f_recs[:4]}
    s_cats = {r["category"] for r in s_recs[:4]}
    assert "Grocery" in m_cats or "Home & Kitchen" in m_cats
    assert "Electronics" in f_cats or "Accessories" in f_cats
    assert len(s_cats & {"Accessories", "Fashion", "Footwear"}) >= 1
    assert [r["product_id"] for r in m_recs] != [r["product_id"] for r in f_recs]

    # Category diversity: top-8 spans at least 2 categories
    assert len({r["category"] for r in m_recs}) >= 2

    # Every recommendation has a non-empty explanation
    assert all(bool(r["reason"].strip()) for r in m_recs)

    # Cold-start user uses Cold-Start mode and receives preferred categories
    assert c_meta["is_cold_start"] is True
    assert any(r["category"] in {"Grocery", "Electronics"} for r in c_recs[:5])


def test_new_product_cold_start_and_incremental_update(seeded_db: Path) -> None:
    engine = HybridRecommender()
    engine.sync_with_db(db_path=seeded_db)

    # Note: INR prices (₹) are used across the store
    new_pid = add_product(
        sku="NEW-COLD-001",
        name="Organic Espresso Coffee Beans",
        category="Grocery",
        subcategory="Beverages",
        brand="RoastCraft",
        price=599.0,
        description="Freshly roasted single origin organic espresso coffee beans.",
        features="coffee espresso organic beans breakfast",
        db_path=seeded_db,
    )
    sync_info = engine.sync_with_db(db_path=seeded_db)
    assert sync_info["rebuilt_content"] is True

    cold_user = get_user_by_email("newuser@intellishop.demo", db_path=seeded_db)
    assert cold_user is not None
    recs, _ = engine.recommend_for_user(cold_user["id"], top_n=10, db_path=seeded_db)
    rec_ids = [r["product_id"] for r in recs]
    assert new_pid in rec_ids

    # Incremental interaction update works without catalog rebuild
    log_interaction(cold_user["id"], new_pid, "view", db_path=seeded_db)
    engine.record_incremental_interaction(cold_user["id"], new_pid, 1.0)
    assert cold_user["id"] in engine.collab_model.user_id_to_row


def test_basket_completion_and_checkout(seeded_db: Path) -> None:
    products_df = get_all_products_df(db_path=seeded_db)
    baskets = get_order_baskets(db_path=seeded_db)
    basket_engine = BasketCompletionEngine().fit(products_df, baskets)

    bread_id = int(products_df.loc[products_df["sku"] == "GRO-001", "id"].iloc[0])
    butter_id = int(products_df.loc[products_df["sku"] == "GRO-002", "id"].iloc[0])
    jam_id = int(products_df.loc[products_df["sku"] == "GRO-003", "id"].iloc[0])

    # Putting Bread in cart should recommend Butter or Jam via association rules
    suggestions = basket_engine.recommend_for_cart([bread_id], top_n=4)
    suggested_ids = {int(s["product_id"]) for s in suggestions}
    assert butter_id in suggested_ids or jam_id in suggested_ids

    # Real cart checkout creates order and empties cart
    user = get_user_by_email("newuser@intellishop.demo", db_path=seeded_db)
    assert user is not None
    add_to_cart(user["id"], bread_id, quantity=2, db_path=seeded_db)
    assert len(get_cart_items(user["id"], db_path=seeded_db)) == 1
    order_id = checkout_cart(user["id"], db_path=seeded_db)
    assert order_id is not None and order_id.startswith("ORD-")
    assert get_cart_items(user["id"], db_path=seeded_db).empty


def test_smart_shopping_assistant(seeded_db: Path) -> None:
    products_df = get_all_products_df(db_path=seeded_db)
    baskets = get_order_baskets(db_path=seeded_db)
    basket_engine = BasketCompletionEngine().fit(products_df, baskets)
    engine = HybridRecommender()
    engine.sync_with_db(db_path=seeded_db)

    mother = get_user_by_email("mother@intellishop.demo", db_path=seeded_db)
    assert mother is not None
    recs, _ = engine.recommend_for_user(mother["id"], top_n=5, db_path=seeded_db)

    assistant = SmartShoppingAssistant()
    r1 = assistant.reply(
        "Show grocery items under ₹250",
        user=mother,
        products_df=products_df,
        recommendations=recs,
        cart_df=pd.DataFrame(),
        basket_engine=basket_engine,
    )
    assert len(r1.products) > 0
    assert all(p["category"] == "Grocery" and p["price"] <= 250.0 for p in r1.products)

    r2 = assistant.reply(
        "Why did you recommend these?",
        user=mother,
        products_df=products_df,
        recommendations=recs,
        cart_df=pd.DataFrame(),
        basket_engine=basket_engine,
    )
    assert "₹" in r2.text and "Hybrid" not in r2.text and len(r2.products) > 0

    r3 = assistant.reply(
        "Show me popular boAt earphones",
        user=mother,
        products_df=products_df,
        recommendations=recs,
        cart_df=pd.DataFrame(),
        basket_engine=basket_engine,
    )
    assert len(r3.products) > 0
    assert all(p["brand"] == "boAt" for p in r3.products)

    r4 = assistant.reply(
        "Compare boAt and Sony earphones",
        user=mother,
        products_df=products_df,
        recommendations=recs,
        cart_df=pd.DataFrame(),
        basket_engine=basket_engine,
    )
    assert "|" in r4.text and len(r4.products) >= 2

    # Conversational context: search watches -> "Add this product to my cart" -> "What is in my cart?"
    r5 = assistant.reply(
        "Show me watches",
        user=mother,
        products_df=products_df,
        recommendations=recs,
        cart_df=pd.DataFrame(),
        basket_engine=basket_engine,
    )
    assert len(r5.products) > 0

    r6 = assistant.reply(
        "Add this product to my cart",
        user=mother,
        products_df=products_df,
        recommendations=recs,
        cart_df=pd.DataFrame(),
        basket_engine=basket_engine,
        context_products=r5.products,
    )
    assert r6.cart_action_product_id == int(r5.products[0]["product_id"])

    add_to_cart(mother["id"], r6.cart_action_product_id, quantity=1, db_path=seeded_db)
    mother_cart = get_cart_items(mother["id"], db_path=seeded_db)
    r7 = assistant.reply(
        "What is in my cart?",
        user=mother,
        products_df=products_df,
        recommendations=recs,
        cart_df=mother_cart,
        basket_engine=basket_engine,
    )
    assert r5.products[0]["name"] in r7.text and "Subtotal" in r7.text

    # Search history logging feeds into recommendations & admin analytics
    log_search_query(mother["id"], "smartwatch", db_path=seeded_db)
    assert "smartwatch" in get_recent_searches(mother["id"], db_path=seeded_db)
    assert not get_user_interaction_history(mother["id"], db_path=seeded_db).empty
    _, meta_after = engine.recommend_for_user(mother["id"], top_n=5, db_path=seeded_db)
    assert meta_after["search_signals_used"] >= 1


def test_wishlist_inr_formatting_and_verified_images(seeded_db: Path) -> None:
    from PIL import Image
    from database.db import create_direct_order
    from integrations.catalog_providers import get_catalog_provider_statuses
    from integrations.payment_gateway import process_checkout_payment
    from pages.ui_components import format_inr

    assert format_inr(180) == "₹180"
    assert format_inr(1499) == "₹1,499"
    assert format_inr(12999) == "₹12,999"
    assert format_inr(149999) == "₹1,49,999"

    products_df = get_all_products_df(db_path=seeded_db)
    assert len(products_df) == 102
    assert products_df["rating"].isna().all()
    assert products_df["discount_pct"].isna().all()
    for _, row in products_df.iterrows():
        img_path = Path(str(row["image_url"]))
        assert img_path.exists(), f"Missing image file for {row['sku']}: {img_path}"
        with Image.open(img_path) as im:
            im.verify()

    user = get_user_by_email("mother@intellishop.demo", db_path=seeded_db)
    assert user is not None
    pid = int(products_df.iloc[0]["id"])
    assert toggle_wishlist(user["id"], pid, db_path=seeded_db) is True
    assert is_in_wishlist(user["id"], pid, db_path=seeded_db) is True
    assert len(get_wishlist_items(user["id"], db_path=seeded_db)) == 1
    remove_from_wishlist(user["id"], pid, db_path=seeded_db)
    assert is_in_wishlist(user["id"], pid, db_path=seeded_db) is False

    # Sandbox UPI payment & Buy-Now direct order with Fashion size
    fashion_row = products_df[products_df["category"] == "Fashion"].iloc[0]
    add_to_cart(user["id"], int(fashion_row["id"]), quantity=2, selected_size="L", db_path=seeded_db)
    cart_after = get_cart_items(user["id"], db_path=seeded_db)
    assert cart_after.iloc[0]["selected_size"] == "L"
    assert int(cart_after.iloc[0]["quantity"]) == 2

    from pages.product_details import _build_product_highlights, _get_size_options
    assert _get_size_options("Fashion") == ["S", "M", "L", "XL", "XXL"]
    assert len(_build_product_highlights(fashion_row.to_dict(), ["S", "M", "L", "XL", "XXL"])) >= 4

    pay = process_checkout_payment(amount_inr=499.0, payment_method="UPI", upi_app="Google Pay", upi_id="demo@okaxis")
    assert pay.success is True and pay.is_simulation is True
    oid = create_direct_order(
        user_id=user["id"],
        product_id=pid,
        quantity=1,
        selected_size="L",
        delivery_address="Bengaluru 560001",
        delivery_fee=40.0,
        payment_method=pay.payment_method,
        payment_status=pay.status_label,
        transaction_ref=pay.transaction_ref,
        db_path=seeded_db,
    )
    assert oid is not None and oid.startswith("ORD-")

    providers = get_catalog_provider_statuses()
    assert len(providers) == 2 and all(not p.configured for p in providers)


def test_evaluation_metrics_and_temporal_split(seeded_db: Path) -> None:
    assert precision_at_k([1, 2, 3, 4], {2, 4}, k=4) == pytest.approx(0.5)
    assert recall_at_k([1, 2, 3, 4], {2, 4, 9}, k=4) == pytest.approx(2 / 3)
    assert ndcg_at_k([2, 1], {2}, k=2) == pytest.approx(1.0)
    assert catalogue_coverage([[1, 2], [2, 3]], total_products=10) == pytest.approx(30.0)

    interactions_df = get_interactions_df(db_path=seeded_db)
    train_df, test_df = temporal_train_test_split(interactions_df)
    assert not train_df.empty and not test_df.empty

    # Verify chronological guarantee: no user test timestamp precedes their earliest train timestamp
    for uid in test_df["user_id"].unique():
        min_test_ts = test_df[test_df["user_id"] == uid]["created_at"].min()
        min_train_ts = train_df[train_df["user_id"] == uid]["created_at"].min()
        assert min_test_ts >= min_train_ts

    bench = run_benchmark_evaluation(k=10, db_path=seeded_db)
    metrics_df = bench["metrics_df"]
    assert len(metrics_df) == 4
    assert set(metrics_df["Model"]) == {
        "Popularity Baseline",
        "Content-Based",
        "Collaborative Filtering",
        "Hybrid",
    }
    assert (metrics_df["Avg Latency (ms)"] < 200.0).all()


def test_reviews_searches_and_profile_signals(seeded_db: Path) -> None:
    from database.db import (
        create_user,
        get_product_by_id,
        get_product_reviews,
        get_user_reviewed_products,
        submit_product_review,
    )

    created = create_user(
        name="Review Tester",
        email="reviewer@intellishop.demo",
        password="Secret123!",
        db_path=seeded_db,
    )
    uid = int(created["id"])
    save_user_onboarding(
        user_id=uid,
        name="Review Tester",
        age=24,
        gender="Female",
        occupation="Software Engineer",
        preferred_categories=["Beauty & Wellness", "Electronics"],
        interest_tags=["skincare", "wireless earbuds"],
        db_path=seeded_db,
    )
    products_df = get_all_products_df(db_path=seeded_db)
    beauty_items = products_df[products_df["category"] == "Beauty & Wellness"]
    elec_items = products_df[products_df["category"] == "Electronics"]
    assert len(beauty_items) >= 2 and len(elec_items) >= 2

    liked_pid = int(beauty_items.iloc[0]["id"])
    disliked_pid = int(elec_items.iloc[0]["id"])

    w_pos = submit_product_review(uid, liked_pid, rating=5.0, review_text="Great skincare serum!", db_path=seeded_db)
    w_neg = submit_product_review(uid, disliked_pid, rating=1.0, review_text="Did not like build quality", db_path=seeded_db)
    assert w_pos == 4.0 and w_neg == -1.5

    updated_prod = get_product_by_id(liked_pid, db_path=seeded_db)
    assert updated_prod is not None
    assert float(updated_prod["rating"]) == pytest.approx(5.0)
    assert int(updated_prod["review_count"]) == 1

    rev_df = get_product_reviews(liked_pid, db_path=seeded_db)
    assert len(rev_df) == 1 and rev_df.iloc[0]["reviewer_name"] == "Review Tester"

    user_revs = get_user_reviewed_products(uid, db_path=seeded_db)
    assert set(user_revs["product_id"].astype(int).tolist()) == {liked_pid, disliked_pid}

    engine = HybridRecommender()
    engine.sync_with_db(db_path=seeded_db)
    assert (engine.collab_model.matrix >= 0.0).all()

    recs, _ = engine.recommend_for_user(uid, top_n=12, db_path=seeded_db)
    assert len(recs) > 0
    assert all("profile_bonus" in r and 0.0 <= float(r["profile_bonus"]) <= 0.12 for r in recs)
    assert any(r["category"] == "Beauty & Wellness" for r in recs)


def test_remember_me_sessions_password_and_back_navigation(tmp_path: Path) -> None:
    import streamlit as st
    from database.db import (
        create_user_session,
        get_user_by_session_token,
        revoke_all_user_sessions,
        revoke_session_token,
        update_user_password,
    )
    from pages.ui_components import navigate_back, navigate_to

    db_file = tmp_path / "sessions.db"
    init_db(db_file)
    created = create_user("Session User", "session@example.com", "Pass123!", db_path=db_file)
    uid = int(created["id"])

    # Remember Me checked -> persistent 30-day cookie max_age & safe restoration
    rem_token, rem_max_age = create_user_session(uid, remember_me=True, db_path=db_file)
    assert rem_max_age > 0
    restored = get_user_by_session_token(rem_token, db_path=db_file)
    assert restored is not None
    assert restored["id"] == uid and restored["remember_me"] is True
    assert "password_hash" not in restored

    # Shared computer (Remember Me unchecked) -> session-only cookie (max_age == 0)
    tmp_token, tmp_max_age = create_user_session(uid, remember_me=False, db_path=db_file)
    assert tmp_max_age == 0
    restored_tmp = get_user_by_session_token(tmp_token, db_path=db_file)
    assert restored_tmp is not None and restored_tmp["remember_me"] is False

    # Logout revokes single token without affecting other valid token until revoke_all
    revoke_session_token(tmp_token, db_path=db_file)
    assert get_user_by_session_token(tmp_token, db_path=db_file) is None
    assert get_user_by_session_token(rem_token, db_path=db_file) is not None

    revoke_all_user_sessions(uid, db_path=db_file)
    assert get_user_by_session_token(rem_token, db_path=db_file) is None

    # Password update checks current password and updates bcrypt hash
    assert update_user_password(uid, "WrongPass", "NewPass123!", db_path=db_file) is False
    assert update_user_password(uid, "Pass123!", "NewPass123!", db_path=db_file) is True
    assert authenticate_user("session@example.com", "NewPass123!", db_path=db_file) is not None

    # Back-navigation stack preserves trail without wiping user state
    st.session_state["user"] = restored
    st.session_state["page"] = "home"
    st.session_state["nav_history"] = []
    navigate_to("categories")
    navigate_to("products")
    navigate_to("product_details", selected_product_id=12)
    assert st.session_state["page"] == "product_details"
    navigate_back("home")
    assert st.session_state["page"] == "products"
    navigate_back("home")
    assert st.session_state["page"] == "categories"
    navigate_back("home")
    assert st.session_state["page"] == "home"
    assert st.session_state["user"]["id"] == uid


def test_all_pages_and_live_recommendations_ui(seeded_db: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import streamlit as st
    import database.db as db_mod
    from integrations.catalog_providers import normalize_authorised_feed_df
    from pages.categories import render_categories_page
    from pages.cart import render_cart_page
    from pages.checkout import render_checkout_page
    from pages.home import render_home_page
    from pages.login import render_login_page
    from pages.onboarding import render_onboarding_page
    from pages.product_details import render_product_details_page
    from pages.products import render_products_page
    from pages.settings import render_settings_page
    from pages.signup import render_signup_page
    from pages.ui_components import (
        navigate_to,
        render_sidebar_navigation,
        render_top_navbar,
    )
    from pages.wishlist import render_wishlist_page

    monkeypatch.setenv("INTELLISHOP_ACTIVE_DB_OVERRIDE", str(seeded_db))

    # Verify "Power bank" exists and matches search in catalogue
    products_df = db_mod.get_all_products_df(db_path=seeded_db)
    pb_matches = products_df[products_df["name"].str.contains("power bank", case=False, na=False)]
    assert len(pb_matches) >= 1
    pb_pid = int(pb_matches.iloc[0]["id"])

    # Verify category filter navigation routes cleanly to Products
    st.session_state["catalogue_category_filter"] = "Electronics"
    navigate_to("products")
    assert st.session_state["page"] == "products"
    assert st.session_state["catalogue_category_filter"] == "Electronics"

    # Verify live recommendation score updates when user adds Power Bank to cart & wishlist
    user = db_mod.get_user_by_email("mother@intellishop.demo", db_path=seeded_db)
    assert user is not None
    uid = int(user["id"])
    engine = HybridRecommender()
    engine.sync_with_db(db_path=seeded_db)
    st.session_state["hybrid_engine"] = engine

    db_mod.add_to_cart(uid, pb_pid, quantity=1, db_path=seeded_db)
    engine.record_incremental_interaction(uid, pb_pid, db_mod.INTERACTION_WEIGHTS["cart_add"])
    db_mod.toggle_wishlist(uid, pb_pid, db_path=seeded_db)
    engine.record_incremental_interaction(uid, pb_pid, db_mod.INTERACTION_WEIGHTS["like"])
    db_mod.log_search_query(uid, "power bank", db_path=seeded_db)

    recs_after, meta_after = engine.recommend_for_user(uid, top_n=10, db_path=seeded_db)
    assert len(recs_after) == 10 and meta_after["latency_ms"] < 200.0
    assert any(r["category"] == "Electronics" for r in recs_after)

    # Verify authorised partner feed normalizer & page module imports
    feed_df = normalize_authorised_feed_df(
        pd.DataFrame(
            [
                {
                    "sku": "EXT-001",
                    "name": "Sample Authorised Watch",
                    "brand": "Titan",
                    "category": "Accessories",
                    "price": 2499.0,
                    "image_url": "https://example.com/watch.jpg",
                }
            ]
        )
    )
    assert int(feed_df.iloc[0]["is_synthetic"]) == 0
    assert callable(render_top_navbar) and callable(render_sidebar_navigation)
    assert all(
        callable(fn)
        for fn in [
            render_login_page,
            render_signup_page,
            render_home_page,
            render_categories_page,
            render_products_page,
            render_product_details_page,
            render_wishlist_page,
            render_cart_page,
            render_checkout_page,
            render_onboarding_page,
            render_settings_page,
        ]
    )
    navigate_to("home", push_history=False)


def test_saved_account_quick_signin_and_brand_logos(tmp_path: Path) -> None:
    from PIL import Image
    from database.db import (
        authenticate_with_saved_profile,
        create_saved_device_profile,
        get_saved_profiles_from_tokens,
        revoke_saved_device_profile,
    )
    from pages.ui_components import POPULAR_BRANDS, get_brand_logo_src

    db_file = tmp_path / "quick_login.db"
    init_db(db_file)
    user = create_user("Quick Shopper", "quick@example.com", "Secret123!", db_path=db_file)
    uid = int(user["id"])

    saved_tok = create_saved_device_profile(uid, db_path=db_file)
    profiles = get_saved_profiles_from_tokens([saved_tok], db_path=db_file)
    assert len(profiles) == 1 and profiles[0]["email"] == "quick@example.com"
    assert "password_hash" not in profiles[0]

    authed = authenticate_with_saved_profile(saved_tok, db_path=db_file)
    assert authed is not None and authed["id"] == uid

    revoke_saved_device_profile(saved_tok, db_path=db_file)
    assert authenticate_with_saved_profile(saved_tok, db_path=db_file) is None

    # All 6 top Featured Brands resolve verified PNG brand logos locally
    for brand_name, _ in POPULAR_BRANDS[:6]:
        src = get_brand_logo_src(brand_name)
        assert src.startswith("data:image/png;base64,"), f"Missing logo for {brand_name}"
        slug = brand_name.lower().replace("'", "").replace("&", "and").replace(" ", "_")
        with Image.open(Path("data/brand_logos") / f"{slug}.png") as im:
            im.verify()

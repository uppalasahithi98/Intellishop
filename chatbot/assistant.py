"""
Catalogue-Grounded IntelliShop Assistant.

Supports:
1. Product discovery & keyword search
2. Category & subcategory navigation
3. Brand-based search (e.g., "Show me popular boAt earphones")
4. Side-by-side product comparisons grounded in actual database attributes
5. Personalised product suggestions
6. Cart & Frequently-Bought-Together assistance
7. Common shopping FAQs (delivery, UPI sandbox, wishlist)

Strict Grounding Rule:
- Retrieves products and prices exclusively from the live SQLite/Pandas catalogue.
- Never invents products, prices, ratings, or discounts.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

CATEGORIES = [
    "Grocery",
    "Electronics",
    "Fashion",
    "Footwear",
    "Home & Kitchen",
    "Accessories",
    "Beauty & Wellness",
    "Toys & Stationery",
    "Pet Supplies",
    "Sports & Fitness",
    "Puja Store",
]

CATEGORY_ALIASES: dict[str, str] = {
    "grocery": "Grocery",
    "groceries": "Grocery",
    "vegetables": "Grocery",
    "fruits": "Grocery",
    "dairy": "Grocery",
    "atta": "Grocery",
    "rice": "Grocery",
    "masala": "Grocery",
    "ghee": "Grocery",
    "snacks": "Grocery",
    "electronics": "Electronics",
    "mobile": "Electronics",
    "mobiles": "Electronics",
    "phone": "Electronics",
    "laptop": "Electronics",
    "laptops": "Electronics",
    "earphone": "Electronics",
    "earphones": "Electronics",
    "earbuds": "Electronics",
    "headphone": "Electronics",
    "headphones": "Electronics",
    "smartwatch": "Electronics",
    "smartwatches": "Electronics",
    "speaker": "Electronics",
    "speakers": "Electronics",
    "fashion": "Fashion",
    "shirt": "Fashion",
    "kurta": "Fashion",
    "hoodie": "Fashion",
    "jeans": "Fashion",
    "ethnic": "Fashion",
    "sportswear": "Fashion",
    "footwear": "Footwear",
    "shoes": "Footwear",
    "sandals": "Footwear",
    "slippers": "Footwear",
    "sneakers": "Footwear",
    "home": "Home & Kitchen",
    "kitchen": "Home & Kitchen",
    "cookware": "Home & Kitchen",
    "cleaning": "Home & Kitchen",
    "accessories": "Accessories",
    "watch": "Accessories",
    "watches": "Accessories",
    "bag": "Accessories",
    "bags": "Accessories",
    "wallet": "Accessories",
    "jewellery": "Accessories",
    "beauty": "Beauty & Wellness",
    "skincare": "Beauty & Wellness",
    "hair": "Beauty & Wellness",
    "makeup": "Beauty & Wellness",
    "bath": "Beauty & Wellness",
    "toys": "Toys & Stationery",
    "stationery": "Toys & Stationery",
    "pet": "Pet Supplies",
    "dog": "Pet Supplies",
    "cat": "Pet Supplies",
    "sports": "Sports & Fitness",
    "fitness": "Sports & Fitness",
    "yoga": "Sports & Fitness",
    "cricket": "Sports & Fitness",
    "puja": "Puja Store",
    "diya": "Puja Store",
}

PAGE_NAVIGATION_HINTS: list[tuple[tuple[str, ...], str, str]] = [
    (("cart", "checkout", "basket"), "cart", "Open Shopping Cart"),
    (("wishlist", "saved", "favorites"), "wishlist", "Open Wishlist"),
    (("home", "for you", "personal"), "home", "Go to Home"),
    (("catalogue", "catalog", "browse", "all products"), "products", "Open Product Catalogue"),
    (("profile", "preference", "interests"), "onboarding", "Edit Shopping Interests"),
]


@dataclass
class AssistantResponse:
    """Structured response returned by SmartShoppingAssistant."""

    text: str
    products: list[dict[str, Any]] = field(default_factory=list)
    suggested_page: str | None = None
    suggested_page_label: str | None = None
    cart_action_product_id: int | None = None


class SmartShoppingAssistant:
    """Catalogue-grounded local Python shopping assistant."""

    @staticmethod
    def is_llm_configured() -> bool:
        return bool(os.getenv("OPENAI_API_KEY"))

    def reply(
        self,
        query: str,
        user: dict[str, Any] | None,
        products_df: pd.DataFrame,
        recommendations: list[dict[str, Any]],
        cart_df: pd.DataFrame,
        basket_engine: Any = None,
        context_products: list[dict[str, Any]] | None = None,
        selected_product: dict[str, Any] | None = None,
    ) -> AssistantResponse:
        """Analyze a user message and return strictly catalogue-grounded results and actions."""
        q = query.strip()
        q_low = q.lower()
        user_name = (user or {}).get("name", "there").split(" ")[0]

        if not q_low:
            return AssistantResponse(
                text=f"Hi {user_name}! Ask me to search products, compare brands, suggest items under a budget, or recommend cart pairings."
            )

        # 0A. Inspect live shopping cart ("What is in my cart?")
        if any(
            p in q_low
            for p in [
                "what is in my cart",
                "whats in my cart",
                "what's in my cart",
                "show my cart",
                "view my cart",
                "cart details",
                "check my cart",
                "items in my cart",
            ]
        ):
            if user is None:
                return AssistantResponse(
                    text="Please log in to view and manage your saved shopping cart.",
                    suggested_page="login",
                    suggested_page_label="Go to Login",
                )
            if cart_df.empty:
                return AssistantResponse(
                    text="Your shopping cart is currently empty. Ask me to find a product or browse the catalogue to add items!",
                    suggested_page="products",
                    suggested_page_label="Browse Catalogue",
                )
            lines = [f"Here is what's currently in your cart ({int(cart_df['quantity'].sum())} item(s)):\n"]
            for _, row in cart_df.iterrows():
                lines.append(
                    f"- **{int(row['quantity'])} × {row['name']}** ({row['brand']}) — {self._format_inr(float(row['line_total']))}"
                )
            subtotal = float(cart_df["line_total"].sum())
            lines.append(f"\n**Cart Subtotal:** {self._format_inr(subtotal)}")
            return AssistantResponse(
                text="\n".join(lines),
                suggested_page="cart",
                suggested_page_label="Open Cart & Checkout",
            )

        # 0B. Add product to cart using explicit name or conversational context
        if any(
            p in q_low
            for p in [
                "add this",
                "add it",
                "add to cart",
                "add to my cart",
                "add the first",
                "add the second",
                "put this in my cart",
            ]
        ):
            target_item: dict[str, Any] | None = None
            named_pid = self._find_best_product_id(q_low, products_df)
            if named_pid is not None:
                row = products_df[products_df["id"] == named_pid].iloc[0].to_dict()
                row["product_id"] = int(row["id"])
                target_item = row
            elif context_products:
                idx = 1 if ("second" in q_low and len(context_products) > 1) else 0
                target_item = context_products[idx]
            elif selected_product is not None:
                target_item = dict(selected_product)
                target_item["product_id"] = int(target_item.get("product_id", target_item["id"]))

            if target_item is None:
                return AssistantResponse(
                    text="Tell me which product you'd like to add (for example, *\"Show me watches\"* first, or name the product directly)."
                )
            if user is None:
                return AssistantResponse(
                    text=f"Please log in to add **{target_item['name']}** to your shopping cart.",
                    products=[target_item],
                    suggested_page="login",
                    suggested_page_label="Sign In",
                )
            pid = int(target_item.get("product_id", target_item["id"]))
            return AssistantResponse(
                text=f"Added **{target_item['name']}** ({self._format_inr(float(target_item['price']))}) to your cart!",
                products=[target_item],
                suggested_page="cart",
                suggested_page_label="View Cart",
                cart_action_product_id=pid,
            )

        # 1. Shopping FAQs
        if any(p in q_low for p in ["delivery fee", "shipping", "upi", "payment", "cod", "cash on delivery", "return"]):
            return AssistantResponse(
                text=(
                    "**Shopping & Checkout Info:**\n"
                    "- **Delivery:** Free delivery on orders ₹499 and above (₹40 standard delivery fee below ₹499).\n"
                    "- **Payment Options:** Simulated UPI sandbox (Google Pay, PhonePe, Paytm), Card sandbox, and Demo Cash on Delivery.\n"
                    "- **Wishlist:** Save any product with the heart icon and move items to your cart anytime."
                ),
                suggested_page="cart" if not cart_df.empty else "products",
                suggested_page_label="Go to Cart" if not cart_df.empty else "Browse Products",
            )

        # 2. Product Comparison intent
        if any(p in q_low for p in ["compare", "vs", "versus", "difference between"]):
            matched_items = self._find_comparison_candidates(q_low, products_df)
            if len(matched_items) >= 2:
                rows = [
                    "| Product | Brand | Category | Subcategory | Price |",
                    "| :--- | :--- | :--- | :--- | :---: |",
                ]
                for it in matched_items[:3]:
                    rows.append(
                        f"| {it['name']} | {it['brand']} | {it['category']} | {it['subcategory']} | {self._format_inr(float(it['price']))} |"
                    )
                return AssistantResponse(
                    text="Here is a side-by-side comparison from our catalogue:\n\n" + "\n".join(rows),
                    products=matched_items[:3],
                )

        # 3. Personalised recommendations ("Suggest something for me", "Why did you recommend...")
        if any(
            phrase in q_low
            for phrase in [
                "why",
                "explain",
                "recommended",
                "for me",
                "suggest something for me",
                "personal",
            ]
        ):
            if not recommendations:
                return AssistantResponse(
                    text="Sign in and browse a few items or select your preferred categories so I can tailor recommendations for you.",
                    suggested_page="products",
                    suggested_page_label="Browse Catalogue",
                )
            top_picks = recommendations[:3]
            lines = [f"Here are your top personalised picks, {user_name}:\n"]
            for idx, item in enumerate(top_picks, start=1):
                price_txt = self._format_inr(float(item["price"]))
                reason_txt = item.get("reason") or f"Matches your interest in {item['category']}"
                lines.append(f"{idx}. **{item['name']}** ({item['brand']} · {price_txt}) — *{reason_txt}*")
            return AssistantResponse(
                text="\n".join(lines),
                products=top_picks,
                suggested_page="home" if user else "products",
                suggested_page_label="Go to Home" if user else "Browse Catalogue",
            )

        # 4. Basket completion ("Suggest something with bread", "What goes with my cart")
        if any(
            phrase in q_low
            for phrase in [
                "complete",
                "goes with",
                "go well",
                "pair with",
                "something with",
                "with bread",
                "together",
                "my cart",
            ]
        ):
            cart_ids = (
                cart_df["product_id"].astype(int).tolist()
                if not cart_df.empty
                else []
            )
            if basket_engine is not None and cart_ids:
                comps = basket_engine.recommend_for_cart(cart_ids, top_n=4)
                if comps:
                    return AssistantResponse(
                        text="Customers who bought items in your cart also frequently added:",
                        products=comps,
                        suggested_page="cart",
                        suggested_page_label="Open Shopping Cart",
                    )
            matched_pid = self._find_best_product_id(q_low, products_df)
            if basket_engine is not None and matched_pid is not None:
                comps = basket_engine.frequently_bought_together(matched_pid, top_n=4)
                anchor_name = products_df.loc[products_df["id"] == matched_pid, "name"].iloc[0]
                if comps:
                    return AssistantResponse(
                        text=f"Shoppers who buy **{anchor_name}** frequently pair it with:",
                        products=comps,
                    )
            if cart_df.empty:
                return AssistantResponse(
                    text="Your cart is currently empty. Add a product first and I can suggest items that pair well with it!",
                    suggested_page="products",
                    suggested_page_label="Browse Products",
                )

        # 5. Navigation intent
        if any(w in q_low for w in ["where", "how do i", "navigate", "open ", "go to", "take me"]):
            for keywords, page_key, label in PAGE_NAVIGATION_HINTS:
                if any(kw in q_low for kw in keywords):
                    return AssistantResponse(
                        text=f"Use the button below to **{label}**.",
                        suggested_page=page_key,
                        suggested_page_label=label,
                    )

        # 6. Greeting / Help
        if q_low in {"hi", "hello", "hey", "help", "what can you do"} or "help me" in q_low:
            return AssistantResponse(
                text=(
                    f"Hi {user_name}! I'm **IntelliShop Assistant**. Try asking:\n"
                    "- *\"Suggest a smartwatch under ₹3,000\"*\n"
                    "- *\"Show me popular boAt earphones\"*\n"
                    "- *\"Find good shoes for everyday use\"*\n"
                    "- *\"Compare boAt and Sony earphones\"*\n"
                    "- *\"Which products go well with this item in my cart?\"*"
                )
            )

        # 7. Brand + Category + Keyword + Price search
        max_price = self._extract_max_price(q_low)
        matched_category = self._extract_category(q_low)
        matched_brand = self._extract_brand(q_low, products_df)
        results = self._search_products(
            products_df, q_low, matched_category, matched_brand, max_price
        )

        if results:
            parts = []
            if matched_brand:
                parts.append(f"from **{matched_brand}**")
            if matched_category:
                parts.append(f"in **{matched_category}**")
            if max_price is not None:
                parts.append(f"under **{self._format_inr(max_price)}**")
            qual = " ".join(parts)
            return AssistantResponse(
                text=f"I found {len(results)} matching product(s) {qual}:".strip(),
                products=results,
                suggested_page="products",
                suggested_page_label="View All in Catalogue",
            )

        # 8. Grounded fallback
        fallback = recommendations[:3] if recommendations else products_df.head(3).to_dict(orient="records")
        for it in fallback:
            it["product_id"] = int(it.get("product_id", it.get("id")))
        return AssistantResponse(
            text="I couldn't find an exact match for that query in our catalogue, but you might like these options:",
            products=fallback,
            suggested_page="products",
            suggested_page_label="Browse Full Catalogue",
        )

    @staticmethod
    def _format_inr(amount: float) -> str:
        n = int(round(amount))
        s = str(abs(n))
        if len(s) > 3:
            last3 = s[-3:]
            rest = s[:-3]
            groups = []
            while len(rest) > 2:
                groups.append(rest[-2:])
                rest = rest[:-2]
            if rest:
                groups.append(rest)
            formatted = ",".join(reversed(groups)) + "," + last3
        else:
            formatted = s
        return f"₹{formatted}"

    @staticmethod
    def _extract_max_price(q_low: str) -> float | None:
        match = re.search(
            r"(?:under|below|less than|within|max|<=?)\s*(?:₹|rs\.?|inr|\$)?\s*(\d[\d,]*(?:\.\d+)?)",
            q_low,
        )
        if match:
            return float(match.group(1).replace(",", ""))
        return None

    @staticmethod
    def _extract_category(q_low: str) -> str | None:
        for alias, canonical in CATEGORY_ALIASES.items():
            if re.search(rf"\b{re.escape(alias)}\b", q_low):
                return canonical
        return None

    @staticmethod
    def _extract_brand(q_low: str, products_df: pd.DataFrame) -> str | None:
        if products_df.empty:
            return None
        brands = sorted(
            {str(b) for b in products_df["brand"].dropna().unique()},
            key=len,
            reverse=True,
        )
        for brand in brands:
            b_low = brand.lower().replace("'", "")
            q_clean = q_low.replace("'", "")
            if re.search(rf"\b{re.escape(b_low)}\b", q_clean):
                return brand
        return None

    @staticmethod
    def _find_comparison_candidates(q_low: str, products_df: pd.DataFrame) -> list[dict[str, Any]]:
        if products_df.empty:
            return []
        brands = [
            str(b) for b in products_df["brand"].dropna().unique()
            if re.search(rf"\b{re.escape(str(b).lower().replace(chr(39), ''))}\b", q_low.replace("'", ""))
        ]
        cat = SmartShoppingAssistant._extract_category(q_low)
        df = products_df.copy()
        if cat:
            df = df[df["category"] == cat]
        if brands:
            df = df[df["brand"].isin(brands)]
        if len(df) < 2 and cat:
            df = products_df[products_df["category"] == cat]
        items = df.head(3).to_dict(orient="records")
        for it in items:
            it["product_id"] = int(it["id"])
        return items

    @staticmethod
    def _find_best_product_id(q_low: str, products_df: pd.DataFrame) -> int | None:
        if products_df.empty:
            return None
        stop_words = {
            "a", "an", "and", "the", "to", "in", "of", "for", "with", "my", "this",
            "that", "it", "is", "on", "add", "put", "cart", "product", "item", "show",
            "first", "second", "please", "what", "goes", "suggest", "something",
        }
        tokens = {
            t for t in re.findall(r"[a-z0-9]+", q_low)
            if t not in stop_words and len(t) >= 2
        }
        if not tokens:
            return None
        best_pid: int | None = None
        best_overlap = 0
        for _, row in products_df.iterrows():
            name_tokens = {
                t for t in re.findall(r"[a-z0-9]+", str(row["name"]).lower())
                if t not in stop_words and len(t) >= 2
            }
            overlap = len(tokens & name_tokens)
            if overlap > best_overlap:
                best_overlap = overlap
                best_pid = int(row["id"])
        return best_pid if best_overlap >= 1 else None

    @staticmethod
    def _search_products(
        products_df: pd.DataFrame,
        q_low: str,
        category: str | None,
        brand: str | None,
        max_price: float | None,
        limit: int = 4,
    ) -> list[dict[str, Any]]:
        if products_df.empty:
            return []

        df = products_df.copy()
        if brand:
            df = df[df["brand"].str.lower() == brand.lower()]
        if category:
            df = df[df["category"] == category]
        if max_price is not None:
            df = df[df["price"] <= max_price]
        if df.empty:
            return []

        stop_words = {
            "show", "me", "find", "suggest", "recommend", "buy", "want", "looking",
            "for", "under", "below", "less", "than", "with", "and", "the", "some",
            "good", "best", "cheap", "popular", "products", "product", "items",
            "item", "or", "everyday", "use", "within", "rs", "inr",
        }
        tokens = [
            t for t in re.findall(r"[a-z0-9]+", q_low)
            if t not in stop_words and not t.isdigit()
        ]

        scored: list[tuple[int, float, dict[str, Any]]] = []
        for _, row in df.iterrows():
            haystack = " ".join(
                [
                    str(row["name"]),
                    str(row["category"]),
                    str(row["subcategory"]),
                    str(row["brand"]),
                    str(row["features"]),
                    str(row["description"]),
                ]
            ).lower()
            hits = sum(1 for tok in tokens if tok in haystack)
            if hits > 0 or brand is not None or category is not None or max_price is not None:
                item = row.to_dict()
                item["product_id"] = int(row["id"])
                item["reason"] = f"Matched your search in {row['category']}."
                scored.append((hits, float(row.get("rating") or 0.0), item))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [item for _, _, item in scored[:limit]]

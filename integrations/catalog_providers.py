"""
Modular Product Catalogue Integration Layer for IntelliShop.

Supported Sources:
1. Amazon Creators API (official replacement for PA-API 5.0; requires OAuth/Creators credentials)
2. Flipkart Affiliate Product API (requires Fk-Affiliate-Id & Fk-Affiliate-Token headers)
3. User-Provided Authorised CSV/JSON Feed
4. Clearly Labelled Sample Demo Catalogue (active fallback when API credentials are absent)

Note: Myntra does not offer a public general-purpose product API.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class ProviderStatus:
    """Reports availability and credential status for an external catalogue API."""

    name: str
    configured: bool
    required_env_vars: list[str]
    notes: str


def get_catalog_provider_statuses() -> list[ProviderStatus]:
    """Inspect environment variables to check which official catalogue APIs are configured."""
    amazon_ok = all(
        bool(os.getenv(k))
        for k in ["AMAZON_CREATORS_CLIENT_ID", "AMAZON_CREATORS_CLIENT_SECRET", "AMAZON_PARTNER_TAG"]
    )
    flipkart_ok = all(
        bool(os.getenv(k))
        for k in ["FLIPKART_AFFILIATE_ID", "FLIPKART_AFFILIATE_TOKEN"]
    )
    return [
        ProviderStatus(
            name="Amazon Creators API",
            configured=amazon_ok,
            required_env_vars=[
                "AMAZON_CREATORS_CLIENT_ID",
                "AMAZON_CREATORS_CLIENT_SECRET",
                "AMAZON_PARTNER_TAG",
            ],
            notes="Official Amazon product feed integration (awaiting partner credentials)."
            if not amazon_ok
            else "Credentials detected; ready for Creators API sync.",
        ),
        ProviderStatus(
            name="Flipkart Affiliate Product API",
            configured=flipkart_ok,
            required_env_vars=["FLIPKART_AFFILIATE_ID", "FLIPKART_AFFILIATE_TOKEN"],
            notes="Official Flipkart Affiliate JSON feed integration (awaiting affiliate credentials)."
            if not flipkart_ok
            else "Credentials detected; ready for Flipkart feed sync.",
        ),
    ]


def load_authorised_csv_feed(csv_path: str | Path) -> pd.DataFrame:
    """
    Load and validate a user-provided authorised product feed CSV.
    Required columns: sku, name, brand, category, price, image_url.
    """
    df = pd.read_csv(csv_path)
    required = {"sku", "name", "brand", "category", "price", "image_url"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Authorised feed missing required columns: {sorted(missing)}")
    return normalize_authorised_feed_df(df, source_name="Authorised-CSV")


def normalize_authorised_feed_df(
    df: pd.DataFrame,
    source_name: str = "Authorised-Feed",
) -> pd.DataFrame:
    """Normalize an authorised CSV or API feed into IntelliShop's products table schema."""
    out = df.copy()
    if "subcategory" not in out.columns:
        out["subcategory"] = out["category"]
    if "description" not in out.columns:
        out["description"] = out["name"].astype(str) + " by " + out["brand"].astype(str)
    if "features" not in out.columns:
        out["features"] = (
            out["category"].astype(str)
            + " "
            + out["subcategory"].astype(str)
            + " "
            + out["brand"].astype(str)
            + " "
            + out["name"].astype(str)
        )
    if "model" not in out.columns:
        out["model"] = out["sku"]
    if "availability" not in out.columns:
        out["availability"] = "Authorised Partner Feed"
    out["is_synthetic"] = 0
    out["data_source"] = source_name
    return out


def fetch_flipkart_feed_preview() -> dict[str, Any]:
    """
    Modular hook for Flipkart Affiliate Directory API.
    Returns configuration error cleanly if credentials are not provided.
    """
    aff_id = os.getenv("FLIPKART_AFFILIATE_ID", "").strip()
    aff_token = os.getenv("FLIPKART_AFFILIATE_TOKEN", "").strip()
    if not aff_id or not aff_token:
        return {
            "ok": False,
            "reason": "Missing FLIPKART_AFFILIATE_ID or FLIPKART_AFFILIATE_TOKEN in .env.",
        }
    return {
        "ok": True,
        "endpoint": f"https://affiliate-api.flipkart.net/affiliate/api/{aff_id}.json",
    }


def fetch_flipkart_affiliate_products(
    feed_url: str,
    max_items: int = 30,
) -> pd.DataFrame:
    """
    Fetch authorised product records from an official Flipkart Affiliate JSON feed URL.
    Requires FLIPKART_AFFILIATE_ID and FLIPKART_AFFILIATE_TOKEN environment variables.
    """
    import requests

    aff_id = os.getenv("FLIPKART_AFFILIATE_ID", "").strip()
    aff_token = os.getenv("FLIPKART_AFFILIATE_TOKEN", "").strip()
    if not aff_id or not aff_token:
        raise ValueError("Missing FLIPKART_AFFILIATE_ID or FLIPKART_AFFILIATE_TOKEN in environment.")
    if not feed_url.startswith("https://affiliate-api.flipkart.net/"):
        raise ValueError("Feed URL must be an official https://affiliate-api.flipkart.net/ endpoint.")

    resp = requests.get(
        feed_url,
        headers={
            "Fk-Affiliate-Id": aff_id,
            "Fk-Affiliate-Token": aff_token,
            "Accept": "application/json",
        },
        timeout=15,
    )
    resp.raise_for_status()
    payload = resp.json()
    raw_items = payload.get("products") or payload.get("productInfoList") or []
    rows: list[dict[str, Any]] = []
    for item in raw_items[:max_items]:
        base = item.get("productBaseInfoV1") or item.get("productBaseInfo") or item
        pid = str(base.get("productId") or "").strip()
        title = str(base.get("title") or "").strip()
        if not pid or not title:
            continue
        price_obj = base.get("flipkartSpecialPrice") or base.get("flipkartSellingPrice") or base.get("maximumRetailPrice") or {}
        price_val = float(price_obj.get("amount") or 0.0)
        if price_val <= 0:
            continue
        img_urls = base.get("imageUrls") or {}
        img_url = str(img_urls.get("400x400") or img_urls.get("200x200") or next(iter(img_urls.values()), "")).strip()
        if not img_url:
            continue
        cat_path = str(base.get("categoryPath") or "Electronics").split(">")
        rows.append(
            {
                "sku": f"FK-{pid}",
                "name": title,
                "brand": str(base.get("productBrand") or "Flipkart Partner").strip(),
                "category": cat_path[0].strip() if cat_path else "Electronics",
                "subcategory": cat_path[-1].strip() if cat_path else "General",
                "price": price_val,
                "description": str(base.get("productDescription") or title).strip(),
                "image_url": img_url,
                "product_url": str(base.get("productUrl") or "").strip(),
                "availability": "In Stock" if base.get("inStock", True) else "Out of Stock",
            }
        )
    if not rows:
        return pd.DataFrame()
    return normalize_authorised_feed_df(pd.DataFrame(rows), source_name="Flipkart-Affiliate-API")

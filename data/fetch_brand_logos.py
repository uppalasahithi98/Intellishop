"""Fetch and verify brand logos from Wikimedia Commons for Featured Brands."""

from __future__ import annotations

import io
import time
from pathlib import Path

import requests
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent / "brand_logos"
HEADERS = {"User-Agent": "IntelliShopHackathon/2.0 (educational-use)"}

BRAND_COMMONS_CANDIDATES: dict[str, list[str]] = {
    "Amul": ["File:Amul Logo.png"],
    "Tata Sampann": ["File:Tata logo.svg"],
    "Haldiram's": ["File:Haldiram's Logo SVG.svg"],
    "Samsung": ["File:Samsung Logo.svg"],
    "Sony": ["File:Sony logo.svg"],
    "Apple": ["File:Apple logo black.svg"],
    "Nike": ["File:Logo NIKE.svg"],
    "Adidas": ["File:Adidas Logo.svg"],
    "Puma": ["File:Puma complete logo.svg"],
}


def brand_slug(brand_name: str) -> str:
    return brand_name.lower().replace("'", "").replace("&", "and").replace(" ", "_")


def fetch_brand_logos() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bad_file = OUT_DIR / "aashirvaad.png"
    if bad_file.exists():
        bad_file.unlink()
    for brand, titles in BRAND_COMMONS_CANDIDATES.items():
        dest = OUT_DIR / f"{brand_slug(brand)}.png"
        if dest.exists():
            print(f"CACHED {brand}: {dest.name}")
            continue
        saved = False
        for title in titles:
            time.sleep(1.2)
            resp = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "titles": title,
                    "prop": "imageinfo",
                    "iiprop": "url|mime",
                    "iiurlwidth": "260",
                    "format": "json",
                },
                headers=HEADERS,
                timeout=12,
            )
            if resp.status_code != 200 or "json" not in resp.headers.get("content-type", ""):
                continue
            pages = resp.json().get("query", {}).get("pages", {})
            for pdata in pages.values():
                ii = pdata.get("imageinfo")
                if not ii:
                    continue
                url = ii[0].get("thumburl") or ii[0].get("url")
                if not url:
                    continue
                img_resp = requests.get(url, headers=HEADERS, timeout=15)
                if img_resp.status_code != 200:
                    continue
                try:
                    im = Image.open(io.BytesIO(img_resp.content)).convert("RGBA")
                except Exception:
                    continue
                dest = OUT_DIR / f"{brand_slug(brand)}.png"
                im.save(dest, format="PNG")
                print(f"SAVED {brand}: {dest.name} {im.size} <- {url}")
                saved = True
                break
            if saved:
                break
        if not saved:
            print(f"NO_COMMONS_LOGO {brand}")


if __name__ == "__main__":
    fetch_brand_logos()

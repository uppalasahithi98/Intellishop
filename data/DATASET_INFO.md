# IntelliShop Dataset, Brand & API Transparency Documentation

This document details all data sources, product catalogues, image sources, and API integrations in IntelliShop.

---

## 1. Product & Interaction Datasets

| Component | Name | Real or Synthetic? | Scope | Licence / Terms |
| :--- | :--- | :--- | :--- | :--- |
| **Bundled Catalogue (`data/products.csv`)** | IntelliShop 102-Item Multi-Category Sample Catalogue | **Synthetic Demo Data** | 32 Grocery items + 70 across Electronics, Fashion, Footwear, Home & Kitchen, Accessories, Beauty & Wellness, Toys & Stationery, Pet Supplies, Sports & Fitness, and Puja Store | Created for this demo project |
| **Bundled Interactions (`data/interactions.csv`)** | IntelliShop Synthetic Interaction & Basket Log | **Synthetic Demo Data** | Chronological views, cart adds, and multi-item baskets (e.g., Bread + Butter + Jam; Atta + Masalas + Ghee) | Created for this demo project |
| **Grocery Benchmark Reference** | Instacart Market Basket Analysis | Public Reference Dataset (External) | Grocery taxonomy & basket completion inspiration | Academic/hackathon use via [Kaggle](https://www.kaggle.com/datasets/yasserh/instacart-online-grocery-basket-analysis-dataset) |
| **Retail Extension Reference** | Online Retail II | Public Reference Dataset (External) | Multi-item order structure & evaluation design | **CC BY 4.0** via [UCI ML Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) |

### Explicit Honesty & Non-Fabrication Guarantees
- All bundled product records are **clearly labelled Sample Demo Catalogue entries** with estimated Indian Rupee (`₹`) prices.
- **No fabricated ratings, reviews, discounts, or live stock counts:** `rating`, `review_count`, `original_price`, `discount_pct`, and `stock` remain `None` (not shown on cards) unless provided by a verified retailer API or authorised dataset.
- Brand names (`Amul`, `boAt`, `Titan`, `Levi's`, etc.) are used solely to structure demo category/brand filtering and are **not** claimed to be officially sourced from Amazon India, Flipkart, or Myntra APIs.

---

## 2. Official API & Payment Integrations (Modular Adapters)

- **Catalog Adapters (`integrations/catalog_providers.py`):**
  - **Amazon Creators API** — awaiting `AMAZON_CREATORS_CLIENT_ID`, `AMAZON_CREATORS_CLIENT_SECRET`, `AMAZON_PARTNER_TAG` in `.env`.
  - **Flipkart Affiliate Product API** — awaiting `FLIPKART_AFFILIATE_ID`, `FLIPKART_AFFILIATE_TOKEN` in `.env`.
  - **Authorised CSV Feed Loader** — `load_authorised_csv_feed(...)` ready for partner-supplied product feeds.
  - **Note on Myntra:** Myntra does not provide a public general-purpose product API.
- **Payment Sandbox (`integrations/payment_gateway.py`):**
  - Supports simulated **UPI** (`Google Pay`, `PhonePe`, `Paytm`), **Credit/Debit Card**, and **Cash on Delivery** without collecting real UPI PINs or CVVs. Ready for live gateway keys (`RAZORPAY_KEY_ID`, `RAZORPAY_KEY_SECRET`).

---

## 3. Product Images

- **Source:** Openly licensed photographs fetched from **Wikimedia Commons** (`commons.wikimedia.org`) via [fetch_images.py](fetch_images.py).
- **Verification:** All 102 SKU JPEGs in `data/images/` are standardized (`<= 480px` RGB JPEG) and verified with `Pillow`.
- **Attribution Log:** Exact Wikimedia Commons source URLs and licence metadata are stored in `data/image_credits.csv`.
- **Disclaimer:** Images are openly licensed general product photographs and are **not** claimed to be official brand or retailer studio images.

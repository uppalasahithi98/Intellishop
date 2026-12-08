# 🛍️ IntelliShop – AI-Powered Personalised Shopping Platform (PS-06)

IntelliShop is an AI-powered, explainable e-commerce recommendation platform built for **AI Hackathon 2026 — Problem Statement PS-06 (Personalised Product Recommendation Engine, Retail & Supply Chain)**.

Unlike a traditional e-commerce site where every shopper sees the same storefront, IntelliShop dynamically adapts recommendations per shopper using **Content-Based Filtering**, **Collaborative Filtering**, **Hybrid Scoring**, **Cold-Start Handling**, **Category Diversity**, and **Association-Rule Basket Completion**—running 100% locally on a CPU laptop with zero paid APIs.

---

## 1. Key Features & Pages

1. **Storefront Landing Page (`app.py`)**: Instamart-inspired compact white header (logo, delivery location selector, search with suggestions, single Login button), image-based category tiles, Popular Brands strip, and Featured Products in INR (`₹`).
2. **Authentication (`pages/login.py`, `pages/signup.py`)**: Local SQLite accounts with salted **bcrypt** password hashing (Create Account link inside Login).
3. **User Onboarding (`pages/onboarding.py`)**: Editable profile (name, age, optional gender, occupation) and multi-category shopping cards across 11 categories (`Grocery`, `Electronics`, `Fashion`, `Footwear`, `Home & Kitchen`, `Accessories`, `Beauty & Wellness`, `Toys & Stationery`, `Pet Supplies`, `Sports & Fitness`, `Puja Store`). Onboarding preferences, recent searches, submitted product reviews, and bounded contextual profile signals all personalise recommendations.
4. **Personalised Homepage (`pages/home.py`)**: *Recommended For You*, *Shop by Category*, *Trending Products*, *Featured Brands*, *Based on Your Recent Searches*, *Inspired by Products You Reviewed*, *Recently Viewed*, *Best Sellers*, *Frequently Bought Together*, and *Special Value Picks* — with customer-friendly explanations and zero internal ML jargon.
5. **Product Catalogue & Wishlist (`pages/products.py`, `pages/wishlist.py`)**: Search by name/brand/category/subcategory, subcategory & brand filters, INR price slider, sorting, and Wishlist save/move-to-cart.
6. **Product Details & Customer Reviews (`pages/product_details.py`)**: Verified product image (`object-fit: contain`), model, brand, availability, INR pricing, size selector (for Fashion/Footwear), quantity selector, Add to Cart, Buy Now, Wishlist toggle, Product Features & Specifications, genuine 1–5★ Customer Reviews (which dynamically update product ratings & ML signals), *Similar Products*, and *Frequently Bought Together*.
7. **Shopping Cart, Buy Now & UPI Sandbox (`pages/cart.py`, `pages/checkout.py`, `integrations/payment_gateway.py`)**: INR totals, free-delivery threshold (`₹499`), delivery address, simulated UPI (`Google Pay` / `PhonePe` / `Paytm`) / Card / COD checkout sandbox, and *Frequently Bought Together* (`mlxtend` Apriori).
8. **Floating IntelliShop Assistant (`pages/floating_assistant.py`, `pages/chatbot.py`, `chatbot/assistant.py`)**: Fixed bottom-right circular assistant launcher opening a catalogue-grounded chat panel supporting search, brand queries, product comparisons, cart pairings, and FAQs.
9. **Admin Dashboard & Benchmarks (`pages/admin.py`, `evaluation/metrics.py`)**: Plotly analytics (including Popular Brands & Category Distribution), live chronological train/test evaluation benchmarks, Cold-Start latency check, API integration status, and *Add New Demo Product*.

---

## 2. Family Demo Personas

| Persona | Account Email | Primary Interests | What It Demonstrates |
| :--- | :--- | :--- | :--- |
| **Maya (Mother)** | `mother@intellishop.demo` | Grocery, Home & Kitchen | Primary PS-06 grocery & kitchen personalisation |
| **Raj (Father)** | `father@intellishop.demo` | Electronics, Accessories | Multi-category tech & peripherals |
| **Aarav (Eng. Student)** | `student@intellishop.demo` | Accessories, Fashion, Footwear | Watches, hoodies, sneakers, laptop bags |
| **Riya (Younger Student)** | `younger@intellishop.demo` | Electronics, Footwear | Earbuds & athletic sneakers |
| **Kiran (New User)** | `newuser@intellishop.demo` | Grocery, Electronics | **Cold-Start** (0 interaction history) |
| **Admin** | `admin@intellishop.demo` | All Categories | Analytics, metrics, & new-product addition |

---

## 3. Technology Stack

- **Python 3.13** — Core application, ML models, evaluation, and rule-based assistant.
- **Streamlit** — Interactive multipage web UI with custom CSS.
- **SQLite (`sqlite3`)** — Zero-setup local relational database (`database/intellishop.db`).
- **bcrypt** — Secure salted password hashing.
- **Pandas & NumPy** — Data cleaning, deduplication, and matrix computations.
- **Scikit-learn** — `TfidfVectorizer`, `cosine_similarity`, and `NearestNeighbors`.
- **mlxtend** — Apriori frequent itemsets and association rules for Basket Completion.
- **Plotly** — Interactive Admin Dashboard charts.
- **pytest** — Automated end-to-end test suite.

---

## 4. Dataset Transparency, Sources & Licences

- **Honesty & Transparency:** The bundled `data/products.csv` (**102 products**: 32 Grocery + 70 across Electronics, Fashion, Footwear, Home & Kitchen, Accessories, Beauty & Wellness, Toys & Stationery, Pet Supplies, Sports & Fitness, and Puja Store) and `data/interactions.csv` are **synthetic hackathon datasets** generated deterministically by `data/prepare_data.py` and cleaned with Pandas. Prices are realistic Indian Rupee (₹) estimates, and product ratings remain blank until customers submit real reviews. See [data/DATASET_INFO.md](data/DATASET_INFO.md) for full details and [data/image_credits.csv](data/image_credits.csv) for Wikimedia Commons image attributions.
- **Public Reference Datasets & Licences:**
  - **Instacart Market Basket Analysis** (primary grocery inspiration): [https://www.kaggle.com/datasets/yasserh/instacart-online-grocery-basket-analysis-dataset](https://www.kaggle.com/datasets/yasserh/instacart-online-grocery-basket-analysis-dataset) — Non-commercial academic/hackathon use per Instacart/Kaggle Terms.
  - **Online Retail II (UCI Machine Learning Repository)**: [https://archive.ics.uci.edu/dataset/502/online+retail+ii](https://archive.ics.uci.edu/dataset/502/online+retail+ii) — Licensed under **CC BY 4.0**.

---

## 5. Measured Evaluation Results (Chronological Train/Test Split)

Measured locally on CPU across **22 evaluated users** (`796` train events, `135` held-out test events, 102 products, zero future leakage):

| Model | Precision@10 | Recall@10 | NDCG@10 | Catalogue Coverage (%) | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Popularity Baseline** | 0.0682 | 0.1917 | 0.1332 | 19.61% | 0.02 ms |
| **Content-Based** | 0.0636 | 0.1977 | 0.1684 | 67.65% | 40.88 ms |
| **Collaborative Filtering** | 0.1091 | 0.3114 | 0.2485 | 52.94% | 5.55 ms |
| **Hybrid (Diverse)** | 0.0682 | 0.2061 | 0.1723 | 65.69% | 104.74 ms |

All recommendation approaches run well under the **200 ms** local latency target. See [docs/architecture.md](docs/architecture.md) for the Mermaid architecture diagram and incremental update design.

---

## 6. Setup & Run Instructions

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Regenerate & seed cleaned CSVs and SQLite database
python -m data.prepare_data

# 4. Run automated tests
pytest -v

# 5. Launch IntelliShop
streamlit run app.py
```

---

## 7. Project Structure

```text
Intellishop/
├── app.py                        # Welcome page & main Streamlit router
├── requirements.txt              # Python dependencies
├── README.md                     # Project overview & setup guide
├── .env.example                  # Sample environment variables
├── .streamlit/config.toml        # Clean theme & custom sidebar routing
├── pages/
│   ├── ui_components.py          # Shared styling, cards & incremental sync helpers
│   ├── login.py                  # Login & demo persona switcher
│   ├── signup.py                 # Account registration
│   ├── onboarding.py             # Profile & multi-category interest selection
│   ├── home.py                   # Personalised homepage
│   ├── products.py               # Searchable/filterable catalogue
│   ├── product_details.py        # Product view, similar items & FBT
│   ├── cart.py                   # Cart, checkout & mlxtend basket completion
│   ├── chatbot.py                # Smart Shopping Assistant UI
│   └── admin.py                  # Admin analytics, evaluation & cold-start demo
├── recommendation/
│   ├── content_based.py          # TF-IDF + Cosine Similarity
│   ├── collaborative.py          # User-Item matrix + NearestNeighbors + incremental update
│   ├── hybrid.py                 # Weighted blend, cold-start, diversity, explanations
│   └── basket_completion.py      # mlxtend Apriori association rules
├── database/
│   └── db.py                     # SQLite schema, bcrypt auth, CRUD & engine state
├── data/
│   ├── prepare_data.py           # Pandas cleaning & synthetic dataset seeder
│   ├── products.csv              # Cleaned 102-item catalogue
│   └── interactions.csv          # Chronological synthetic interaction log
├── evaluation/
│   └── metrics.py                # Precision@10, Recall@10, NDCG@10, Coverage, Latency
├── chatbot/
│   └── assistant.py              # Local rule-driven shopping assistant
├── tests/
│   └── test_intellishop.py       # End-to-end pytest suite (9 test cases)
└── docs/
    └── architecture.md           # Architecture Mermaid diagram & incremental updates
```

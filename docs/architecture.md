# IntelliShop Architecture & Technical Design

## 1. System Architecture Diagram

```mermaid
flowchart TD
    U[Shopper / Mentor Browser] --> UI[Streamlit Storefront UI<br/>app.py & pages/*]
    UI --> AUTH[Bcrypt Auth & Onboarding<br/>login.py / signup.py / onboarding.py]
    UI --> DB[(SQLite Database<br/>database/intellishop.db)]
    UI --> REC[Hybrid Recommender<br/>recommendation/hybrid.py]
    UI --> BSK[Basket Completion Engine<br/>recommendation/basket_completion.py]
    UI --> BOT[Floating IntelliShop Assistant<br/>pages/floating_assistant.py & chatbot/assistant.py]
    UI --> INT[Modular Integrations<br/>integrations/catalog_providers.py & payment_gateway.py]
    UI --> ADM[Admin & Mentor Analytics<br/>pages/admin.py & evaluation/metrics.py]

    REC --> CB[Content-Based Filtering<br/>Vectorized TF-IDF + Cosine Similarity]
    REC --> CF[Collaborative Filtering<br/>User-Item Matrix + NearestNeighbors]
    BSK --> MLX[mlxtend Apriori<br/>Association Rules]
    DB --> DATA[Data & Media Pipeline<br/>data/prepare_data.py & fetch_images.py]
```

## 2. Recommendation Pipeline & Scoring

1. **Content-Based Filtering (`recommendation/content_based.py`)**
   - Vectorizes `category`, `subcategory`, `brand`, `name`, `features`, and `description` via `TfidfVectorizer`.
   - Accumulates a vectorized user profile combining onboarding preferences, **recent search queries** (`search_history`), **wishlist items**, **product reviews** (`>=4★ -> +4.0`, `3★ -> +1.5`, `<3★ -> -1.5` dampening similar items), and weighted interaction history (`view=1.0`, `like=2.0`, `cart_add=3.0`, `purchase=5.0`).
   - Adds a light, bounded contextual profile tie-breaker (`profile_bonus <= 0.12`) derived from customer `age` and optional `gender` without overriding explicit shopping preferences or history.

2. **Collaborative Filtering (`recommendation/collaborative.py`)**
   - Constructs a non-negative User-Item engagement matrix (`max(0.0, sum(weights))`) and finds behaviourally similar users via `NearestNeighbors(metric="cosine")`.
   - Computes global and category popularity for cold-start fallback and evaluation baseline comparison.

3. **Hybrid Scoring, Cold-Start & Diversity (`recommendation/hybrid.py`)**
   - **Warm Users:** `Hybrid Score = (eff_content_w * Content Score) + (eff_collab_w * Collaborative Score)` (default `0.50 / 0.50` scaled by collaborative confidence, adjustable in Admin Demo Testing).
   - **New Users (Cold-Start):** Shifts to `0.70 * Content(Onboarding + Searches) + 0.30 * Category Popularity`.
   - **New Products (Cold-Start):** Ranked via TF-IDF content similarity so zero-interaction new items can be discovered immediately.
   - **Category Diversity:** Re-ranks candidates with `max_per_category = 4` so feeds span multiple relevant categories.
   - **Explainability:** Each recommendation carries a truthful explanation tied directly to its dominant score component (kept friendly on customer pages; full score math shown in Admin).

4. **Basket Completion (`recommendation/basket_completion.py`)**
   - Uses `mlxtend` Apriori + `association_rules` over completed order baskets (`order_id`) to power *Frequently Bought Together* on Homepage, Product Details, Cart, and Assistant.

## 3. Interaction Updates vs. Model Retraining

- **Incremental Interaction Updates (No Full Retrain):** Views, wishlist toggles, searches, cart adds, and orders persist to SQLite and update only the active user's interaction row in memory via `CollaborativeRecommender.incremental_update(...)` in $O(1)$, while `ContentBasedRecommender` scores against the existing TF-IDF matrix using the user's updated history/search vector.
- **Catalog Model Retraining:** Only triggered when products are added or updated (`engine_state.catalog_dirty = '1'`), avoiding unnecessary TF-IDF refitting on every click.

"""
SQLite Database Layer for IntelliShop.

Why SQLite?
- SQLite is a lightweight, file-based relational database built into Python.
- It requires zero external server setup and runs smoothly on any laptop.
- It persists users, hashed passwords, preferences, products, views, cart items,
  and purchase history safely on disk.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import bcrypt
import pandas as pd

DEFAULT_DB_PATH = Path(
    os.getenv("INTELLISHOP_DB_PATH", Path(__file__).resolve().parent / "intellishop.db")
)

INTERACTION_WEIGHTS: dict[str, float] = {
    "view": 1.0,
    "like": 2.0,
    "cart_add": 3.0,
    "review": 3.5,
    "purchase": 5.0,
}


def _utc_now() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with foreign keys enabled and row factory set."""
    override_db = os.getenv("INTELLISHOP_ACTIVE_DB_OVERRIDE", "").strip()
    db_file = Path(override_db) if (override_db and Path(db_path) == DEFAULT_DB_PATH) else Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_file), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create all required tables and indexes if they do not already exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'customer',
                age INTEGER,
                gender TEXT,
                occupation TEXT,
                onboarding_completed INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_preferences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                interest_tag TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sku TEXT UNIQUE NOT NULL,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                subcategory TEXT NOT NULL,
                brand TEXT NOT NULL,
                model TEXT DEFAULT '',
                price REAL NOT NULL,
                original_price REAL,
                discount_pct INTEGER,
                description TEXT NOT NULL,
                features TEXT NOT NULL,
                image_url TEXT NOT NULL,
                product_url TEXT DEFAULT '',
                availability TEXT DEFAULT 'Sample Demo Item',
                is_synthetic INTEGER NOT NULL DEFAULT 0,
                data_source TEXT NOT NULL DEFAULT 'Synthetic-Sample',
                stock INTEGER DEFAULT 50,
                rating REAL,
                review_count INTEGER,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS interactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                product_id INTEGER NOT NULL,
                interaction_type TEXT NOT NULL,
                rating REAL,
                weight REAL NOT NULL DEFAULT 1.0,
                order_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS cart_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                product_id INTEGER NOT NULL,
                quantity INTEGER NOT NULL DEFAULT 1,
                selected_size TEXT DEFAULT '',
                added_at TEXT NOT NULL,
                UNIQUE (user_id, product_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS wishlist_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                product_id INTEGER NOT NULL,
                added_at TEXT NOT NULL,
                UNIQUE (user_id, product_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS orders (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                total_amount REAL NOT NULL,
                delivery_fee REAL NOT NULL DEFAULT 0.0,
                delivery_address TEXT DEFAULT '',
                payment_method TEXT DEFAULT 'Sandbox',
                payment_status TEXT DEFAULT 'SANDBOX_SIMULATED',
                transaction_ref TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS order_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_id TEXT NOT NULL,
                product_id INTEGER NOT NULL,
                quantity INTEGER NOT NULL,
                unit_price REAL NOT NULL,
                selected_size TEXT DEFAULT '',
                FOREIGN KEY (order_id) REFERENCES orders(id) ON DELETE CASCADE,
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS engine_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS search_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                query TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS product_reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                product_id INTEGER NOT NULL,
                rating REAL NOT NULL,
                review_text TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                UNIQUE (user_id, product_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (product_id) REFERENCES products(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS user_sessions (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                remember_me INTEGER NOT NULL DEFAULT 0,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS saved_device_profiles (
                token_hash TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                expires_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_interactions_user ON interactions(user_id);
            CREATE INDEX IF NOT EXISTS idx_interactions_product ON interactions(product_id);
            CREATE INDEX IF NOT EXISTS idx_interactions_type ON interactions(interaction_type);
            CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
            CREATE INDEX IF NOT EXISTS idx_preferences_user ON user_preferences(user_id);
            CREATE INDEX IF NOT EXISTS idx_search_user ON search_history(user_id);
            CREATE INDEX IF NOT EXISTS idx_reviews_product ON product_reviews(product_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_user ON user_sessions(user_id);
            CREATE INDEX IF NOT EXISTS idx_saved_profiles_user ON saved_device_profiles(user_id);
            """
        )
        # Safe additive column migrations for existing databases
        prod_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(products)").fetchall()
        }
        for col_name, col_def in [
            ("model", "TEXT DEFAULT ''"),
            ("original_price", "REAL"),
            ("discount_pct", "INTEGER"),
            ("product_url", "TEXT DEFAULT ''"),
            ("availability", "TEXT DEFAULT 'Sample Demo Item'"),
            ("review_count", "INTEGER"),
        ]:
            if col_name not in prod_cols:
                conn.execute(f"ALTER TABLE products ADD COLUMN {col_name} {col_def}")

        order_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(orders)").fetchall()
        }
        for col_name, col_def in [
            ("delivery_fee", "REAL NOT NULL DEFAULT 0.0"),
            ("delivery_address", "TEXT DEFAULT ''"),
            ("payment_method", "TEXT DEFAULT 'Sandbox'"),
            ("payment_status", "TEXT DEFAULT 'SANDBOX_SIMULATED'"),
            ("transaction_ref", "TEXT DEFAULT ''"),
        ]:
            if col_name not in order_cols:
                conn.execute(f"ALTER TABLE orders ADD COLUMN {col_name} {col_def}")

        cart_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(cart_items)").fetchall()
        }
        if "selected_size" not in cart_cols:
            conn.execute("ALTER TABLE cart_items ADD COLUMN selected_size TEXT DEFAULT ''")

        oi_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(order_items)").fetchall()
        }
        if "selected_size" not in oi_cols:
            conn.execute("ALTER TABLE order_items ADD COLUMN selected_size TEXT DEFAULT ''")


# ---------------------------------------------------------------------------
# Password Hashing & User Authentication
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    """Hash a plain-text password securely using bcrypt with a random salt."""
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(password.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plain-text password against a stored bcrypt hash."""
    if not password or not password_hash:
        return False
    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


def create_user(
    name: str,
    email: str,
    password: str,
    role: str = "customer",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Create a new user account and return safe user metadata (never the hash)."""
    clean_email = email.strip().lower()
    clean_name = name.strip()
    if not clean_name or not clean_email or len(password) < 6:
        raise ValueError("Name, valid email, and a password of at least 6 characters are required.")

    password_hash = hash_password(password)
    created_at = _utc_now()

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE email = ?", (clean_email,)
        ).fetchone()
        if existing:
            raise ValueError("An account with this email already exists.")

        cursor = conn.execute(
            """
            INSERT INTO users (name, email, password_hash, role, onboarding_completed, created_at)
            VALUES (?, ?, ?, ?, 0, ?)
            """,
            (clean_name, clean_email, password_hash, role, created_at),
        )
        user_id = int(cursor.lastrowid)

    return get_user_by_id(user_id, db_path=db_path)  # type: ignore[return-value]


def authenticate_user(
    email: str,
    password: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Authenticate by email & password. Returns safe user dict or None."""
    clean_email = email.strip().lower()
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?", (clean_email,)
        ).fetchone()
        if row is None:
            return None
        if not verify_password(password, row["password_hash"]):
            return None
        return _safe_user_dict(row)


def _hash_session_token(raw_token: str) -> str:
    """Hash opaque session token before persisting in SQLite."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def create_user_session(
    user_id: int,
    remember_me: bool = False,
    ttl_days: int = 30,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> tuple[str, int]:
    """
    Create a hashed persistent or browser-session token for the user.
    Returns (raw_token, cookie_max_age_seconds), where max_age == 0 means session-only cookie.
    """
    raw_token = secrets.token_urlsafe(32)
    token_hash = _hash_session_token(raw_token)
    now = datetime.now(timezone.utc)
    if remember_me:
        expires_at = (now + timedelta(days=ttl_days)).isoformat(timespec="seconds")
        max_age = ttl_days * 86400
    else:
        expires_at = (now + timedelta(hours=12)).isoformat(timespec="seconds")
        max_age = 0

    with get_connection(db_path) as conn:
        conn.execute(
            "DELETE FROM user_sessions WHERE expires_at <= ?",
            (now.isoformat(timespec="seconds"),),
        )
        conn.execute(
            """
            INSERT INTO user_sessions (token_hash, user_id, remember_me, expires_at, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (token_hash, user_id, 1 if remember_me else 0, expires_at, now.isoformat(timespec="seconds")),
        )
    return raw_token, max_age


def get_user_by_session_token(
    raw_token: str | None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Restore a safe user dict from a valid, non-expired session token."""
    if not raw_token or not raw_token.strip():
        return None
    token_hash = _hash_session_token(raw_token.strip())
    now_iso = _utc_now()
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT u.*, s.remember_me, s.expires_at
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = ?
            """,
            (token_hash,),
        ).fetchone()
        if row is None:
            return None
        if str(row["expires_at"]) <= now_iso:
            conn.execute("DELETE FROM user_sessions WHERE token_hash = ?", (token_hash,))
            return None
        user = _safe_user_dict(row)
        user["remember_me"] = bool(row["remember_me"])
        return user


def revoke_session_token(
    raw_token: str | None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Invalidate a single session token on logout."""
    if not raw_token or not raw_token.strip():
        return
    token_hash = _hash_session_token(raw_token.strip())
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM user_sessions WHERE token_hash = ?", (token_hash,))


def revoke_all_user_sessions(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Invalidate every active session token belonging to a user."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM user_sessions WHERE user_id = ?", (user_id,))


def create_saved_device_profile(
    user_id: int,
    ttl_days: int = 90,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> str:
    """Create an opaque hashed quick-login token for a saved account on this browser."""
    raw_token = secrets.token_urlsafe(32)
    token_hash = _hash_session_token(raw_token)
    now = datetime.now(timezone.utc)
    expires_at = (now + timedelta(days=ttl_days)).isoformat(timespec="seconds")
    with get_connection(db_path) as conn:
        conn.execute(
            "DELETE FROM saved_device_profiles WHERE expires_at <= ?",
            (now.isoformat(timespec="seconds"),),
        )
        conn.execute(
            """
            INSERT INTO saved_device_profiles (token_hash, user_id, expires_at, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (token_hash, user_id, expires_at, now.isoformat(timespec="seconds")),
        )
    return raw_token


def get_saved_profiles_from_tokens(
    raw_tokens: list[str],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Resolve valid saved device tokens into safe user metadata without passwords."""
    if not raw_tokens:
        return []
    now_iso = _utc_now()
    profiles: list[dict[str, Any]] = []
    seen_uids: set[int] = set()
    with get_connection(db_path) as conn:
        for tok in raw_tokens:
            clean = tok.strip()
            if not clean:
                continue
            token_hash = _hash_session_token(clean)
            row = conn.execute(
                """
                SELECT u.*, s.expires_at
                FROM saved_device_profiles s
                JOIN users u ON u.id = s.user_id
                WHERE s.token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if row is None:
                continue
            if str(row["expires_at"]) <= now_iso:
                conn.execute("DELETE FROM saved_device_profiles WHERE token_hash = ?", (token_hash,))
                continue
            uid = int(row["id"])
            if uid in seen_uids:
                continue
            seen_uids.add(uid)
            safe_u = _safe_user_dict(row)
            safe_u["saved_token"] = clean
            profiles.append(safe_u)
    return profiles


def authenticate_with_saved_profile(
    raw_token: str | None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Authenticate a user via their saved-device quick-login token."""
    if not raw_token or not raw_token.strip():
        return None
    matches = get_saved_profiles_from_tokens([raw_token], db_path=db_path)
    return matches[0] if matches else None


def revoke_saved_device_profile(
    raw_token: str | None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Forget a saved quick-login token from SQLite."""
    if not raw_token or not raw_token.strip():
        return
    token_hash = _hash_session_token(raw_token.strip())
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM saved_device_profiles WHERE token_hash = ?", (token_hash,))


def update_user_password(
    user_id: int,
    current_password: str,
    new_password: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> bool:
    """Verify current password and securely store the new bcrypt hash."""
    if len(new_password) < 6:
        raise ValueError("New password must be at least 6 characters long.")
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT password_hash FROM users WHERE id = ?", (user_id,)
        ).fetchone()
        if row is None or not verify_password(current_password, row["password_hash"]):
            return False
        new_hash = hash_password(new_password)
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (new_hash, user_id),
        )
    return True


def _safe_user_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Strip sensitive password_hash before returning user records to UI."""
    return {
        "id": row["id"],
        "name": row["name"],
        "email": row["email"],
        "role": row["role"],
        "age": row["age"],
        "gender": row["gender"],
        "occupation": row["occupation"],
        "onboarding_completed": bool(row["onboarding_completed"]),
        "created_at": row["created_at"],
    }


def get_user_by_id(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch safe user details by primary key ID."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return _safe_user_dict(row) if row else None


def get_user_by_email(
    email: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Fetch safe user details by email address."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email.strip().lower(),)
        ).fetchone()
        return _safe_user_dict(row) if row else None


def get_all_users_df(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return all users (excluding password hashes) as a Pandas DataFrame."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT id, name, email, role, age, gender, occupation,
                   onboarding_completed, created_at
            FROM users
            ORDER BY id ASC
            """,
            conn,
        )


# ---------------------------------------------------------------------------
# Onboarding & Preferences
# ---------------------------------------------------------------------------

def save_user_onboarding(
    user_id: int,
    name: str,
    age: int | None,
    gender: str | None,
    occupation: str,
    preferred_categories: list[str],
    interest_tags: list[str] | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Persist onboarding details and selected shopping categories in SQLite."""
    tags = interest_tags if interest_tags else preferred_categories
    clean_categories = list(dict.fromkeys([c.strip() for c in preferred_categories if c.strip()]))
    clean_tags = list(dict.fromkeys([t.strip() for t in tags if t.strip()]))

    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE users
            SET name = ?, age = ?, gender = ?, occupation = ?, onboarding_completed = 1
            WHERE id = ?
            """,
            (name.strip(), age, gender, occupation.strip(), user_id),
        )
        conn.execute("DELETE FROM user_preferences WHERE user_id = ?", (user_id,))
        for idx, category in enumerate(clean_categories):
            tag = clean_tags[idx] if idx < len(clean_tags) else category
            conn.execute(
                """
                INSERT INTO user_preferences (user_id, category, interest_tag)
                VALUES (?, ?, ?)
                """,
                (user_id, category, tag),
            )
        # Also store any extra interest tags beyond the category count
        for extra_tag in clean_tags[len(clean_categories):]:
            fallback_cat = clean_categories[0] if clean_categories else "Grocery"
            conn.execute(
                """
                INSERT INTO user_preferences (user_id, category, interest_tag)
                VALUES (?, ?, ?)
                """,
                (user_id, fallback_cat, extra_tag),
            )

    return get_user_by_id(user_id, db_path=db_path)  # type: ignore[return-value]


def get_user_preferences(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, list[str]]:
    """Return a dict with unique 'categories' and 'interest_tags' for a user."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT category, interest_tag FROM user_preferences WHERE user_id = ?",
            (user_id,),
        ).fetchall()
    categories = list(dict.fromkeys(r["category"] for r in rows))
    tags = list(dict.fromkeys(r["interest_tag"] for r in rows))
    return {"categories": categories, "interest_tags": tags}


# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------

def upsert_products_df(
    df: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Insert or update products from a cleaned Pandas DataFrame. Returns row count."""
    now = _utc_now()
    count = 0
    with get_connection(db_path) as conn:
        for _, row in df.iterrows():
            conn.execute(
                """
                INSERT INTO products (
                    sku, name, category, subcategory, brand, model, price,
                    original_price, discount_pct, description, features,
                    image_url, product_url, availability, is_synthetic,
                    data_source, stock, rating, review_count, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(sku) DO UPDATE SET
                    name = excluded.name,
                    category = excluded.category,
                    subcategory = excluded.subcategory,
                    brand = excluded.brand,
                    model = excluded.model,
                    price = excluded.price,
                    original_price = excluded.original_price,
                    discount_pct = excluded.discount_pct,
                    description = excluded.description,
                    features = excluded.features,
                    image_url = excluded.image_url,
                    product_url = excluded.product_url,
                    availability = excluded.availability,
                    is_synthetic = excluded.is_synthetic,
                    data_source = excluded.data_source,
                    stock = excluded.stock,
                    rating = excluded.rating,
                    review_count = excluded.review_count
                """,
                (
                    str(row["sku"]),
                    str(row["name"]),
                    str(row["category"]),
                    str(row.get("subcategory", row["category"])),
                    str(row["brand"]),
                    str(row.get("model", "")),
                    float(row["price"]),
                    float(row["original_price"]) if pd.notna(row.get("original_price")) else None,
                    int(row["discount_pct"]) if pd.notna(row.get("discount_pct")) else None,
                    str(row["description"]),
                    str(row["features"]),
                    str(row["image_url"]),
                    str(row.get("product_url", "")),
                    str(row.get("availability", "Sample Demo Item")),
                    int(row.get("is_synthetic", 1)),
                    str(row.get("data_source", "Sample Demo Catalogue")),
                    int(row["stock"]) if pd.notna(row.get("stock")) else None,
                    float(row["rating"]) if pd.notna(row.get("rating")) else None,
                    int(row["review_count"]) if pd.notna(row.get("review_count")) else None,
                    str(row.get("created_at", now)),
                ),
            )
            count += 1
    set_engine_state("catalog_dirty", "1", db_path=db_path)
    return count


def add_product(
    sku: str,
    name: str,
    category: str,
    subcategory: str,
    brand: str,
    price: float,
    description: str,
    features: str,
    image_url: str = "",
    model: str = "",
    original_price: float | None = None,
    discount_pct: int | None = None,
    product_url: str = "",
    availability: str = "Sample Demo Item",
    is_synthetic: int = 1,
    data_source: str = "Admin-Added Demo Item",
    stock: int | None = None,
    rating: float | None = None,
    review_count: int | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Insert a single new product (useful for demonstrating new-product cold-start)."""
    now = _utc_now()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO products (
                sku, name, category, subcategory, brand, model, price,
                original_price, discount_pct, description, features,
                image_url, product_url, availability, is_synthetic,
                data_source, stock, rating, review_count, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sku.strip(),
                name.strip(),
                category.strip(),
                subcategory.strip(),
                brand.strip(),
                model.strip(),
                float(price),
                float(original_price) if original_price is not None else None,
                int(discount_pct) if discount_pct is not None else None,
                description.strip(),
                features.strip(),
                image_url.strip(),
                product_url.strip(),
                availability.strip(),
                int(is_synthetic),
                data_source,
                int(stock) if stock is not None else None,
                float(rating) if rating is not None else None,
                int(review_count) if review_count is not None else None,
                now,
            ),
        )
        new_id = int(cursor.lastrowid)
    set_engine_state("catalog_dirty", "1", db_path=db_path)
    return new_id


def get_all_products_df(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Fetch all products ordered by ID as a Pandas DataFrame."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM products ORDER BY id ASC", conn)


def get_product_by_id(
    product_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any] | None:
    """Return a single product dictionary by ID, or None if not found."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM products WHERE id = ?", (product_id,)).fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------------------
# Interactions (Views, Likes, Cart Adds, Purchases) & Incremental Flags
# ---------------------------------------------------------------------------

def log_interaction(
    user_id: int,
    product_id: int,
    interaction_type: str,
    rating: float | None = None,
    order_id: str | None = None,
    created_at: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Record a user-product interaction and flag the engine for incremental refresh."""
    if interaction_type not in INTERACTION_WEIGHTS:
        raise ValueError(f"Unsupported interaction_type: {interaction_type}")

    weight = INTERACTION_WEIGHTS[interaction_type]
    if interaction_type == "review" and rating is not None:
        if rating >= 4.0:
            weight = 4.0
        elif rating >= 3.0:
            weight = 1.5
        else:
            weight = -1.5
    timestamp = created_at or _utc_now()

    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO interactions (
                user_id, product_id, interaction_type, rating, weight, order_id, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, product_id, interaction_type, rating, weight, order_id, timestamp),
        )
        interaction_id = int(cursor.lastrowid)

    set_engine_state("interactions_dirty", "1", db_path=db_path)
    return interaction_id


def get_interactions_df(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return all recorded interactions ordered chronologically."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT i.*, p.category, p.name AS product_name
            FROM interactions i
            JOIN products p ON p.id = i.product_id
            ORDER BY i.created_at ASC, i.id ASC
            """,
            conn,
        )


def get_recently_viewed(
    user_id: int,
    limit: int = 8,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Return distinct products most recently viewed by the given user."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT p.*, MAX(i.created_at) AS last_viewed_at
            FROM interactions i
            JOIN products p ON p.id = i.product_id
            WHERE i.user_id = ? AND i.interaction_type = 'view'
            GROUP BY p.id
            ORDER BY last_viewed_at DESC
            LIMIT ?
            """,
            conn,
            params=(user_id, limit),
        )


def has_user_liked(
    user_id: int,
    product_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> bool:
    """Check whether a user has already liked a given product."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT 1 FROM interactions
            WHERE user_id = ? AND product_id = ? AND interaction_type = 'like'
            LIMIT 1
            """,
            (user_id, product_id),
        ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Shopping Cart & Orders
# ---------------------------------------------------------------------------

def add_to_cart(
    user_id: int,
    product_id: int,
    quantity: int = 1,
    selected_size: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Add a product to the user's cart (or increment quantity) and log cart_add."""
    if quantity <= 0:
        raise ValueError("Quantity must be positive.")
    now = _utc_now()
    clean_size = selected_size.strip()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO cart_items (user_id, product_id, quantity, selected_size, added_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, product_id) DO UPDATE SET
                quantity = cart_items.quantity + excluded.quantity,
                selected_size = CASE
                    WHEN excluded.selected_size != '' THEN excluded.selected_size
                    ELSE cart_items.selected_size
                END,
                added_at = excluded.added_at
            """,
            (user_id, product_id, quantity, clean_size, now),
        )
    log_interaction(user_id, product_id, "cart_add", db_path=db_path)


def update_cart_quantity(
    user_id: int,
    product_id: int,
    quantity: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Set a specific cart item quantity, or remove if quantity <= 0."""
    if quantity <= 0:
        remove_from_cart(user_id, product_id, db_path=db_path)
        return
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE cart_items SET quantity = ? WHERE user_id = ? AND product_id = ?",
            (quantity, user_id, product_id),
        )


def remove_from_cart(
    user_id: int,
    product_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Remove a product from the user's shopping cart."""
    with get_connection(db_path) as conn:
        conn.execute(
            "DELETE FROM cart_items WHERE user_id = ? AND product_id = ?",
            (user_id, product_id),
        )


def get_cart_items(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Fetch all items currently in the user's shopping cart joined with product info."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT c.product_id, c.quantity, c.selected_size, c.added_at,
                   p.name, p.category, p.subcategory, p.brand,
                   p.price, p.image_url, p.features,
                   (c.quantity * p.price) AS line_total
            FROM cart_items c
            JOIN products p ON p.id = c.product_id
            WHERE c.user_id = ?
            ORDER BY c.added_at DESC
            """,
            conn,
            params=(user_id,),
        )


def checkout_cart(
    user_id: int,
    delivery_address: str = "",
    delivery_fee: float = 0.0,
    payment_method: str = "Sandbox",
    payment_status: str = "SANDBOX_SIMULATED",
    transaction_ref: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> str | None:
    """Convert the user's cart into a completed order and record purchase interactions."""
    cart_df = get_cart_items(user_id, db_path=db_path)
    if cart_df.empty:
        return None

    order_id = f"ORD-{uuid.uuid4().hex[:8].upper()}"
    now = _utc_now()
    total_amount = float(cart_df["line_total"].sum()) + float(delivery_fee)

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO orders (
                id, user_id, total_amount, delivery_fee, delivery_address,
                payment_method, payment_status, transaction_ref, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order_id,
                user_id,
                total_amount,
                float(delivery_fee),
                delivery_address.strip(),
                payment_method,
                payment_status,
                transaction_ref,
                now,
            ),
        )
        for _, item in cart_df.iterrows():
            conn.execute(
                """
                INSERT INTO order_items (order_id, product_id, quantity, unit_price, selected_size)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    order_id,
                    int(item["product_id"]),
                    int(item["quantity"]),
                    float(item["price"]),
                    str(item.get("selected_size") or ""),
                ),
            )
            conn.execute(
                """
                INSERT INTO interactions (
                    user_id, product_id, interaction_type, rating, weight, order_id, created_at
                )
                VALUES (?, ?, 'purchase', NULL, ?, ?, ?)
                """,
                (
                    user_id,
                    int(item["product_id"]),
                    INTERACTION_WEIGHTS["purchase"],
                    order_id,
                    now,
                ),
            )
        conn.execute("DELETE FROM cart_items WHERE user_id = ?", (user_id,))

    set_engine_state("interactions_dirty", "1", db_path=db_path)
    return order_id


def create_direct_order(
    user_id: int,
    product_id: int,
    quantity: int = 1,
    selected_size: str = "",
    delivery_address: str = "",
    delivery_fee: float = 0.0,
    payment_method: str = "Sandbox",
    payment_status: str = "SANDBOX_SIMULATED",
    transaction_ref: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> str | None:
    """Create a Buy-Now order for a single product without touching existing cart items."""
    product = get_product_by_id(product_id, db_path=db_path)
    if product is None or quantity <= 0:
        return None
    order_id = f"ORD-{uuid.uuid4().hex[:8].upper()}"
    now = _utc_now()
    unit_price = float(product["price"])
    total_amount = unit_price * quantity + float(delivery_fee)

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO orders (
                id, user_id, total_amount, delivery_fee, delivery_address,
                payment_method, payment_status, transaction_ref, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order_id,
                user_id,
                total_amount,
                float(delivery_fee),
                delivery_address.strip(),
                payment_method,
                payment_status,
                transaction_ref,
                now,
            ),
        )
        conn.execute(
            "INSERT INTO order_items (order_id, product_id, quantity, unit_price, selected_size) VALUES (?, ?, ?, ?, ?)",
            (order_id, product_id, quantity, unit_price, selected_size.strip()),
        )
        conn.execute(
            """
            INSERT INTO interactions (
                user_id, product_id, interaction_type, rating, weight, order_id, created_at
            )
            VALUES (?, ?, 'purchase', NULL, ?, ?, ?)
            """,
            (user_id, product_id, INTERACTION_WEIGHTS["purchase"], order_id, now),
        )

    set_engine_state("interactions_dirty", "1", db_path=db_path)
    return order_id


def get_order_baskets(db_path: str | Path = DEFAULT_DB_PATH) -> list[list[int]]:
    """Return list of purchase baskets (lists of product_ids grouped by order_id)."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT order_id, product_id
            FROM interactions
            WHERE interaction_type = 'purchase' AND order_id IS NOT NULL
            ORDER BY order_id
            """
        ).fetchall()

    baskets: dict[str, list[int]] = {}
    for row in rows:
        oid = str(row["order_id"])
        baskets.setdefault(oid, []).append(int(row["product_id"]))
    return [list(dict.fromkeys(items)) for items in baskets.values() if items]


# ---------------------------------------------------------------------------
# Wishlist
# ---------------------------------------------------------------------------

def is_in_wishlist(
    user_id: int,
    product_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> bool:
    """Return True if product_id is in the user's wishlist."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT 1 FROM wishlist_items WHERE user_id = ? AND product_id = ? LIMIT 1",
            (user_id, product_id),
        ).fetchone()
    return row is not None


def toggle_wishlist(
    user_id: int,
    product_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> bool:
    """Add or remove product_id from wishlist; returns True if now saved."""
    now = _utc_now()
    already = is_in_wishlist(user_id, product_id, db_path=db_path)
    with get_connection(db_path) as conn:
        if already:
            conn.execute(
                "DELETE FROM wishlist_items WHERE user_id = ? AND product_id = ?",
                (user_id, product_id),
            )
            return False
        conn.execute(
            """
            INSERT INTO wishlist_items (user_id, product_id, added_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id, product_id) DO NOTHING
            """,
            (user_id, product_id, now),
        )
    log_interaction(user_id, product_id, "like", db_path=db_path)
    return True


def remove_from_wishlist(
    user_id: int,
    product_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Remove an item from the user's wishlist."""
    with get_connection(db_path) as conn:
        conn.execute(
            "DELETE FROM wishlist_items WHERE user_id = ? AND product_id = ?",
            (user_id, product_id),
        )


def get_wishlist_items(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Fetch all items currently saved in the user's wishlist."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT w.product_id, w.added_at,
                   p.name, p.category, p.subcategory, p.brand,
                   p.price, p.rating, p.stock, p.image_url, p.features, p.description
            FROM wishlist_items w
            JOIN products p ON p.id = w.product_id
            WHERE w.user_id = ?
            ORDER BY w.added_at DESC
            """,
            conn,
            params=(user_id,),
        )


# ---------------------------------------------------------------------------
# Engine State & Dashboard Stats
# ---------------------------------------------------------------------------

def set_engine_state(
    key: str,
    value: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Persist key-value state for incremental engine updates."""
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO engine_state (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET
                value = excluded.value,
                updated_at = excluded.updated_at
            """,
            (key, value, now),
        )


def get_engine_state(
    key: str,
    default: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> str:
    """Read key-value state from engine_state."""
    with get_connection(db_path) as conn:
        row = conn.execute("SELECT value FROM engine_state WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else default


def get_user_interaction_history(
    user_id: int,
    limit: int = 50,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Return recent chronological interaction history for a single user (Admin analytics)."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT i.interaction_type, p.name AS product_name, p.brand, p.category,
                   i.weight, i.order_id, i.created_at
            FROM interactions i
            JOIN products p ON p.id = i.product_id
            WHERE i.user_id = ?
            ORDER BY i.created_at DESC, i.id DESC
            LIMIT ?
            """,
            conn,
            params=(user_id, limit),
        )


def log_search_query(
    user_id: int,
    query: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Persist a user's search query so search history improves future recommendations."""
    clean_q = query.strip()
    if len(clean_q) < 2:
        return
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO search_history (user_id, query, created_at) VALUES (?, ?, ?)",
            (user_id, clean_q, now),
        )


def get_recent_searches(
    user_id: int,
    limit: int = 10,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[str]:
    """Return deduplicated recent search queries for a user."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT query
            FROM search_history
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit * 2),
        ).fetchall()
    return list(dict.fromkeys(str(r["query"]) for r in rows))[:limit]


# ---------------------------------------------------------------------------
# Product Reviews & Verified User Ratings
# ---------------------------------------------------------------------------

def submit_product_review(
    user_id: int,
    product_id: int,
    rating: float,
    review_text: str = "",
    db_path: str | Path = DEFAULT_DB_PATH,
) -> float:
    """
    Save or update a customer's product review, recompute genuine average rating
    and review count on the product row, and log a review interaction signal.
    Returns the interaction weight applied.
    """
    clamped_rating = float(max(1.0, min(5.0, rating)))
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO product_reviews (user_id, product_id, rating, review_text, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, product_id) DO UPDATE SET
                rating = excluded.rating,
                review_text = excluded.review_text,
                created_at = excluded.created_at
            """,
            (user_id, product_id, clamped_rating, review_text.strip(), now),
        )
        agg = conn.execute(
            "SELECT AVG(rating) AS avg_r, COUNT(*) AS cnt FROM product_reviews WHERE product_id = ?",
            (product_id,),
        ).fetchone()
        avg_r = round(float(agg["avg_r"]), 2) if agg and agg["avg_r"] is not None else None
        cnt = int(agg["cnt"]) if agg else 0
        conn.execute(
            "UPDATE products SET rating = ?, review_count = ? WHERE id = ?",
            (avg_r, cnt if cnt > 0 else None, product_id),
        )

    log_interaction(
        user_id=user_id,
        product_id=product_id,
        interaction_type="review",
        rating=clamped_rating,
        db_path=db_path,
    )
    if clamped_rating >= 4.0:
        return 4.0
    if clamped_rating >= 3.0:
        return 1.5
    return -1.5


def get_product_reviews(
    product_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Return all customer reviews for a given product newest-first."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT r.rating, r.review_text, r.created_at, u.name AS reviewer_name
            FROM product_reviews r
            JOIN users u ON u.id = r.user_id
            WHERE r.product_id = ?
            ORDER BY r.created_at DESC, r.id DESC
            """,
            conn,
            params=(product_id,),
        )


def get_user_reviewed_products(
    user_id: int,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Return products reviewed by a specific user."""
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            """
            SELECT r.product_id, r.rating, r.review_text, r.created_at,
                   p.name, p.brand, p.category, p.subcategory
            FROM product_reviews r
            JOIN products p ON p.id = r.product_id
            WHERE r.user_id = ?
            ORDER BY r.created_at DESC, r.id DESC
            """,
            conn,
            params=(user_id,),
        )


def get_db_stats(db_path: str | Path = DEFAULT_DB_PATH) -> dict[str, int]:
    """Return aggregate counts for the Admin Dashboard."""
    with get_connection(db_path) as conn:
        users_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        products_count = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
        interactions_count = conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
        orders_count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    return {
        "total_users": int(users_count),
        "total_products": int(products_count),
        "total_interactions": int(interactions_count),
        "total_orders": int(orders_count),
    }

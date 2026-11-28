"""
Database Access Layer for Hybrid Book Recommendation System.
Manages SQLite database for users, books, ratings, and clickstream/wishlist events.
Optimized for high-throughput batch inserts and indexed retrieval.
"""
import hashlib
import os
import secrets
import sqlite3
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import numpy as np
import pandas as pd

from src.config import (
    DB_PATH,
    EVENT_WEIGHTS,
    PROCESSED_BOOKS_PATH,
    PROCESSED_EVENTS_PATH,
    PROCESSED_RATINGS_TRAIN_PATH
)

def get_connection(db_path: Union[str, Path] = DB_PATH) -> sqlite3.Connection:
    """Get SQLite database connection with row factory."""
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db(
    db_path: Union[str, Path] = DB_PATH,
    load_initial_data: bool = True
) -> None:
    """
    Initializes SQLite tables and creates indexes.
    Populates books, ratings, and simulated events using high-speed bulk insertions.
    """
    os.makedirs(Path(db_path).parent, exist_ok=True)
    conn = get_connection(db_path)
    cur = conn.cursor()

    print(f"Initializing SQLite database schema at {db_path}...")
    # High-speed insert pragma settings
    cur.execute("PRAGMA synchronous = OFF;")
    cur.execute("PRAGMA journal_mode = MEMORY;")
    cur.execute("PRAGMA cache_size = -64000;")  # 64MB cache

    cur.executescript("""
        CREATE TABLE IF NOT EXISTS books (
            book_id INTEGER PRIMARY KEY,
            goodreads_book_id INTEGER,
            title TEXT,
            original_title TEXT,
            authors TEXT,
            original_publication_year REAL,
            average_rating REAL,
            ratings_count INTEGER,
            image_url TEXT,
            small_image_url TEXT,
            top_tags TEXT,
            combined_text TEXT
        );

        CREATE TABLE IF NOT EXISTS ratings (
            user_id INTEGER,
            book_id INTEGER,
            rating REAL,
            PRIMARY KEY (user_id, book_id)
        );

        CREATE TABLE IF NOT EXISTS events (
            event_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            book_id INTEGER,
            event_type TEXT,
            weight REAL,
            timestamp TEXT,
            days_ago REAL,
            is_simulated INTEGER DEFAULT 1
        );

        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            display_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS reviews (
            review_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            book_id INTEGER NOT NULL,
            author_name TEXT NOT NULL,
            rating REAL NOT NULL,
            comment TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
    """)
    conn.commit()

    if load_initial_data:
        # 1. Books
        cur.execute("SELECT COUNT(*) FROM books")
        if cur.fetchone()[0] == 0 and os.path.exists(PROCESSED_BOOKS_PATH):
            print("Populating books table...")
            books_df = pd.read_parquet(PROCESSED_BOOKS_PATH)
            cur.executemany(
                """
                INSERT INTO books (book_id, goodreads_book_id, title, original_title, authors,
                                   original_publication_year, average_rating, ratings_count,
                                   image_url, small_image_url, top_tags, combined_text)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                books_df[[
                    "book_id", "goodreads_book_id", "title", "original_title", "authors",
                    "original_publication_year", "average_rating", "ratings_count",
                    "image_url", "small_image_url", "top_tags", "combined_text"
                ]].itertuples(index=False, name=None)
            )
            conn.commit()
            print(f"Loaded {len(books_df):,} books.")

        # 2. Ratings (load first 1,000,000 ratings for SQLite demo app; full ratings are in train parquet)
        cur.execute("SELECT COUNT(*) FROM ratings")
        if cur.fetchone()[0] == 0 and os.path.exists(PROCESSED_RATINGS_TRAIN_PATH):
            print("Populating ratings table (up to 1,000,000 train rows for responsive demo queries)...")
            train_df = pd.read_parquet(PROCESSED_RATINGS_TRAIN_PATH)[["user_id", "book_id", "rating"]].iloc[:1000000]
            cur.executemany(
                "INSERT OR IGNORE INTO ratings (user_id, book_id, rating) VALUES (?, ?, ?)",
                train_df.itertuples(index=False, name=None)
            )
            conn.commit()
            print(f"Loaded {len(train_df):,} ratings into DB.")

        # 3. Events (load events)
        cur.execute("SELECT COUNT(*) FROM events")
        if cur.fetchone()[0] == 0 and os.path.exists(PROCESSED_EVENTS_PATH):
            print("Populating simulated events table (up to 500,000 rows)...")
            events_df = pd.read_parquet(PROCESSED_EVENTS_PATH)[
                ["user_id", "book_id", "event_type", "weight", "timestamp", "days_ago", "is_simulated"]
            ].iloc[:500000]
            cur.executemany(
                """
                INSERT INTO events (user_id, book_id, event_type, weight, timestamp, days_ago, is_simulated)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                events_df.itertuples(index=False, name=None)
            )
            conn.commit()
            print(f"Loaded {len(events_df):,} events into DB.")

        # Build indexes AFTER fast data ingestion
        print("Creating indexes on SQLite tables...")
        cur.executescript("""
            CREATE INDEX IF NOT EXISTS idx_ratings_user ON ratings (user_id);
            CREATE INDEX IF NOT EXISTS idx_ratings_book ON ratings (book_id);
            CREATE INDEX IF NOT EXISTS idx_events_user ON events (user_id);
            CREATE INDEX IF NOT EXISTS idx_events_book ON events (book_id);
            CREATE INDEX IF NOT EXISTS idx_events_user_book ON events (user_id, book_id);
            CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events (timestamp);
        """)
        conn.commit()

    # Reset pragma to normal
    cur.execute("PRAGMA synchronous = NORMAL;")
    cur.execute("PRAGMA journal_mode = WAL;")
    conn.commit()
    conn.close()
    print("Database initialization complete.")

def log_event(
    user_id: int,
    book_id: int,
    event_type: str,
    timestamp: Optional[str] = None,
    db_path: Union[str, Path] = DB_PATH
) -> int:
    """
    Log a behaviour event (view, click, wishlist, high_rating) to SQLite.
    Returns the newly generated event_id.
    """
    ts = timestamp or datetime.utcnow().isoformat()
    weight = EVENT_WEIGHTS.get(event_type, 1.0)

    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO events (user_id, book_id, event_type, weight, timestamp, days_ago, is_simulated)
        VALUES (?, ?, ?, ?, ?, 0.0, 0)
        """,
        (int(user_id), int(book_id), str(event_type), float(weight), str(ts))
    )
    event_id = cur.lastrowid
    conn.commit()
    conn.close()
    return event_id

def get_user_events(user_id: int, db_path: Union[str, Path] = DB_PATH) -> pd.DataFrame:
    """Retrieve all behaviour events for a user."""
    conn = get_connection(db_path)
    df = pd.read_sql_query(
        "SELECT event_id, user_id, book_id, event_type, weight, timestamp, days_ago, is_simulated FROM events WHERE user_id = ? ORDER BY timestamp DESC",
        conn,
        params=(int(user_id),)
    )
    conn.close()
    return df

def get_user_rated_books(user_id: int, db_path: Union[str, Path] = DB_PATH) -> Set[int]:
    """Retrieve set of book IDs already rated by user."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute("SELECT book_id FROM ratings WHERE user_id = ?", (int(user_id),))
    rows = cur.fetchall()
    conn.close()
    return {row[0] for row in rows}

def get_books_metadata(book_ids: List[int], db_path: Union[str, Path] = DB_PATH) -> pd.DataFrame:
    """Retrieve book metadata by book IDs preserving query order."""
    if not book_ids:
        return pd.DataFrame()
    conn = get_connection(db_path)
    placeholders = ",".join("?" for _ in book_ids)
    query = f"SELECT * FROM books WHERE book_id IN ({placeholders})"
    df = pd.read_sql_query(query, conn, params=tuple(book_ids))
    conn.close()
    if not df.empty:
        df["book_id"] = df["book_id"].astype(int)
        df = df.set_index("book_id").reindex(book_ids).dropna(how="all").reset_index()
    return df


def ensure_users_table(db_path: Union[str, Path] = DB_PATH) -> None:
    """Create the product users table if missing and seed autoincrement offset at 100001."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            display_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
    """)
    # Ensure registered product accounts never collide with Goodbooks dataset IDs (1..53424)
    cur.execute("SELECT MAX(user_id) FROM users")
    max_uid = cur.fetchone()[0]
    if max_uid is None:
        cur.execute("INSERT OR IGNORE INTO sqlite_sequence (name, seq) VALUES ('users', 100000)")
        cur.execute("UPDATE sqlite_sequence SET seq = MAX(seq, 100000) WHERE name = 'users'")
    conn.commit()
    conn.close()


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000).hex()


def create_user_account(
    username: str,
    display_name: str,
    email: str,
    password: str,
    db_path: Union[str, Path] = DB_PATH
) -> Dict[str, Union[int, str]]:
    """Register a new product user in SQLite and return profile metadata."""
    ensure_users_table(db_path)
    salt = secrets.token_hex(16)
    pwd_hash = _hash_password(password, salt)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection(db_path)
    cur = conn.cursor()
    try:
        cur.execute(
            """
            INSERT INTO users (username, display_name, email, password_hash, salt, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (username.strip().lower(), display_name.strip(), email.strip().lower(), pwd_hash, salt, ts)
        )
        uid = int(cur.lastrowid)
        conn.commit()
    finally:
        conn.close()
    return {
        "user_id": uid,
        "username": username.strip().lower(),
        "display_name": display_name.strip(),
        "email": email.strip().lower(),
        "created_at": ts
    }


def authenticate_user(identifier: str, password: str, db_path: Union[str, Path] = DB_PATH) -> Optional[Dict]:
    """Authenticate user by username or email and verify PBKDF2 password hash."""
    ensure_users_table(db_path)
    ident = identifier.strip().lower()
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT user_id, username, display_name, email, password_hash, salt, created_at FROM users WHERE username = ? OR email = ?",
        (ident, ident)
    )
    row = cur.fetchone()
    conn.close()
    if not row:
        return None
    if not secrets.compare_digest(_hash_password(password, row["salt"]), row["password_hash"]):
        return None
    return {
        "user_id": int(row["user_id"]),
        "username": row["username"],
        "display_name": row["display_name"],
        "email": row["email"],
        "created_at": row["created_at"]
    }


def upsert_user_rating(user_id: int, book_id: int, rating: float, db_path: Union[str, Path] = DB_PATH) -> None:
    """Insert or update a user's star rating (1.0 - 5.0) in SQLite."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO ratings (user_id, book_id, rating)
        VALUES (?, ?, ?)
        ON CONFLICT(user_id, book_id) DO UPDATE SET rating = excluded.rating
        """,
        (int(user_id), int(book_id), float(rating))
    )
    conn.commit()
    conn.close()


def get_user_high_rated_books(user_id: int, min_rating: float = 4.0, db_path: Union[str, Path] = DB_PATH) -> Tuple[List[int], List[float]]:
    """Return book_ids and ratings >= min_rating for rebuilding a user's live CBF taste centroid."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT book_id, rating FROM ratings WHERE user_id = ? AND rating >= ?",
        (int(user_id), float(min_rating))
    )
    rows = cur.fetchall()
    conn.close()
    return [int(r[0]) for r in rows], [float(r[1]) for r in rows]


def ensure_reviews_table(db_path: Union[str, Path] = DB_PATH) -> None:
    """Create the book reviews table if not present."""
    conn = get_connection(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            review_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            book_id INTEGER NOT NULL,
            author_name TEXT NOT NULL,
            rating REAL NOT NULL,
            comment TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
    """)
    conn.commit()
    conn.close()


def add_book_review(
    user_id: int,
    book_id: int,
    author_name: str,
    rating: float,
    comment: str,
    db_path: Union[str, Path] = DB_PATH
) -> Dict:
    """Persist a user review and update the user's rating in SQLite."""
    ensure_reviews_table(db_path)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    upsert_user_rating(user_id, book_id, rating, db_path)
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO reviews (user_id, book_id, author_name, rating, comment, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (int(user_id), int(book_id), author_name.strip(), float(rating), comment.strip(), ts)
    )
    rid = int(cur.lastrowid)
    conn.commit()
    conn.close()
    return {
        "review_id": rid,
        "user_id": int(user_id),
        "book_id": int(book_id),
        "author_name": author_name.strip(),
        "rating": float(rating),
        "comment": comment.strip(),
        "created_at": ts,
    }


def get_book_reviews(book_id: int, db_path: Union[str, Path] = DB_PATH) -> List[Dict]:
    """Retrieve reader reviews for a given book in reverse chronological order."""
    ensure_reviews_table(db_path)
    conn = get_connection(db_path)
    df = pd.read_sql_query(
        "SELECT review_id, user_id, book_id, author_name, rating, comment, created_at "
        "FROM reviews WHERE book_id = ? ORDER BY review_id DESC LIMIT 25",
        conn,
        params=(int(book_id),)
    )
    conn.close()
    return df.to_dict(orient="records")


if __name__ == "__main__":
    init_db()

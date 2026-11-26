"""
Database Access Layer for Hybrid Book Recommendation System.
Manages SQLite database for users, books, ratings, and clickstream/wishlist events.
Optimized for high-throughput batch inserts and indexed retrieval.
"""
import os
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

if __name__ == "__main__":
    init_db()

"""
Phase 1: Data Preparation Pipeline
Cleans Goodbooks-10k dataset, builds contiguous ID maps, performs per-user 80/10/10 train/val/test split,
simulates realistic behaviour event logs (view, click, wishlist, high rating), and builds popularity baseline.
"""
import os
import sys
from pathlib import Path

# Add project root to sys.path
ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import random
import time
from datetime import datetime, timedelta
from typing import Dict, Tuple, Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    RAW_BOOKS_PATH,
    RAW_RATINGS_PATH,
    RAW_BOOK_TAGS_PATH,
    RAW_TAGS_PATH,
    RAW_TO_READ_PATH,
    PROCESSED_BOOKS_PATH,
    PROCESSED_RATINGS_TRAIN_PATH,
    PROCESSED_RATINGS_VAL_PATH,
    PROCESSED_RATINGS_TEST_PATH,
    PROCESSED_COLD_USERS_PATH,
    PROCESSED_EVENTS_PATH,
    ID_MAPS_PATH,
    POPULARITY_MODEL_PATH,
    RANDOM_SEED,
    MIN_USER_RATINGS,
    MIN_BOOK_RATINGS,
    HIGH_RATING_THRESHOLD,
    CBF_TOP_TAGS_PER_BOOK,
    EVENT_WEIGHTS
)

def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set global seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)

def clean_books(
    raw_books_path: str = str(RAW_BOOKS_PATH),
    raw_book_tags_path: str = str(RAW_BOOK_TAGS_PATH),
    raw_tags_path: str = str(RAW_TAGS_PATH),
    top_n_tags: int = CBF_TOP_TAGS_PER_BOOK
) -> pd.DataFrame:
    """
    Cleans raw books metadata and aggregates top informative tags for each book.
    Returns DataFrame with combined_text for Content-Based Filtering.
    """
    print("Loading and cleaning raw books metadata...")
    books = pd.read_csv(raw_books_path)
    
    # Fill missing values
    books["title"] = books["title"].fillna("Unknown Title")
    books["authors"] = books["authors"].fillna("Unknown Author")
    books["original_title"] = books["original_title"].fillna(books["title"])
    books["image_url"] = books["image_url"].fillna("")
    books["small_image_url"] = books["small_image_url"].fillna("")
    books["average_rating"] = books["average_rating"].fillna(books["average_rating"].mean())
    books["ratings_count"] = books["ratings_count"].fillna(0)

    # Load tags and book_tags
    print("Processing book tags and constructing content features...")
    book_tags = pd.read_csv(raw_book_tags_path)
    tags = pd.read_csv(raw_tags_path)

    # Filter out noisy and non-topical tags
    noise_tags = {
        "-", "--1-", "--10-", "--12-", "--122-", "to-read", "currently-reading",
        "owned", "books-i-own", "favorites", "default", "owned-books", "i-own",
        "my-books", "audiobook", "ebook", "kindle", "library", "audiobooks",
        "re-read", "to-buy", "read-in-2015", "read-in-2016", "read-in-2017"
    }
    tags_clean = tags[~tags["tag_name"].str.lower().isin(noise_tags)].copy()
    
    # Merge book_tags with clean tag names
    merged_tags = book_tags.merge(tags_clean, on="tag_id")
    # Sort by goodreads_book_id and tag count descending, pick top_n_tags per book
    top_tags_df = (
        merged_tags.sort_values(["goodreads_book_id", "count"], ascending=[True, False])
        .groupby("goodreads_book_id")
        .head(top_n_tags)
    )
    
    # Group tags into space-separated string per goodreads_book_id
    tags_per_book = (
        top_tags_df.groupby("goodreads_book_id")["tag_name"]
        .apply(lambda tag_list: " ".join(str(t).replace("-", " ") for t in tag_list))
        .reset_index()
        .rename(columns={"tag_name": "top_tags"})
    )

    # Merge top tags back into books DataFrame
    books = books.merge(tags_per_book, on="goodreads_book_id", how="left")
    books["top_tags"] = books["top_tags"].fillna("")

    # Construct combined_text for Content-Based Filtering
    books["combined_text"] = (
        books["title"] + " " +
        books["authors"] + " " +
        books["top_tags"]
    ).str.strip()

    cols_to_keep = [
        "book_id", "goodreads_book_id", "title", "original_title", "authors",
        "original_publication_year", "average_rating", "ratings_count",
        "image_url", "small_image_url", "top_tags", "combined_text"
    ]
    books_clean = books[cols_to_keep].copy()
    return books_clean

def filter_and_split_ratings(
    raw_ratings_path: str = str(RAW_RATINGS_PATH),
    min_user_ratings: int = MIN_USER_RATINGS,
    min_book_ratings: int = MIN_BOOK_RATINGS,
    seed: int = RANDOM_SEED
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Cleans ratings, drops duplicates, filters users and books with >= min ratings,
    builds contiguous 0-indexed ID maps, separates a cold-start cohort,
    and performs per-user 80/10/10 split on the remaining warm users.
    """
    set_seed(seed)
    print("Loading and deduplicating ratings...")
    ratings = pd.read_csv(raw_ratings_path)
    ratings = ratings.drop_duplicates(subset=["user_id", "book_id"]).reset_index(drop=True)

    # Iterative k-core filtering
    while True:
        u_counts = ratings["user_id"].value_counts()
        b_counts = ratings["book_id"].value_counts()
        valid_users = u_counts[u_counts >= min_user_ratings].index
        valid_books = b_counts[b_counts >= min_book_ratings].index
        prev_len = len(ratings)
        ratings = ratings[ratings["user_id"].isin(valid_users) & ratings["book_id"].isin(valid_books)]
        if len(ratings) == prev_len:
            break

    print(f"Filtered ratings: {len(ratings):,} rows, {ratings['user_id'].nunique():,} users, {ratings['book_id'].nunique():,} books.")

    # Create contiguous ID mappings for ML models
    unique_users = sorted(ratings["user_id"].unique())
    unique_books = sorted(ratings["book_id"].unique())

    user2idx = {uid: idx for idx, uid in enumerate(unique_users)}
    idx2user = {idx: uid for idx, uid in enumerate(unique_users)}
    book2idx = {bid: idx for idx, bid in enumerate(unique_books)}
    idx2book = {idx: bid for idx, bid in enumerate(unique_books)}

    ratings["user_idx"] = ratings["user_id"].map(user2idx)
    ratings["book_idx"] = ratings["book_id"].map(book2idx)

    id_maps = {
        "user2idx": user2idx,
        "idx2user": idx2user,
        "book2idx": book2idx,
        "idx2book": idx2book,
        "num_users": len(unique_users),
        "num_books": len(unique_books)
    }

    # Hold out a designated cold-start test cohort of 500 users
    # For these users, we keep only 2 ratings in train and the rest in cold-user test set
    all_users = np.array(unique_users)
    rng = np.random.RandomState(seed)
    cold_cohort_users = rng.choice(all_users, size=500, replace=False)
    cold_mask = ratings["user_id"].isin(set(cold_cohort_users))

    cold_ratings = ratings[cold_mask].copy()
    warm_ratings = ratings[~cold_mask].copy()

    # Split cold cohort: exactly 2 ratings for onboarding/profile, rest held-out
    cold_train_list = []
    cold_test_list = []
    for uid, u_group in cold_ratings.groupby("user_id"):
        shuffled = u_group.sample(frac=1.0, random_state=seed)
        cold_train_list.append(shuffled.iloc[:2])
        cold_test_list.append(shuffled.iloc[2:])

    cold_train_df = pd.concat(cold_train_list, ignore_index=True)
    cold_test_df = pd.concat(cold_test_list, ignore_index=True)

    # Vectorized per-user 80/10/10 split on warm users for maximum speed and reproducibility
    print("Performing vectorized per-user 80/10/10 train/val/test split...")
    rng_split = np.random.RandomState(seed)
    warm_ratings = warm_ratings.copy()
    warm_ratings["rand"] = rng_split.rand(len(warm_ratings))
    
    # Calculate rank percentile per user
    warm_ratings["pct"] = warm_ratings.groupby("user_id")["rand"].rank(pct=True)
    
    # 80% train, 10% val, 10% test
    warm_train = warm_ratings[warm_ratings["pct"] <= 0.80].drop(columns=["rand", "pct"])
    warm_val = warm_ratings[(warm_ratings["pct"] > 0.80) & (warm_ratings["pct"] <= 0.90)].drop(columns=["rand", "pct"])
    warm_test = warm_ratings[warm_ratings["pct"] > 0.90].drop(columns=["rand", "pct"])
    
    train_df = pd.concat([cold_train_df, warm_train], ignore_index=True)
    val_df = warm_val.reset_index(drop=True)
    test_df = warm_test.reset_index(drop=True)

    print(f"Split completed: Train={len(train_df):,}, Val={len(val_df):,}, Test={len(test_df):,}, Cold Test={len(cold_test_df):,}")
    return train_df, val_df, test_df, cold_test_df, id_maps

def simulate_behaviour_events(
    train_ratings: pd.DataFrame,
    raw_to_read_path: str = str(RAW_TO_READ_PATH),
    seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """
    SIMULATED DATA: Goodbooks-10k lacks raw user telemetry logs.
    This function generates a realistic clickstream event log (view, click, wishlist, high_rating)
    derived from training ratings and the to_read shelf, with timestamps decaying over a 90-day window.
    
    NOTE: Clearly marked as SIMULATED for evaluation and demo exploration.
    """
    print("Generating simulated user behaviour events (clickstream & wishlist)...")
    set_seed(seed)
    rng = np.random.RandomState(seed)
    base_time = pd.Timestamp("2026-11-01 12:00:00")
    dfs = []

    # 1. Wishlist events from to_read.csv
    if os.path.exists(raw_to_read_path):
        to_read = pd.read_csv(raw_to_read_path).drop_duplicates(subset=["user_id", "book_id"])
        if len(to_read) > 300000:
            to_read = to_read.sample(n=300000, random_state=seed)
        
        n_tr = len(to_read)
        sec_offsets = rng.randint(0, 90 * 86400, size=n_tr)
        ts_list = (base_time - pd.to_timedelta(sec_offsets, unit='s')).astype(str)
        to_read_events = pd.DataFrame({
            "user_id": to_read["user_id"].values,
            "book_id": to_read["book_id"].values,
            "event_type": "wishlist",
            "weight": EVENT_WEIGHTS["wishlist"],
            "timestamp": ts_list,
            "days_ago": sec_offsets / 86400.0,
            "is_simulated": 1
        })
        dfs.append(to_read_events)

    # 2. Views and clicks from sample of train ratings
    sample_train = train_ratings.sample(min(len(train_ratings), 300000), random_state=seed)
    n_st = len(sample_train)
    offsets = rng.randint(0, 90 * 86400, size=n_st)

    views_ts = (base_time - pd.to_timedelta(offsets + 300, unit='s')).astype(str)
    views = pd.DataFrame({
        "user_id": sample_train["user_id"].values,
        "book_id": sample_train["book_id"].values,
        "event_type": "view",
        "weight": EVENT_WEIGHTS["view"],
        "timestamp": views_ts,
        "days_ago": (offsets + 300) / 86400.0,
        "is_simulated": 1
    })
    dfs.append(views)

    clicks_ts = (base_time - pd.to_timedelta(offsets + 120, unit='s')).astype(str)
    clicks = pd.DataFrame({
        "user_id": sample_train["user_id"].values,
        "book_id": sample_train["book_id"].values,
        "event_type": "click",
        "weight": EVENT_WEIGHTS["click"],
        "timestamp": clicks_ts,
        "days_ago": (offsets + 120) / 86400.0,
        "is_simulated": 1
    })
    dfs.append(clicks)

    # High ratings
    high_r = sample_train[sample_train["rating"] >= HIGH_RATING_THRESHOLD]
    if len(high_r) > 0:
        hr_offsets = rng.randint(0, 90 * 86400, size=len(high_r))
        hr_ts = (base_time - pd.to_timedelta(hr_offsets, unit='s')).astype(str)
        high_events = pd.DataFrame({
            "user_id": high_r["user_id"].values,
            "book_id": high_r["book_id"].values,
            "event_type": "high_rating",
            "weight": EVENT_WEIGHTS["high_rating"],
            "timestamp": hr_ts,
            "days_ago": hr_offsets / 86400.0,
            "is_simulated": 1
        })
        dfs.append(high_events)

    events_df = pd.concat(dfs, ignore_index=True)
    print(f"Generated {len(events_df):,} simulated events.")
    return events_df

from src.popularity import PopularityBaseline

def run_pipeline() -> None:
    """Execute Phase 1 data preparation pipeline end-to-end."""
    t0 = time.time()
    set_seed()
    os.makedirs(PROCESSED_BOOKS_PATH.parent, exist_ok=True)
    os.makedirs(POPULARITY_MODEL_PATH.parent, exist_ok=True)

    # 1. Clean books
    books_df = clean_books()
    books_df.to_parquet(PROCESSED_BOOKS_PATH, index=False)
    print(f"Saved cleaned books to {PROCESSED_BOOKS_PATH} ({len(books_df):,} books).")

    # 2. Clean and split ratings
    train_df, val_df, test_df, cold_test_df, id_maps = filter_and_split_ratings()
    train_df.to_parquet(PROCESSED_RATINGS_TRAIN_PATH, index=False)
    val_df.to_parquet(PROCESSED_RATINGS_VAL_PATH, index=False)
    test_df.to_parquet(PROCESSED_RATINGS_TEST_PATH, index=False)
    cold_test_df.to_parquet(PROCESSED_COLD_USERS_PATH, index=False)
    joblib.dump(id_maps, ID_MAPS_PATH)
    print(f"Saved split ratings and ID mappings to {ID_MAPS_PATH.parent}.")

    # 3. Simulate behaviour event logs
    events_df = simulate_behaviour_events(train_df)
    events_df.to_parquet(PROCESSED_EVENTS_PATH, index=False)
    print(f"Saved simulated event logs to {PROCESSED_EVENTS_PATH}.")

    # 4. Popularity baseline
    pop_model = PopularityBaseline()
    pop_model.fit(train_df, books_df)
    joblib.dump(pop_model, POPULARITY_MODEL_PATH)
    print(f"Saved popularity baseline model to {POPULARITY_MODEL_PATH}.")
    print(f"Top 5 popular books (book_id): {pop_model.top_books[:5]}")
    print(f"Phase 1 pipeline finished in {time.time() - t0:.2f}s!")

if __name__ == "__main__":
    run_pipeline()

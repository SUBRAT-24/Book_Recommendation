"""
Shared Recommender Engine State & Helper Utilities for BookVerse API.
Handles lazy/lifespan initialization, JSON sanitization, live user TF-IDF preference
centroid synchronization, and recommendation explanations.
"""
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from src.behaviour import BehaviourAnalyticsEngine
from src.cbf import ContentBasedRecommender
from src.cf import CollaborativeFilteringRecommender
from src.config import (
    BEHAVIOUR_MODEL_PATH,
    CBF_MODEL_PATH,
    CF_MODEL_PATH,
    DB_PATH,
    DEFAULT_ALPHA_CF,
    DEFAULT_BETA_CBF,
    DEFAULT_GAMMA_BEH,
    HYBRID_CONFIG_PATH,
    POPULARITY_MODEL_PATH,
    PROCESSED_BOOKS_PATH,
    RAW_BOOKS_PATH,
)
from src.db import get_user_high_rated_books
from src.db_ops import get_user_profile_and_prefs
from src.hybrid import HybridRecommender
from src.popularity import PopularityBaseline

ENGINE: Dict[str, Any] = {}


def sanitize_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert DataFrame to JSON-safe list of dicts replacing NaN/Inf with None."""
    if df.empty:
        return []
    records = df.to_dict(orient="records")
    cleaned: List[Dict[str, Any]] = []
    for row in records:
        clean_row: Dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                clean_row[k] = None
            elif pd.isna(v) if not isinstance(v, (list, dict, np.ndarray)) else False:
                clean_row[k] = None
            elif isinstance(v, (np.integer,)):
                clean_row[k] = int(v)
            elif isinstance(v, (np.floating,)):
                fval = float(v)
                clean_row[k] = None if (math.isnan(fval) or math.isinf(fval)) else fval
            else:
                clean_row[k] = v
        cleaned.append(clean_row)
    return cleaned


def get_engine() -> Dict[str, Any]:
    """Initialize and cache all ML recommender artifacts and catalog lookup tables."""
    if not ENGINE:
        print("Initializing Recommender API Engine...", flush=True)
        books_df = pd.read_parquet(PROCESSED_BOOKS_PATH)

        # Merge any admin-added books present in SQLite
        try:
            from src.db import get_connection
            conn = get_connection(DB_PATH)
            db_books = pd.read_sql_query(
                "SELECT book_id, goodreads_book_id, title, original_title, authors, "
                "original_publication_year, average_rating, ratings_count, image_url, "
                "small_image_url, top_tags, combined_text FROM books WHERE book_id > 10000",
                conn,
            )
            conn.close()
            if not db_books.empty:
                books_df = pd.concat([books_df, db_books], ignore_index=True).drop_duplicates(subset=["book_id"])
        except Exception:
            pass

        cf_model = CollaborativeFilteringRecommender.load(CF_MODEL_PATH)
        cbf_model = ContentBasedRecommender.load(CBF_MODEL_PATH)
        pop_model = joblib.load(POPULARITY_MODEL_PATH)
        beh_engine = BehaviourAnalyticsEngine.load(path=BEHAVIOUR_MODEL_PATH, db_path=DB_PATH)

        tuned_weights = joblib.load(HYBRID_CONFIG_PATH) if os.path.exists(HYBRID_CONFIG_PATH) else {
            "alpha": DEFAULT_ALPHA_CF, "beta": DEFAULT_BETA_CBF, "gamma": DEFAULT_GAMMA_BEH
        }

        hybrid = HybridRecommender(
            cf_model=cf_model,
            cbf_model=cbf_model,
            beh_engine=beh_engine,
            popularity_model=pop_model,
            books_df=books_df,
            user_rated_dict={},  # Queries indexed SQLite on demand
            default_alpha=DEFAULT_ALPHA_CF,
            default_beta=DEFAULT_BETA_CBF,
            default_gamma=DEFAULT_GAMMA_BEH,
        )

        meta_cols = ["book_id", "top_tags", "original_publication_year", "ratings_count"]
        meta_lookup = books_df[meta_cols].set_index("book_id").to_dict(orient="index")

        rating_hist = {}
        if os.path.exists(RAW_BOOKS_PATH):
            raw_b = pd.read_csv(
                RAW_BOOKS_PATH,
                usecols=["book_id", "ratings_1", "ratings_2", "ratings_3", "ratings_4", "ratings_5", "language_code", "work_text_reviews_count"],
            )
            rating_hist = raw_b.set_index("book_id").to_dict(orient="index")

        ENGINE["books_df"] = books_df
        ENGINE["meta_lookup"] = meta_lookup
        ENGINE["rating_hist"] = rating_hist
        ENGINE["cf_model"] = cf_model
        ENGINE["cbf_model"] = cbf_model
        ENGINE["beh_engine"] = beh_engine
        ENGINE["pop_model"] = pop_model
        ENGINE["hybrid"] = hybrid
        ENGINE["tuned_weights"] = tuned_weights
        print("Recommender API Engine ready!", flush=True)
    return ENGINE


def refresh_engine_catalog_cache() -> None:
    """Sync ENGINE['books_df'], meta_lookup, and hybrid book lists after admin CRUD."""
    engine = get_engine()
    from src.db import get_connection
    conn = get_connection(DB_PATH)
    df = pd.read_sql_query(
        "SELECT book_id, goodreads_book_id, title, original_title, authors, "
        "original_publication_year, average_rating, ratings_count, image_url, "
        "small_image_url, top_tags, combined_text FROM books",
        conn,
    )
    conn.close()
    engine["books_df"] = df
    meta_cols = ["book_id", "top_tags", "original_publication_year", "ratings_count"]
    engine["meta_lookup"] = df[meta_cols].set_index("book_id").to_dict(orient="index")
    engine["hybrid"].books_df = df
    engine["hybrid"].book_meta = df.set_index("book_id")[["title", "authors", "image_url", "average_rating"]].to_dict("index")
    engine["hybrid"].all_book_ids = df["book_id"].values.astype(int)


def sync_user_cbf_profile(user_id: int, engine: Dict[str, Any]) -> None:
    """
    Build or refresh live TF-IDF user taste centroid combining:
    1. User's explicitly positive rated books (rating >= 4.0) from SQLite
    2. User's onboarding preferences (favourite genres, authors, categories, interests)
    """
    cbf_model: ContentBasedRecommender = engine["cbf_model"]
    high_bids, high_ratings = get_user_high_rated_books(user_id, min_rating=4.0, db_path=DB_PATH)

    rating_vec = None
    if high_bids:
        rating_vec = cbf_model.build_profile_from_books(high_bids, high_ratings)

    pref_vec = None
    if int(user_id) >= 100001 and cbf_model.vectorizer is not None:
        profile = get_user_profile_and_prefs(user_id, db_path=DB_PATH)
        if profile and profile.get("preferences"):
            p = profile["preferences"]
            pref_tokens = " ".join(
                p.get("favourite_genres", [])
                + p.get("favourite_authors", [])
                + p.get("preferred_categories", [])
                + p.get("reading_interests", [])
            ).strip()
            if pref_tokens:
                sp_vec = cbf_model.vectorizer.transform([pref_tokens])
                sp_norm = normalize(sp_vec, norm="l2", axis=1)
                arr = np.asarray(sp_norm.todense(), dtype=np.float32).ravel()
                if np.linalg.norm(arr) > 0:
                    pref_vec = arr

    if rating_vec is not None and pref_vec is not None:
        combined = (0.75 * rating_vec) + (0.25 * pref_vec)
        nrm = np.linalg.norm(combined)
        cbf_model.user_profiles[int(user_id)] = (combined / nrm) if nrm > 0 else rating_vec
    elif rating_vec is not None:
        cbf_model.user_profiles[int(user_id)] = rating_vec
    elif pref_vec is not None:
        cbf_model.user_profiles[int(user_id)] = pref_vec


def top_cbf_terms_for_user(user_id: int, engine: Dict[str, Any], top_n: int = 6) -> List[str]:
    """Extract highest-weighted TF-IDF tokens driving user's taste vector."""
    cbf_model = engine["cbf_model"]
    vec = cbf_model.user_profiles.get(int(user_id))
    if vec is None or cbf_model.vectorizer is None:
        return []
    feature_names = cbf_model.vectorizer.get_feature_names_out()
    top_idx = np.argsort(-vec)[:top_n]
    return [str(feature_names[i]) for i in top_idx if vec[i] > 0]


def compute_human_reason_and_source(row: pd.Series) -> tuple[str, str]:
    """Translate CF, CBF, and BEH score strengths into a reader-friendly explanation & source label."""
    cf_v = float(row.get("cf", 0.0) or 0.0)
    cbf_v = float(row.get("cbf", 0.0) or 0.0)
    beh_v = float(row.get("beh", 0.0) or 0.0)
    tags_raw = str(row.get("top_tags", "") or "").lower()

    genre_label = "fiction"
    for candidate in ["fantasy", "science fiction", "sci fi", "mystery", "romance", "classics", "psychology", "history"]:
        if candidate in tags_raw:
            genre_label = "science fiction" if candidate == "sci fi" else candidate
            break

    if cbf_v >= cf_v and cbf_v >= beh_v and cbf_v > 0.15:
        return f"Because you enjoy {genre_label}.", "Content-Based Filtering"
    if beh_v > cf_v and beh_v > cbf_v:
        return "Based on your recent reading activity.", "User Behaviour Analytics"
    if cf_v > 0.15:
        return "Readers with similar interests enjoyed this book.", "Collaborative Filtering"
    return f"Popular with readers who love {genre_label}.", "Hybrid Popularity Fallback"


def enrich_recommendations(recs_df: pd.DataFrame, meta_lookup: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach tags, publication year, ratings count, human reason, and source attribution."""
    if recs_df.empty:
        return []
    recs_df = recs_df.copy()
    recs_df["top_tags"] = recs_df["book_id"].map(lambda bid: meta_lookup.get(int(bid), {}).get("top_tags", ""))
    recs_df["original_publication_year"] = recs_df["book_id"].map(
        lambda bid: meta_lookup.get(int(bid), {}).get("original_publication_year", None)
    )
    recs_df["ratings_count"] = recs_df["book_id"].map(
        lambda bid: meta_lookup.get(int(bid), {}).get("ratings_count", 0)
    )
    reasons_sources = recs_df.apply(compute_human_reason_and_source, axis=1)
    recs_df["reason"] = [rs[0] for rs in reasons_sources]
    recs_df["source"] = [rs[1] for rs in reasons_sources]
    return sanitize_records(recs_df)

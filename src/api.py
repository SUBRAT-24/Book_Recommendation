"""
Backend REST API & Web App Host for Hybrid Book Recommendation System.
Built with FastAPI.
Exposes endpoints for books catalog, personalized recommendations, user history,
cold-start onboarding, real-time event logging, trending velocity, evaluation metrics,
and serves the animated interactive Web Frontend at `/`.
"""
import math
import os
import sqlite3
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional, Any

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    CF_MODEL_PATH,
    CBF_MODEL_PATH,
    BEHAVIOUR_MODEL_PATH,
    POPULARITY_MODEL_PATH,
    HYBRID_CONFIG_PATH,
    PROCESSED_BOOKS_PATH,
    RAW_BOOKS_PATH,
    EVALUATION_RESULTS_PATH,
    FIGURES_DIR,
    DB_PATH
)
from src.cf import CollaborativeFilteringRecommender
from src.cbf import ContentBasedRecommender
from src.behaviour import BehaviourAnalyticsEngine
from src.popularity import PopularityBaseline
from src.hybrid import HybridRecommender
from src.db import (
    get_connection,
    get_user_events,
    get_user_rated_books,
    ensure_users_table,
    create_user_account,
    authenticate_user,
    upsert_user_rating,
    get_user_high_rated_books,
    add_book_review,
    get_book_reviews,
)

FRONTEND_DIR = Path(ROOT_PATH) / "frontend"

# Global in-memory engine state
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
    """Lazy initialize and cache recommender models with instant loading."""
    if not ENGINE:
        print("Initializing Recommender API Engine...", flush=True)
        books_df = pd.read_parquet(PROCESSED_BOOKS_PATH)

        cf_model = CollaborativeFilteringRecommender.load(CF_MODEL_PATH)
        cbf_model = ContentBasedRecommender.load(CBF_MODEL_PATH)
        pop_model = joblib.load(POPULARITY_MODEL_PATH)
        beh_engine = BehaviourAnalyticsEngine.load(path=BEHAVIOUR_MODEL_PATH, db_path=DB_PATH)

        tuned_weights = joblib.load(HYBRID_CONFIG_PATH) if os.path.exists(HYBRID_CONFIG_PATH) else {
            "alpha": 0.70, "beta": 0.20, "gamma": 0.10
        }

        hybrid = HybridRecommender(
            cf_model=cf_model,
            cbf_model=cbf_model,
            beh_engine=beh_engine,
            popularity_model=pop_model,
            books_df=books_df,
            user_rated_dict={},  # Uses fast indexed SQLite on demand
            default_alpha=tuned_weights["alpha"],
            default_beta=tuned_weights["beta"],
            default_gamma=tuned_weights["gamma"]
        )

        # Build fast lookup metadata map for enriching recommendations
        meta_cols = ["book_id", "top_tags", "original_publication_year", "ratings_count"]
        meta_lookup = books_df[meta_cols].set_index("book_id").to_dict(orient="index")

        # Load real rating star breakdown if raw books.csv is available
        rating_hist = {}
        if os.path.exists(RAW_BOOKS_PATH):
            raw_b = pd.read_csv(
                RAW_BOOKS_PATH,
                usecols=["book_id", "ratings_1", "ratings_2", "ratings_3", "ratings_4", "ratings_5", "language_code", "work_text_reviews_count"]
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


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Preload engine during server startup so initial HTTP requests are instantaneous."""
    get_engine()
    yield


app = FastAPI(
    title="BookVerse • Hybrid Book Recommendation API",
    description="Multi-signal recommendation API combining Collaborative Filtering, Content-Based Learning, and User Behaviour Analytics.",
    version="2.2.0",
    lifespan=lifespan
)

# Enable CORS for web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static directories if present
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
    if (FRONTEND_DIR / "static_data").exists():
        app.mount("/static_data", StaticFiles(directory=str(FRONTEND_DIR / "static_data")), name="static_data")
if FIGURES_DIR.exists():
    app.mount("/reports/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


# -------------------------------------------------------------
# Pydantic Request / Response Schemas
# -------------------------------------------------------------
class EventLogRequest(BaseModel):
    user_id: int = Field(..., description="User identifier")
    book_id: int = Field(..., description="Target book ID")
    event_type: str = Field(..., description="Type of event: view, click, wishlist, high_rating")


class ColdStartRequest(BaseModel):
    book_ids: List[int] = Field(..., min_length=1, description="List of book IDs the user selected")
    k: int = Field(10, ge=1, le=50, description="Number of recommendations")
    beta: float = Field(0.65, ge=0.0, le=1.0, description="Content weight")
    gamma: float = Field(0.35, ge=0.0, le=1.0, description="Behaviour trending weight")


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=40)
    display_name: str = Field(..., min_length=1, max_length=60)
    email: str = Field(..., min_length=3, max_length=120)
    password: str = Field(..., min_length=4, max_length=128)
    onboarding_books: List[int] = Field(default_factory=list, description="Starter liked books")


class LoginRequest(BaseModel):
    identifier: Optional[str] = Field(None, description="Username or email")
    password: Optional[str] = Field(None, description="Account password")
    reader_id: Optional[int] = Field(None, description="Optional Goodbooks dataset reader ID")


class RatingRequest(BaseModel):
    user_id: int = Field(..., description="User identifier")
    book_id: int = Field(..., description="Book ID")
    rating: float = Field(..., ge=1.0, le=5.0, description="Rating from 1.0 to 5.0")


class ReviewRequest(BaseModel):
    user_id: int = Field(..., description="User identifier")
    book_id: int = Field(..., description="Book ID")
    author_name: str = Field(..., min_length=1, max_length=60)
    rating: float = Field(..., ge=1.0, le=5.0)
    comment: str = Field(..., min_length=2, max_length=1000)


# -------------------------------------------------------------
# Frontend Entrypoint
# -------------------------------------------------------------
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_frontend():
    """Serve the animated interactive Web Frontend."""
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return HTMLResponse("<h1>BookMind AI API Running</h1><p>Visit <a href='/docs'>/docs</a> for API documentation.</p>")


@app.get("/styles.css", include_in_schema=False)
def serve_styles():
    return FileResponse(str(FRONTEND_DIR / "styles.css"), media_type="text/css")


@app.get("/app.js", include_in_schema=False)
def serve_app_js():
    return FileResponse(str(FRONTEND_DIR / "app.js"), media_type="application/javascript")


# -------------------------------------------------------------
# API Endpoints
# -------------------------------------------------------------
@app.get("/api/health")
def health_check():
    """Health check and system status."""
    engine = get_engine()
    return {
        "status": "healthy",
        "models_loaded": {
            "cf": engine["cf_model"] is not None,
            "cbf": engine["cbf_model"] is not None,
            "behaviour": engine["beh_engine"] is not None,
            "popularity": engine["pop_model"] is not None,
            "hybrid": engine["hybrid"] is not None
        },
        "total_books": len(engine["books_df"]),
        "tuned_weights": engine["tuned_weights"]
    }


@app.get("/api/users/samples")
def get_sample_users():
    """Return curated sample reader profiles with rating counts and favorite genres."""
    sample_ids = [1, 9, 35, 42, 100, 200, 382, 500, 1000]
    conn = get_connection(DB_PATH)
    profiles = []
    for uid in sample_ids:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*), AVG(rating) FROM ratings WHERE user_id = ?", (uid,))
        cnt, avg_r = cur.fetchone()
        cur.execute(
            "SELECT b.top_tags FROM ratings r JOIN books b ON r.book_id = b.book_id "
            "WHERE r.user_id = ? AND r.rating >= 4 ORDER BY r.rating DESC LIMIT 5",
            (uid,)
        )
        tag_rows = cur.fetchall()
        tags = []
        for tr in tag_rows:
            if tr[0]:
                tags.extend([t.strip() for t in str(tr[0]).split(",")[:2]])
        top_genres = list(dict.fromkeys([t for t in tags if t]))[:3]
        profiles.append({
            "user_id": uid,
            "ratings_count": int(cnt or 0),
            "avg_rating": round(float(avg_r or 0.0), 2),
            "top_genres": top_genres
        })
    conn.close()
    return {"users": profiles}


@app.get("/api/users/{user_id}/history")
def get_user_history(user_id: int, limit: int = Query(15, ge=1, le=50)):
    """Retrieve a user's reading/rating history and recent behaviour events."""
    limit_num = limit if isinstance(limit, int) else 15
    conn = get_connection(DB_PATH)
    ratings_df = pd.read_sql_query(
        "SELECT r.book_id, b.title, b.authors, r.rating, b.average_rating, b.image_url, b.top_tags "
        "FROM ratings r JOIN books b ON r.book_id = b.book_id "
        "WHERE r.user_id = ? ORDER BY r.rating DESC LIMIT ?",
        conn, params=(int(user_id), limit_num)
    )
    events_df = pd.read_sql_query(
        "SELECT e.event_id, e.book_id, b.title, b.authors, b.image_url, b.average_rating, b.top_tags, "
        "e.event_type, e.weight, e.timestamp, e.days_ago, e.is_simulated "
        "FROM events e LEFT JOIN books b ON e.book_id = b.book_id "
        "WHERE e.user_id = ? ORDER BY e.is_simulated ASC, e.days_ago ASC, e.event_id DESC LIMIT 40",
        conn, params=(int(user_id),)
    )
    conn.close()
    rated_count = len(get_user_rated_books(user_id))

    fav_df = events_df[events_df["event_type"] == "wishlist"].drop_duplicates(subset=["book_id"]).head(12)
    view_df = events_df[events_df["event_type"].isin(["view", "click"])].drop_duplicates(subset=["book_id"]).head(12)

    return {
        "user_id": user_id,
        "total_rated": rated_count,
        "ratings": sanitize_records(ratings_df),
        "favorites": sanitize_records(fav_df),
        "recently_viewed": sanitize_records(view_df),
        "recent_events": sanitize_records(events_df.head(15))
    }


@app.get("/api/books/gateway")
def get_gateway_books():
    """Return curated popular books across genres for the Cold-Start Taste Studio."""
    engine = get_engine()
    df = engine["books_df"]
    gateway_ids = [1, 2, 3, 4, 10, 11, 17, 24, 25, 47, 84, 100, 150, 26, 33, 5]
    sub = df[df["book_id"].isin(gateway_ids)].copy()
    return {"books": sanitize_records(sub)}


@app.get("/api/books")
def search_books(
    q: Optional[str] = Query(None, description="Search query across title or author"),
    genre: Optional[str] = Query(None, description="Filter by genre tag"),
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100)
):
    """Search and filter books catalog with pagination."""
    engine = get_engine()
    df = engine["books_df"]

    q_str = q if isinstance(q, str) else None
    genre_str = genre if isinstance(genre, str) else None
    page_num = page if isinstance(page, int) else 1
    limit_num = limit if isinstance(limit, int) else 20

    if q_str and q_str.strip():
        term = q_str.strip().lower()
        mask = df["title"].str.lower().str.contains(term, na=False) | df["authors"].str.lower().str.contains(term, na=False)
        df = df[mask]

    if genre_str and genre_str.strip() and genre_str.strip().lower() not in {"all", "all books"}:
        g_norm = genre_str.strip().lower()
        genre_patterns = {
            "science fiction": r"science fiction|sci fi|dystopian",
            "science-fiction": r"science fiction|sci fi|dystopian",
            "self-development": r"self help|personal development|psychology|motivational",
            "self development": r"self help|personal development|psychology|motivational",
            "technology": r"\btechnology\b|\btech\b|computer|programming|software|engineering",
        }
        pattern = genre_patterns.get(g_norm, g_norm.replace("-", " "))
        df = df[df["top_tags"].str.lower().str.contains(pattern, na=False, regex=True)]

    total_count = len(df)
    start_idx = (page_num - 1) * limit_num
    end_idx = start_idx + limit_num
    page_items = sanitize_records(df.iloc[start_idx:end_idx])

    return {
        "total": total_count,
        "page": page_num,
        "limit": limit_num,
        "books": page_items
    }


@app.get("/api/books/{book_id}")
def get_book_details(book_id: int):
    """Retrieve detailed book metadata and similar books."""
    engine = get_engine()
    df = engine["books_df"]
    book_row = df[df["book_id"] == book_id]
    if book_row.empty:
        raise HTTPException(status_code=404, detail=f"Book ID {book_id} not found.")

    book_info = sanitize_records(book_row)[0]
    hist_raw = engine.get("rating_hist", {}).get(book_id, {})
    rating_histogram = {
        "5": int(hist_raw.get("ratings_5", 0) or 0),
        "4": int(hist_raw.get("ratings_4", 0) or 0),
        "3": int(hist_raw.get("ratings_3", 0) or 0),
        "2": int(hist_raw.get("ratings_2", 0) or 0),
        "1": int(hist_raw.get("ratings_1", 0) or 0),
    } if hist_raw else None

    # Get CF similar books preserving score order
    cf_sims = engine["cf_model"].similar_items(book_id, k=6)
    cbf_sims = engine["cbf_model"].similar_books(book_id, k=6)

    def build_similar_list(sim_pairs):
        if not sim_pairs:
            return []
        sim_map = {bid: round(float(sc), 4) for bid, sc in sim_pairs}
        bids = [bid for bid, _ in sim_pairs]
        sub = df[df["book_id"].isin(bids)][["book_id", "title", "authors", "image_url", "average_rating", "top_tags", "original_publication_year"]].copy()
        sub["similarity"] = sub["book_id"].map(sim_map)
        sub = sub.sort_values("similarity", ascending=False)
        return sanitize_records(sub)

    reviews = get_book_reviews(book_id, db_path=DB_PATH)

    return {
        "book": book_info,
        "rating_histogram": rating_histogram,
        "reviews": reviews,
        "collaborative_similar_books": build_similar_list(cf_sims),
        "content_similar_books": build_similar_list(cbf_sims)
    }


def _compute_human_reason(row: pd.Series) -> str:
    """Translate CF, CBF, and BEH score strengths into a reader-friendly explanation."""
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
        return f"Because you enjoy {genre_label}."
    if beh_v > cf_v and beh_v > cbf_v:
        return "Based on your recent reading activity."
    if cf_v > 0.15:
        return "Readers with similar interests enjoyed this book."
    return f"Popular with readers who love {genre_label}."


def _enrich_recommendations(recs_df: pd.DataFrame, meta_lookup: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach tags, publication year, ratings count, and reader-friendly reason."""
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
    recs_df["reason"] = recs_df.apply(_compute_human_reason, axis=1)
    return sanitize_records(recs_df)


def _sync_user_cbf_profile(user_id: int, engine: Dict[str, Any]) -> None:
    """Rebuild live TF-IDF user profile centroid in memory from SQLite ratings >= 4.0."""
    cbf_model = engine["cbf_model"]
    high_bids, high_ratings = get_user_high_rated_books(user_id, min_rating=4.0, db_path=DB_PATH)
    if high_bids:
        cbf_model.user_profiles[int(user_id)] = cbf_model.build_profile_from_books(high_bids, high_ratings)


def _top_cbf_terms_for_user(user_id: int, engine: Dict[str, Any], top_n: int = 6) -> List[str]:
    """Extract highest-weighted semantic TF-IDF tokens driving user's taste centroid."""
    cbf_model = engine["cbf_model"]
    vec = cbf_model.user_profiles.get(int(user_id))
    if vec is None or cbf_model.vectorizer is None:
        return []
    feature_names = cbf_model.vectorizer.get_feature_names_out()
    top_idx = np.argsort(-vec)[:top_n]
    return [str(feature_names[i]) for i in top_idx if vec[i] > 0]


@app.post("/api/auth/register")
def register_user(payload: RegisterRequest):
    """Create a real reader account in SQLite and initialize ML taste centroid."""
    engine = get_engine()
    try:
        user = create_user_account(
            username=payload.username,
            display_name=payload.display_name,
            email=payload.email,
            password=payload.password,
            db_path=DB_PATH,
        )
    except sqlite3.IntegrityError:
        raise HTTPException(status_code=409, detail="Username or email already exists.")

    uid = user["user_id"]
    for bid in payload.onboarding_books[:5]:
        upsert_user_rating(uid, int(bid), 5.0, db_path=DB_PATH)
        engine["beh_engine"].log_event(uid, int(bid), "high_rating")
    if payload.onboarding_books:
        _sync_user_cbf_profile(uid, engine)

    return {
        "status": "registered",
        "user": {
            **user,
            "account_type": "registered",
            "ratings_count": len(payload.onboarding_books[:5]),
            "top_taste_terms": _top_cbf_terms_for_user(uid, engine),
        },
    }


@app.post("/api/auth/login")
def login_user(payload: LoginRequest):
    """Sign in via registered credentials or Goodbooks Reader ID."""
    engine = get_engine()
    if payload.reader_id is not None:
        uid = int(payload.reader_id)
        rated = get_user_rated_books(uid, db_path=DB_PATH)
        if not rated and uid not in engine["cf_model"].user2idx:
            raise HTTPException(status_code=404, detail=f"Reader ID #{uid} not found in dataset.")
        return {
            "status": "authenticated",
            "user": {
                "user_id": uid,
                "username": f"reader_{uid}",
                "display_name": f"Goodbooks Reader #{uid}",
                "account_type": "dataset_reader",
                "ratings_count": len(rated),
                "top_taste_terms": _top_cbf_terms_for_user(uid, engine),
            },
        }

    if not payload.identifier or not payload.password:
        raise HTTPException(status_code=400, detail="Provide username/email and password, or a reader_id.")

    user = authenticate_user(payload.identifier, payload.password, db_path=DB_PATH)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid username/email or password.")

    uid = user["user_id"]
    _sync_user_cbf_profile(uid, engine)
    rated = get_user_rated_books(uid, db_path=DB_PATH)
    return {
        "status": "authenticated",
        "user": {
            **user,
            "account_type": "registered",
            "ratings_count": len(rated),
            "top_taste_terms": _top_cbf_terms_for_user(uid, engine),
        },
    }


@app.post("/api/ratings")
def submit_user_rating(payload: RatingRequest):
    """Save a live 1-5 star rating in SQLite and immediately adapt CBF + BEH ML profiles."""
    engine = get_engine()
    upsert_user_rating(payload.user_id, payload.book_id, payload.rating, db_path=DB_PATH)
    event_type = "high_rating" if payload.rating >= 4.0 else "click"
    event_id = engine["beh_engine"].log_event(payload.user_id, payload.book_id, event_type)
    _sync_user_cbf_profile(payload.user_id, engine)
    rated = get_user_rated_books(payload.user_id, db_path=DB_PATH)
    return {
        "status": "saved",
        "user_id": payload.user_id,
        "book_id": payload.book_id,
        "rating": payload.rating,
        "event_id": event_id,
        "total_rated": len(rated),
        "top_taste_terms": _top_cbf_terms_for_user(payload.user_id, engine),
    }


@app.post("/api/reviews")
def submit_book_review(payload: ReviewRequest):
    """Save a written reader review + star rating in SQLite and update user ML models."""
    engine = get_engine()
    review = add_book_review(
        user_id=payload.user_id,
        book_id=payload.book_id,
        author_name=payload.author_name,
        rating=payload.rating,
        comment=payload.comment,
        db_path=DB_PATH,
    )
    event_type = "high_rating" if payload.rating >= 4.0 else "click"
    engine["beh_engine"].log_event(payload.user_id, payload.book_id, event_type)
    _sync_user_cbf_profile(payload.user_id, engine)
    return {"status": "published", "review": review}


@app.get("/api/recommendations/user/{user_id}")
def get_user_recommendations(
    user_id: int,
    k: int = Query(10, ge=1, le=50),
    alpha: Optional[float] = Query(None, ge=0.0, le=1.0),
    beta: Optional[float] = Query(None, ge=0.0, le=1.0),
    gamma: Optional[float] = Query(None, ge=0.0, le=1.0)
):
    """Get personalized hybrid recommendations for a known or new user with live ML trace."""
    t0 = time.perf_counter()
    engine = get_engine()
    hybrid = engine["hybrid"]

    k_num = k if isinstance(k, int) else 10
    a = alpha if isinstance(alpha, (int, float)) else None
    b = beta if isinstance(beta, (int, float)) else None
    g = gamma if isinstance(gamma, (int, float)) else None

    weights = None
    if a is not None and b is not None and g is not None:
        weights = {"alpha": float(a), "beta": float(b), "gamma": float(g)}

    _sync_user_cbf_profile(user_id, engine)
    recs_df = hybrid.recommend(user_id=user_id, k=k_num, weights=weights, exclude_rated=True)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    cf_active = user_id in engine["cf_model"].user2idx
    cbf_active = user_id in engine["cbf_model"].user_profiles
    return {
        "user_id": user_id,
        "k": k_num,
        "algorithm_trace": {
            "cf_active": cf_active,
            "cf_algorithm": "Truncated SVD (50 latent factors)" if cf_active else "Inactive (New User -> alpha=0)",
            "cbf_active": cbf_active,
            "cbf_algorithm": "TF-IDF Cosine Centroid (6,960 vocab)" if cbf_active else "Global Mean Fallback",
            "beh_algorithm": "Exponential Time Decay (t1/2=30d) + 14d Momentum",
            "latency_ms": latency_ms,
            "top_taste_terms": _top_cbf_terms_for_user(user_id, engine),
        },
        "recommendations": _enrich_recommendations(recs_df, engine["meta_lookup"])
    }


@app.post("/api/recommendations/cold-start")
def get_cold_start_recommendations(payload: ColdStartRequest):
    """Get instant recommendations for a new user based on 1-5 selected onboarding books."""
    engine = get_engine()
    hybrid = engine["hybrid"]

    b_w = payload.beta if (payload.beta + payload.gamma) > 0 else 0.65
    g_w = payload.gamma if (payload.beta + payload.gamma) > 0 else 0.35

    cold_recs = hybrid.recommend(
        user_id=99999999,
        k=payload.k,
        weights={"alpha": 0.0, "beta": b_w, "gamma": g_w},
        onboarding_books=payload.book_ids,
        exclude_rated=True
    )
    return {
        "onboarding_books": payload.book_ids,
        "k": payload.k,
        "recommendations": _enrich_recommendations(cold_recs, engine["meta_lookup"])
    }


@app.post("/api/events")
def log_user_event(payload: EventLogRequest):
    """Log an interaction event (view, click, wishlist) in real time."""
    engine = get_engine()
    beh_engine = engine["beh_engine"]

    valid_events = {"view", "click", "wishlist", "high_rating"}
    if payload.event_type not in valid_events:
        raise HTTPException(status_code=400, detail=f"Invalid event_type. Must be one of {valid_events}")

    event_id = beh_engine.log_event(
        user_id=payload.user_id,
        book_id=payload.book_id,
        event_type=payload.event_type
    )
    return {
        "status": "success",
        "event_id": event_id,
        "user_id": payload.user_id,
        "book_id": payload.book_id,
        "event_type": payload.event_type,
        "new_trending_score": round(float(beh_engine.trending_scores.get(int(payload.book_id), 0.0)), 2)
    }


@app.get("/api/trending")
def get_trending(k: int = Query(10, ge=1, le=50)):
    """Retrieve top trending books based on 14-day exponential decayed momentum."""
    engine = get_engine()
    beh = engine["beh_engine"]
    df = engine["books_df"]

    k_num = k if isinstance(k, int) else 10
    trending_pairs = beh.get_trending_books(k=k_num)
    bids = [p[0] for p in trending_pairs]
    scores_dict = dict(trending_pairs)

    trending_df = df[df["book_id"].isin(bids)].copy()
    trending_df["trending_score"] = trending_df["book_id"].map(scores_dict)
    trending_df = trending_df.sort_values("trending_score", ascending=False)

    cols = ["book_id", "title", "authors", "average_rating", "image_url", "top_tags", "original_publication_year", "trending_score"]
    return {
        "k": k_num,
        "trending_books": sanitize_records(trending_df[cols])
    }


@app.get("/api/metrics")
def get_metrics():
    """Retrieve full evaluation and benchmarking metrics safely serialized."""
    if not os.path.exists(EVALUATION_RESULTS_PATH):
        raise HTTPException(status_code=404, detail="Evaluation results not yet generated.")
    results = pd.read_csv(EVALUATION_RESULTS_PATH)
    return {
        "results": sanitize_records(results)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)

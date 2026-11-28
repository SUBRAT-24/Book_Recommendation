"""
Ratings, Reviews, Wishlist, Interaction Tracking, and User Analytics Routes (`/api`).
Enforces strict JWT user isolation on personal wishlists, ratings, and dashboard analytics.
"""
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from src.auth_utils import get_optional_current_user, require_current_user
from src.config import DB_PATH
from src.db import (
    add_book_review,
    get_connection,
    get_user_rated_books,
    upsert_user_rating,
)
from src.db_ops import (
    add_book_to_wishlist,
    get_user_dashboard_analytics,
    get_user_wishlist_books,
    record_user_interaction,
    remove_book_from_wishlist,
)
from src.engine_state import get_engine, sanitize_records, sync_user_cbf_profile, top_cbf_terms_for_user

router = APIRouter(prefix="/api", tags=["Interactions & Analytics"])


class RatingRequest(BaseModel):
    user_id: Optional[int] = None
    book_id: int
    rating: float = Field(..., ge=1.0, le=5.0)


class ReviewRequest(BaseModel):
    user_id: Optional[int] = None
    book_id: int
    author_name: Optional[str] = Field(None, max_length=80)
    rating: float = Field(..., ge=1.0, le=5.0)
    comment: str = Field(..., min_length=2, max_length=1500)


class WishlistRequest(BaseModel):
    book_id: int


class InteractionRequest(BaseModel):
    user_id: Optional[int] = None
    book_id: int
    event_type: str = Field(..., description="view, click, search, wishlist, rating, review, high_rating")
    metadata_text: Optional[str] = None


# -------------------------------------------------------------
# Ratings & Reviews
# -------------------------------------------------------------
@router.post("/ratings")
def submit_rating(
    payload: RatingRequest,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
    """Save or update a 1-5 star rating, preventing duplicates per (user_id, book_id)."""
    if isinstance(current_user, dict):
        uid = current_user["user_id"]
    elif payload.user_id is not None and payload.user_id < 100001:
        uid = int(payload.user_id)
    else:
        raise HTTPException(status_code=401, detail="Authentication required to submit ratings.")

    engine = get_engine()
    upsert_user_rating(uid, payload.book_id, payload.rating, db_path=DB_PATH)
    # Only ratings >= 4.0 act as strong positive high_rating signals; lower ratings use cautious 'rating' signal
    event_type = "high_rating" if payload.rating >= 4.0 else "rating"
    event_id = record_user_interaction(uid, payload.book_id, event_type, metadata_text=f"{payload.rating}★", db_path=DB_PATH)
    if payload.rating >= 4.0:
        engine["beh_engine"].log_event(uid, payload.book_id, "high_rating")

    sync_user_cbf_profile(uid, engine)
    rated = get_user_rated_books(uid, db_path=DB_PATH)
    return {
        "status": "saved",
        "user_id": uid,
        "book_id": payload.book_id,
        "rating": payload.rating,
        "event_id": event_id,
        "total_rated": len(rated),
        "top_taste_terms": top_cbf_terms_for_user(uid, engine),
    }


@router.get("/ratings/{book_id}")
def get_book_ratings(
    book_id: int,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
    """Retrieve book community rating summary and optional authenticated user's rating."""
    engine = get_engine()
    df = engine["books_df"]
    row = df[df["book_id"] == book_id]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Book {book_id} not found.")
    book = sanitize_records(row)[0]

    my_rating = None
    if isinstance(current_user, dict):
        conn = get_connection(DB_PATH)
        cur = conn.cursor()
        cur.execute("SELECT rating FROM ratings WHERE user_id = ? AND book_id = ?", (current_user["user_id"], book_id))
        r = cur.fetchone()
        conn.close()
        if r:
            my_rating = float(r[0])

    return {
        "book_id": book_id,
        "average_rating": book["average_rating"],
        "ratings_count": book["ratings_count"],
        "user_rating": my_rating,
    }


@router.post("/reviews")
def submit_review(
    payload: ReviewRequest,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
    """Save a written reader review & rating and update recommendation models."""
    if isinstance(current_user, dict):
        uid = current_user["user_id"]
        author_name = payload.author_name or current_user.get("username") or "BookVerse Reader"
    elif payload.user_id is not None and payload.user_id < 100001:
        uid = int(payload.user_id)
        author_name = payload.author_name or f"Reader #{uid}"
    else:
        raise HTTPException(status_code=401, detail="Authentication required to publish reviews.")

    review = add_book_review(
        user_id=uid,
        book_id=payload.book_id,
        author_name=author_name,
        rating=payload.rating,
        comment=payload.comment,
        db_path=DB_PATH,
    )
    engine = get_engine()
    record_user_interaction(uid, payload.book_id, "review", metadata_text=f"{payload.rating}★", db_path=DB_PATH)
    engine["beh_engine"].log_event(uid, payload.book_id, "wishlist" if payload.rating >= 4 else "click")
    sync_user_cbf_profile(uid, engine)
    return {"status": "published", "review": review}


# -------------------------------------------------------------
# Wishlist (Strictly Authenticated & Private per User)
# -------------------------------------------------------------
@router.get("/wishlist")
def get_wishlist(current_user: Dict[str, Any] = Depends(require_current_user)):
    """Retrieve only the currently authenticated user's wishlist books."""
    items = get_user_wishlist_books(current_user["user_id"], db_path=DB_PATH)
    return {"user_id": current_user["user_id"], "total": len(items), "books": items}


@router.post("/wishlist")
def add_wishlist(
    payload: WishlistRequest,
    current_user: Dict[str, Any] = Depends(require_current_user),
):
    """Add a book to the authenticated user's wishlist (duplicate-safe)."""
    uid = current_user["user_id"]
    try:
        created, wid = add_book_to_wishlist(uid, payload.book_id, db_path=DB_PATH)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    if created:
        engine = get_engine()
        record_user_interaction(uid, payload.book_id, "wishlist", db_path=DB_PATH)
        engine["beh_engine"].log_event(uid, payload.book_id, "wishlist")

    return {"status": "added" if created else "already_exists", "wishlist_id": wid, "book_id": payload.book_id}


@router.delete("/wishlist/{book_id}")
def delete_wishlist(
    book_id: int,
    current_user: Dict[str, Any] = Depends(require_current_user),
):
    """Remove a book exclusively from the authenticated user's wishlist."""
    removed = remove_book_from_wishlist(current_user["user_id"], book_id, db_path=DB_PATH)
    if not removed:
        raise HTTPException(status_code=404, detail="Book not found in your wishlist.")
    return {"status": "removed", "book_id": book_id}


# -------------------------------------------------------------
# Interactions / Behaviour Tracking
# -------------------------------------------------------------
def _handle_interaction(uid: int, bid: int, event_type: str, metadata_text: Optional[str]):
    valid_events = {"view", "click", "search", "wishlist", "rating", "review", "high_rating"}
    if event_type not in valid_events:
        raise HTTPException(status_code=400, detail=f"Invalid event_type. Must be one of {sorted(valid_events)}")
    engine = get_engine()
    eid = record_user_interaction(uid, bid, event_type, metadata_text=metadata_text, db_path=DB_PATH)
    if event_type in {"view", "click", "wishlist", "high_rating"}:
        engine["beh_engine"].log_event(uid, bid, event_type)
    return {
        "status": "success",
        "event_id": eid,
        "user_id": uid,
        "book_id": bid,
        "event_type": event_type,
        "new_trending_score": round(float(engine["beh_engine"].trending_scores.get(int(bid), 0.0)), 2),
    }


@router.post("/interactions")
def track_interaction(
    payload: InteractionRequest,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
    """Record behavioural interaction (view, click, search, wishlist, rating, review)."""
    uid = current_user["user_id"] if isinstance(current_user, dict) else int(payload.user_id or 1)
    return _handle_interaction(uid, payload.book_id, payload.event_type, payload.metadata_text)


@router.post("/events")
def log_user_event_legacy(
    payload: InteractionRequest,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
    """Preserved interaction event logging endpoint."""
    uid = int(payload.user_id) if payload.user_id is not None else (current_user["user_id"] if isinstance(current_user, dict) else 1)
    return _handle_interaction(uid, payload.book_id, payload.event_type, payload.metadata_text)


# -------------------------------------------------------------
# User Analytics Routes (Strictly User-Scoped & Real DB Data)
# -------------------------------------------------------------
@router.get("/analytics/dashboard")
def analytics_dashboard(current_user: Dict[str, Any] = Depends(require_current_user)):
    """Return personalized dashboard stats, favourites, recently viewed & activity from SQLite."""
    return get_user_dashboard_analytics(current_user["user_id"], db_path=DB_PATH)


@router.get("/analytics/genres")
def analytics_genres(current_user: Dict[str, Any] = Depends(require_current_user)):
    """Return user's genre interaction distribution for charts."""
    data = get_user_dashboard_analytics(current_user["user_id"], db_path=DB_PATH)
    return {"user_id": current_user["user_id"], "genres": data["favourite_genres"]}


@router.get("/analytics/activity")
def analytics_activity(current_user: Dict[str, Any] = Depends(require_current_user)):
    """Return user's searched authors, most viewed books, rating & interaction breakdowns."""
    data = get_user_dashboard_analytics(current_user["user_id"], db_path=DB_PATH)
    return {
        "user_id": current_user["user_id"],
        "most_searched_authors": data["most_searched_authors"],
        "most_viewed_books": data["most_viewed_books"],
        "rating_distribution": data["rating_distribution"],
        "interaction_breakdown": data["interaction_breakdown"],
        "recent_activity": data["recent_activity"],
    }


# -------------------------------------------------------------
# Preserved Sample Users & Isolated History Endpoint
# -------------------------------------------------------------
@router.get("/users/samples")
def get_sample_users():
    """Return curated sample Goodbooks reader profiles."""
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
            (uid,),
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
            "top_genres": top_genres,
        })
    conn.close()
    return {"users": profiles}


@router.get("/users/{user_id}/history")
def get_user_history(
    user_id: int,
    limit: int = Query(15, ge=1, le=50),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
    """Retrieve user reading history while protecting private registered user accounts."""
    if user_id >= 100001:
        if not isinstance(current_user, dict):
            raise HTTPException(status_code=401, detail="Authentication required.")
        if current_user["user_id"] != user_id and current_user.get("role") != "admin":
            raise HTTPException(status_code=403, detail="Access denied to another user's private history.")

    limit_num = limit if isinstance(limit, int) else 15
    conn = get_connection(DB_PATH)
    ratings_df = pd.read_sql_query(
        "SELECT r.book_id, b.title, b.authors, r.rating, b.average_rating, b.image_url, b.top_tags "
        "FROM ratings r JOIN books b ON r.book_id = b.book_id "
        "WHERE r.user_id = ? ORDER BY r.rating DESC LIMIT ?",
        conn, params=(int(user_id), limit_num),
    )
    events_df = pd.read_sql_query(
        "SELECT e.event_id, e.book_id, b.title, b.authors, b.image_url, b.average_rating, b.top_tags, "
        "e.event_type, e.weight, e.timestamp, e.days_ago, e.is_simulated "
        "FROM events e LEFT JOIN books b ON e.book_id = b.book_id "
        "WHERE e.user_id = ? ORDER BY e.is_simulated ASC, e.days_ago ASC, e.event_id DESC LIMIT 40",
        conn, params=(int(user_id),),
    )
    conn.close()
    rated_count = len(get_user_rated_books(user_id))
    wishlist_items = get_user_wishlist_books(user_id, db_path=DB_PATH) if user_id >= 100001 else []
    fav_df = events_df[events_df["event_type"] == "wishlist"].drop_duplicates(subset=["book_id"]).head(12)
    view_df = events_df[events_df["event_type"].isin(["view", "click"])].drop_duplicates(subset=["book_id"]).head(12)

    return {
        "user_id": user_id,
        "total_rated": rated_count,
        "ratings": sanitize_records(ratings_df),
        "favorites": wishlist_items or sanitize_records(fav_df),
        "recently_viewed": sanitize_records(view_df),
        "recent_events": sanitize_records(events_df.head(15)),
    }

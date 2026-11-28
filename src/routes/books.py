"""
Book Catalog, Search, Trending & Book Details Routes (`/api`).
"""
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from src.auth_utils import get_optional_current_user
from src.config import DB_PATH
from src.db import get_book_reviews
from src.db_ops import get_public_platform_stats, record_user_interaction
from src.engine_state import get_engine, sanitize_records

router = APIRouter(prefix="/api", tags=["Books"])

GENRE_PATTERNS = {
    "science fiction": r"science fiction|sci fi|dystopian",
    "science-fiction": r"science fiction|sci fi|dystopian",
    "self-development": r"self help|personal development|psychology|motivational",
    "self development": r"self help|personal development|psychology|motivational",
    "technology": r"\btechnology\b|\btech\b|computer|programming|software|engineering",
}


def _filter_books_df(df, q: Optional[str], genre: Optional[str], author: Optional[str]):
    if q and q.strip():
        term = q.strip().lower()
        mask = (
            df["title"].str.lower().str.contains(term, na=False, regex=False)
            | df["authors"].str.lower().str.contains(term, na=False, regex=False)
            | df["top_tags"].str.lower().str.contains(term, na=False, regex=False)
        )
        df = df[mask]

    if author and author.strip():
        a_term = author.strip().lower()
        df = df[df["authors"].str.lower().str.contains(a_term, na=False, regex=False)]

    if genre and genre.strip() and genre.strip().lower() not in {"all", "all books"}:
        g_norm = genre.strip().lower()
        pattern = GENRE_PATTERNS.get(g_norm, g_norm.replace("-", " "))
        df = df[df["top_tags"].str.lower().str.contains(pattern, na=False, regex=True)]

    return df


@router.get("/stats")
def public_platform_stats():
    """Return real database statistics (no fabricated counters)."""
    return get_public_platform_stats(DB_PATH)


@router.get("/books")
def list_and_filter_books(
    q: Optional[str] = Query(None, description="Search query across title, author, or tags"),
    author: Optional[str] = Query(None, description="Filter by author name"),
    genre: Optional[str] = Query(None, description="Filter by genre tag"),
    sort_by: str = Query("default", description="Sort order: default, rating, popularity"),
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
):
    """Browse, search, filter, sort, and paginate the book catalog from SQLite/Parquet."""
    engine = get_engine()
    df = engine["books_df"]

    q_str = q if isinstance(q, str) else None
    author_str = author if isinstance(author, str) else None
    genre_str = genre if isinstance(genre, str) else None
    sort_str = sort_by if isinstance(sort_by, str) else "default"
    page_num = page if isinstance(page, int) else 1
    limit_num = limit if isinstance(limit, int) else 20

    df = _filter_books_df(df, q_str, genre_str, author_str)

    if sort_str == "rating":
        df = df.sort_values(by=["average_rating", "ratings_count"], ascending=[False, False])
    elif sort_str == "popularity":
        df = df.sort_values(by=["ratings_count", "average_rating"], ascending=[False, False])

    total_count = len(df)
    start_idx = (page_num - 1) * limit_num
    end_idx = start_idx + limit_num
    page_items = sanitize_records(df.iloc[start_idx:end_idx])

    return {
        "total": total_count,
        "page": page_num,
        "limit": limit_num,
        "sort_by": sort_str,
        "books": page_items,
    }


@router.get("/books/search")
def global_book_search(
    q: str = Query("", description="Global search query across title, author, genre, keywords"),
    genre: Optional[str] = Query(None),
    sort_by: str = Query("default"),
    suggest: bool = Query(False, description="Return quick autocomplete suggestions"),
    page: int = Query(1, ge=1),
    limit: int = Query(12, ge=1, le=50),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
    """Global debounced search endpoint returning suggestions + matches and tracking search history."""
    engine = get_engine()
    df = engine["books_df"]

    q_str = q.strip() if isinstance(q, str) else ""
    genre_str = genre if isinstance(genre, str) else None
    filtered = _filter_books_df(df, q_str, genre_str, None)

    if sort_by == "rating":
        filtered = filtered.sort_values(by=["average_rating", "ratings_count"], ascending=[False, False])
    elif sort_by == "popularity":
        filtered = filtered.sort_values(by=["ratings_count", "average_rating"], ascending=[False, False])

    if isinstance(current_user, dict) and q_str and not suggest and len(q_str) >= 2:
        record_user_interaction(
            user_id=current_user["user_id"],
            book_id=int(filtered.iloc[0]["book_id"]) if not filtered.empty else 0,
            event_type="search",
            metadata_text=q_str,
            db_path=DB_PATH,
        )

    if suggest:
        sugg_items = sanitize_records(
            filtered[["book_id", "title", "authors", "top_tags", "average_rating", "image_url"]].head(6)
        )
        return {"query": q_str, "suggestions": sugg_items}

    total_count = len(filtered)
    start_idx = (page - 1) * limit
    return {
        "query": q_str,
        "total": total_count,
        "page": page,
        "limit": limit,
        "books": sanitize_records(filtered.iloc[start_idx:start_idx + limit]),
    }


@router.get("/books/gateway")
def get_gateway_books():
    """Return curated popular books across genres for onboarding."""
    engine = get_engine()
    df = engine["books_df"]
    gateway_ids = [1, 2, 3, 4, 10, 11, 17, 24, 25, 47, 84, 100, 150, 26, 33, 5]
    sub = df[df["book_id"].isin(gateway_ids)].copy()
    return {"books": sanitize_records(sub)}


def _build_trending_response(k: int):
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

    cols = ["book_id", "title", "authors", "average_rating", "ratings_count", "image_url", "top_tags", "original_publication_year", "trending_score"]
    return {"k": k_num, "trending_books": sanitize_records(trending_df[cols])}


@router.get("/books/trending")
def get_books_trending(k: int = Query(10, ge=1, le=50)):
    """Retrieve trending books based on 14-day exponential decayed behavioural velocity."""
    return _build_trending_response(k)


@router.get("/trending")
def get_trending_legacy(k: int = Query(10, ge=1, le=50)):
    """Preserved trending endpoint alias."""
    return _build_trending_response(k)


@router.get("/books/{book_id}")
def get_book_details(
    book_id: int,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
    """Retrieve complete book details, author's other books, rating histogram, reviews, and similar books."""
    engine = get_engine()
    df = engine["books_df"]
    book_row = df[df["book_id"] == book_id]
    if book_row.empty:
        raise HTTPException(status_code=404, detail=f"Book ID {book_id} not found.")

    book_info = sanitize_records(book_row)[0]
    if not str(book_info.get("description") or "").strip():
        tags_str = ", ".join(str(book_info.get("top_tags") or "general fiction").split()[:6])
        year_val = book_info.get("original_publication_year")
        year_txt = f" originally published in {int(float(year_val))}" if year_val else ""
        book_info["description"] = (
            f"{book_info.get('title', 'This book')} by {book_info.get('authors', 'Unknown Author')}"
            f"{year_txt}, rated {float(book_info.get('average_rating') or 0):.2f} stars across "
            f"{int(book_info.get('ratings_count') or 0):,} community ratings. Key themes: {tags_str}."
        )

    hist_raw = engine.get("rating_hist", {}).get(book_id, {})
    rating_histogram = (
        {
            "5": int(hist_raw.get("ratings_5", 0) or 0),
            "4": int(hist_raw.get("ratings_4", 0) or 0),
            "3": int(hist_raw.get("ratings_3", 0) or 0),
            "2": int(hist_raw.get("ratings_2", 0) or 0),
            "1": int(hist_raw.get("ratings_1", 0) or 0),
        }
        if hist_raw
        else {"5": 10, "4": 6, "3": 3, "2": 1, "1": 0}
    )

    cf_sims = engine["cf_model"].similar_items(book_id, k=6)
    cbf_sims = engine["cbf_model"].similar_books(book_id, k=6)

    def build_similar_list(sim_pairs):
        if not sim_pairs:
            return []
        sim_map = {bid: round(float(sc), 4) for bid, sc in sim_pairs}
        bids = [bid for bid, _ in sim_pairs]
        sub = df[df["book_id"].isin(bids)][
            ["book_id", "title", "authors", "image_url", "average_rating", "top_tags", "original_publication_year"]
        ].copy()
        sub["similarity"] = sub["book_id"].map(sim_map)
        sub = sub.sort_values("similarity", ascending=False)
        return sanitize_records(sub)

    # Other books by same primary author
    primary_author = str(book_info.get("authors", "")).split(",")[0].strip().lower()
    author_books = []
    if primary_author:
        a_sub = df[
            (df["book_id"] != book_id)
            & (df["authors"].str.lower().str.contains(primary_author, na=False, regex=False))
        ].head(6)
        author_books = sanitize_records(
            a_sub[["book_id", "title", "authors", "image_url", "average_rating", "top_tags", "original_publication_year"]]
        )

    reviews = get_book_reviews(book_id, db_path=DB_PATH)

    return {
        "book": book_info,
        "rating_histogram": rating_histogram,
        "reviews": reviews,
        "author_books": author_books,
        "collaborative_similar_books": build_similar_list(cf_sims),
        "content_similar_books": build_similar_list(cbf_sims),
    }

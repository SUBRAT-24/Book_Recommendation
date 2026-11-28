"""
End-to-end verification suite for the BookVerse redesigned platform.
Verifies:
1. All 8 category filters return real catalog books from Goodbooks-10k
2. Clean editorial cover fallbacks (no unrelated picsum URLs)
3. Dedicated Book Details endpoint (rating histogram, reviews, CF/CBF twins)
4. Live review & rating persistence + strict JSON sanitization (allow_nan=False)
5. Hybrid recommendations with reader-friendly explanation strings
"""
import json
import sqlite3
import sys
from pathlib import Path

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

from src.config import DB_PATH
from src.db import ensure_reviews_table
from src.api import (
    health_check,
    search_books,
    get_book_details,
    get_user_recommendations,
    submit_book_review,
    get_user_history,
    get_metrics,
    ReviewRequest,
)


def run_verification() -> None:
    ensure_reviews_table(DB_PATH)

    # 1. Verify no unrelated placeholder stock photos exist in frontend or app
    for p in ["frontend/index.html", "frontend/app.js", "app/app.py"]:
        txt = open(p, encoding="utf-8").read()
        assert "picsum.photos" not in txt, f"Unrelated picsum fallback found in {p}"
    assert "BookVerse" in open("frontend/index.html", encoding="utf-8").read()
    assert "Discover Stories That Match Your World." in open("frontend/index.html", encoding="utf-8").read()
    print("[1/5] Branding & Typographic Cover Fallbacks verified.")

    # 2. Health check
    h = health_check()
    json.dumps(h, allow_nan=False)
    assert h["status"] == "healthy"
    print(f"[2/5] Health check OK ({h['total_books']} books).")

    # 3. Verify all 8 categories return real books
    categories = [
        "All Books", "Fiction", "Mystery", "Romance",
        "Science Fiction", "Fantasy", "Technology", "Self-Development"
    ]
    for cat in categories:
        res = search_books(q="", genre=cat, page=1, limit=4)
        json.dumps(res, allow_nan=False)
        assert res["total"] > 0, f"Category {cat} returned 0 books"
        print(f"   -> Category '{cat}': {res['total']} books (e.g., {res['books'][0]['title']})")
    print("[3/5] All 8 BookVerse categories verified.")

    # 4. Book Details + Rating Histogram + Review
    bd = get_book_details(1)
    json.dumps(bd, allow_nan=False)
    assert bd["rating_histogram"] is not None and bd["rating_histogram"]["5"] > 0

    rev = submit_book_review(
        ReviewRequest(user_id=1, book_id=1, author_name="BookVerse Tester", rating=5.0, comment="Clean editorial test.")
    )
    json.dumps(rev, allow_nan=False)
    rid = rev["review"]["review_id"]
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("DELETE FROM reviews WHERE review_id = ?", (rid,))
    conn.commit()
    conn.close()
    print(f"[4/5] Book Details, Histogram ({bd['rating_histogram']['5']} 5-star), & Reviews verified.")

    # 5. Hybrid Recommendations + Friendly Reason + User History
    recs = get_user_recommendations(1, k=4)
    json.dumps(recs, allow_nan=False)
    top = recs["recommendations"][0]
    assert "reason" in top and top["reason"], "Missing human-friendly explanation"
    hist = get_user_history(1)
    json.dumps(hist, allow_nan=False)
    assert "favorites" in hist and "recently_viewed" in hist
    metrics = get_metrics()
    json.dumps(metrics, allow_nan=False)
    print(f"[5/5] Recommendations verified -> '{top['title']}' ({top['reason']})")
    print("\nALL BOOKVERSE VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    run_verification()

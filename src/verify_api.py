"""
Verification script for FastAPI endpoints of the Hybrid Book Recommendation System.
Tests each API route directly through FastAPI's router logic.
"""
import sys
import time
from pathlib import Path

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

from src.api import (
    health_check,
    search_books,
    get_book_details,
    get_user_recommendations,
    get_cold_start_recommendations,
    log_user_event,
    get_trending,
    get_metrics,
    ColdStartRequest,
    EventLogRequest
)

def run_api_verification():
    print("=" * 70)
    print("STARTING FASTAPI BACKEND VERIFICATION TEST SUITE")
    print("=" * 70)
    t0 = time.time()

    # 1. Health Check
    print("\n[1/7] Testing /api/health...")
    h = health_check()
    assert h["status"] == "healthy", "Health check failed"
    assert all(h["models_loaded"].values()), "Not all models loaded"
    print(f" -> OK: Status='{h['status']}', Total Books={h['total_books']}, Models={h['models_loaded']}")

    # 2. Search Books Catalog
    print("\n[2/7] Testing /api/books (search & pagination)...")
    res = search_books(q="potter", limit=3)
    assert res["total"] > 0, "No books found for query 'potter'"
    assert len(res["books"]) <= 3, "Pagination limit exceeded"
    print(f" -> OK: Found {res['total']} matching books. Top title: '{res['books'][0]['title']}'")

    # 3. Book Details & Similar Items
    print("\n[3/7] Testing /api/books/{book_id} (details & CF/CBF similar books)...")
    details = get_book_details(book_id=1)
    assert details["book"]["book_id"] == 1, "Book ID mismatch"
    assert len(details["collaborative_similar_books"]) > 0, "No CF similar books returned"
    assert len(details["content_similar_books"]) > 0, "No CBF similar books returned"
    print(f" -> OK: '{details['book']['title']}' has {len(details['collaborative_similar_books'])} CF similar and {len(details['content_similar_books'])} CBF similar books.")

    # 4. Personalized Recommendations
    print("\n[4/7] Testing /api/recommendations/user/{user_id}...")
    user_recs = get_user_recommendations(user_id=1, k=5, alpha=0.70, beta=0.20, gamma=0.10)
    assert len(user_recs["recommendations"]) == 5, "Expected 5 recommendations"
    top_rec = user_recs["recommendations"][0]
    assert all(k in top_rec for k in ["book_id", "title", "cf", "cbf", "beh", "final"]), "Missing score columns"
    print(f" -> OK: Generated {len(user_recs['recommendations'])} personalized recs. Top pick: '{top_rec['title']}' (Score: {top_rec['final']:.4f})")

    # 5. Cold-Start Onboarding Recommendations
    print("\n[5/7] Testing /api/recommendations/cold-start...")
    cold_req = ColdStartRequest(book_ids=[1, 2], k=5)
    cold_res = get_cold_start_recommendations(cold_req)
    assert len(cold_res["recommendations"]) == 5, "Expected 5 cold-start recommendations"
    assert cold_res["recommendations"][0]["cf"] == 0.0, "CF score should be 0.0 for cold start"
    print(f" -> OK: Cold-start successfully recommended '{cold_res['recommendations'][0]['title']}' based on gateway books [1, 2].")

    # 6. Event Logging Telemetry
    print("\n[6/7] Testing /api/events (real-time clickstream logging)...")
    ev_req = EventLogRequest(user_id=1, book_id=10, event_type="wishlist")
    ev_res = log_user_event(ev_req)
    assert ev_res["status"] == "success", "Event logging failed"
    assert ev_res["event_id"] > 0, "Invalid event ID returned"
    print(f" -> OK: Successfully logged '{ev_res['event_type']}' event #{ev_res['event_id']} for User #{ev_res['user_id']} on Book #{ev_res['book_id']}.")

    # 7. Trending & Metrics
    print("\n[7/7] Testing /api/trending and /api/metrics...")
    trending = get_trending(k=5)
    assert len(trending["trending_books"]) == 5, "Expected 5 trending books"
    metrics = get_metrics()
    assert len(metrics["results"]) >= 5, "Metrics table incomplete"
    print(f" -> OK: Trending books returned ({len(trending['trending_books'])} items). Metrics table verified ({len(metrics['results'])} models evaluated).")

    print("\n" + "=" * 70)
    print(f"ALL FASTAPI ENDPOINTS VERIFIED AND PASSED IN {time.time()-t0:.2f}s!")
    print("=" * 70)

if __name__ == "__main__":
    run_api_verification()

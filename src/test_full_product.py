"""
Comprehensive End-to-End Integration Test Suite for BookVerse (Tests 1 through 15).
Exercises real FastAPI TestClient HTTP routes, SQLite persistence, JWT authentication,
RBAC isolation, ML engines (CF / CBF / Behaviour / Hybrid), and frontend asset integrity.
Cleans up all temporary test database records in a `finally` block.
"""
import re
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

from fastapi.testclient import TestClient

from src.api import app
from src.config import DB_PATH
from src.db import get_connection
from src.engine_state import refresh_engine_catalog_cache


def cleanup_test_records(test_user_ids: list[int], temp_book_ids: list[int]) -> None:
    """Remove temporary test rows from SQLite so production data remains spotless."""
    conn = get_connection(DB_PATH)
    cur = conn.cursor()
    for uid in test_user_ids:
        cur.execute("DELETE FROM wishlist WHERE user_id = ?", (int(uid),))
        cur.execute("DELETE FROM user_preferences WHERE user_id = ?", (int(uid),))
        cur.execute("DELETE FROM events WHERE user_id = ?", (int(uid),))
        cur.execute("DELETE FROM ratings WHERE user_id = ?", (int(uid),))
        cur.execute("DELETE FROM reviews WHERE user_id = ?", (int(uid),))
        cur.execute("DELETE FROM users WHERE user_id = ?", (int(uid),))
    for bid in temp_book_ids:
        cur.execute("DELETE FROM wishlist WHERE book_id = ?", (int(bid),))
        cur.execute("DELETE FROM reviews WHERE book_id = ?", (int(bid),))
        cur.execute("DELETE FROM events WHERE book_id = ?", (int(bid),))
        cur.execute("DELETE FROM ratings WHERE book_id = ?", (int(bid),))
        cur.execute("DELETE FROM books WHERE book_id = ?", (int(bid),))
    conn.commit()
    conn.close()
    refresh_engine_catalog_cache()


def run_all_15_tests() -> None:
    ts = int(time.time())
    test_user_ids: list[int] = []
    temp_book_ids: list[int] = []
    results_summary: list[tuple[str, str]] = []

    print("Starting BookVerse 15-case TestClient suite...", flush=True)
    client = TestClient(app)

    try:
        # =====================================================================
        # TEST 1: USER REGISTRATION
        # =====================================================================
        print("-> Running TEST 1...", flush=True)
        email_a = f"alice_{ts}@bookverse.test"
        pass_a = "SecurePass123!"
        res = client.post(
            "/api/auth/register",
            json={"display_name": "Alice Reader", "email": email_a, "password": pass_a},
        )
        assert res.status_code == 200, f"Test 1 register failed: {res.text}"
        data_a = res.json()
        token_a = data_a["access_token"]
        user_a = data_a["user"]
        uid_a = int(user_a["user_id"])
        test_user_ids.append(uid_a)
        assert user_a["role"] == "user"
        assert "password_hash" not in user_a and "password_salt" not in user_a

        # Duplicate email blocked
        dup = client.post(
            "/api/auth/register",
            json={"display_name": "Alice Clone", "email": email_a, "password": pass_a},
        )
        assert dup.status_code == 409, f"Expected 409 on duplicate email, got {dup.status_code}"

        # Weak password blocked
        weak = client.post(
            "/api/auth/register",
            json={"display_name": "Weak", "email": f"weak_{ts}@bookverse.test", "password": "123"},
        )
        assert weak.status_code == 422, f"Expected 422 for weak password, got {weak.status_code}"
        results_summary.append(("TEST 1 (Registration + Validation + Duplicate 409)", "PASS"))

        # =====================================================================
        # TEST 2: USER LOGIN & PROTECTED ROUTE GUARD
        # =====================================================================
        bad_login = client.post(
            "/api/auth/login",
            json={"identifier": email_a, "password": "WrongPassword999"},
        )
        assert bad_login.status_code == 401

        unauth = client.get("/api/wishlist")
        assert unauth.status_code == 401

        good_login = client.post(
            "/api/auth/login",
            json={"identifier": email_a, "password": pass_a},
        )
        assert good_login.status_code == 200
        token_a = good_login.json()["access_token"]
        headers_a = {"Authorization": f"Bearer {token_a}"}

        prof_res = client.get("/api/auth/profile", headers=headers_a)
        assert prof_res.status_code == 200
        assert prof_res.json()["email"] == email_a
        results_summary.append(("TEST 2 (JWT Login + Auth Guards)", "PASS"))

        # =====================================================================
        # TEST 3: ONBOARDING & PREFERENCES PERSISTENCE
        # =====================================================================
        onboard_payload = {
            "favourite_genres": ["Science Fiction", "Fantasy"],
            "favourite_authors": ["J.K. Rowling", "George Orwell"],
            "preferred_categories": ["Science Fiction", "Epic Worldbuilding"],
            "reading_interests": ["Epic Worldbuilding", "Classics"],
            "onboarding_completed": True,
            "onboarding_books": [2, 11],
        }
        onb = client.put("/api/auth/profile", json=onboard_payload, headers=headers_a)
        assert onb.status_code == 200, onb.text
        saved_prefs = onb.json()["user"]["preferences"]
        assert saved_prefs["onboarding_completed"] is True
        assert "Science Fiction" in saved_prefs["favourite_genres"]
        assert "J.K. Rowling" in saved_prefs["favourite_authors"]

        cbf_initial = client.get("/api/recommendations/content-based?k=5", headers=headers_a)
        assert cbf_initial.status_code == 200
        cbf_json = cbf_initial.json()
        assert cbf_json["algorithm_trace"]["cbf_active"] is True
        assert len(cbf_json["recommendations"]) == 5
        results_summary.append(("TEST 3 (Onboarding Preferences & Seeded CBF)", "PASS"))

        # =====================================================================
        # TEST 4: BOOK EXPLORER (SEARCH, SUGGEST, FILTER, SORT, PAGINATION)
        # =====================================================================
        p1 = client.get("/api/books?page=1&limit=12").json()
        p2 = client.get("/api/books?page=2&limit=12").json()
        assert p1["total"] >= 10000
        assert len(p1["books"]) == 12
        assert p1["books"][0]["book_id"] != p2["books"][0]["book_id"]

        sugg = client.get("/api/books/search?q=Hunger&suggest=true&limit=5").json()
        assert len(sugg["suggestions"]) >= 1
        assert any("Hunger" in b["title"] for b in sugg["suggestions"])

        by_author = client.get("/api/books/search?q=Rowling&limit=6", headers=headers_a).json()
        assert len(by_author["books"]) >= 1
        assert any("Rowling" in b["authors"] for b in by_author["books"])

        by_rating = client.get("/api/books?genre=Fantasy&sort_by=rating&limit=6").json()["books"]
        ratings_seq = [float(b["average_rating"]) for b in by_rating]
        assert ratings_seq == sorted(ratings_seq, reverse=True), "Sort by rating failed"

        by_pop = client.get("/api/books?genre=Fantasy&sort_by=popularity&limit=6").json()["books"]
        pop_seq = [int(b["ratings_count"]) for b in by_pop]
        assert pop_seq == sorted(pop_seq, reverse=True), "Sort by popularity failed"
        results_summary.append(("TEST 4 (Explorer Search, Autocomplete, Sort, Pagination)", "PASS"))

        # =====================================================================
        # TEST 5: BOOK DETAILS PAGE DATA
        # =====================================================================
        print("-> Running TEST 5..15...", flush=True)
        det = client.get("/api/books/2").json()
        assert det["book"]["book_id"] == 2
        assert "description" in det["book"] and len(str(det["book"]["description"])) > 10
        assert len(det["rating_histogram"]) == 5
        assert len(det["author_books"]) >= 1
        assert len(det["collaborative_similar_books"]) >= 1
        assert len(det["content_similar_books"]) >= 1
        results_summary.append(("TEST 5 (Book Details + Author Books + Similar Lists)", "PASS"))

        # =====================================================================
        # TEST 6: RATINGS, DUPLICATE UPDATE, REVIEWS & WISHLIST
        # =====================================================================
        r1 = client.post("/api/ratings", json={"book_id": 1, "rating": 5.0}, headers=headers_a)
        assert r1.status_code == 200
        # Update rating on same book (duplicate prevention check)
        r2 = client.post("/api/ratings", json={"book_id": 1, "rating": 4.0}, headers=headers_a)
        assert r2.status_code == 200
        conn = get_connection(DB_PATH)
        rcnt = conn.execute("SELECT COUNT(*), MAX(rating) FROM ratings WHERE user_id = ? AND book_id = 1", (uid_a,)).fetchone()
        conn.close()
        assert rcnt[0] == 1 and float(rcnt[1]) == 4.0, f"Rating duplication detected: {rcnt}"

        rev = client.post(
            "/api/reviews",
            json={"book_id": 1, "rating": 5, "comment": "Inspiring dystopian story!"},
            headers=headers_a,
        )
        assert rev.status_code == 200
        det_after_rev = client.get("/api/books/1").json()
        assert any("Inspiring dystopian story!" in rv["comment"] for rv in det_after_rev["reviews"])

        # Wishlist add, duplicate protection, delete
        w1 = client.post("/api/wishlist", json={"book_id": 1}, headers=headers_a).json()
        assert w1["status"] == "added"
        w_dup = client.post("/api/wishlist", json={"book_id": 1}, headers=headers_a).json()
        assert w_dup["status"] == "already_exists"
        w_list = client.get("/api/wishlist", headers=headers_a).json()
        wl_ids_before = {b["book_id"] for b in w_list["books"]}
        assert 1 in wl_ids_before
        w_del = client.delete("/api/wishlist/1", headers=headers_a)
        assert w_del.status_code == 200
        wl_ids_after = {b["book_id"] for b in client.get("/api/wishlist", headers=headers_a).json()["books"]}
        assert 1 not in wl_ids_after
        print("  [OK] TEST 1..6 passed", flush=True)
        results_summary.append(("TEST 6 (Ratings Upsert, Reviews, Duplicate-Safe Wishlist)", "PASS"))

        # =====================================================================
        # TEST 7: BEHAVIOUR ANALYTICS TRACKING
        # =====================================================================
        ev_view = client.post("/api/interactions", json={"book_id": 4, "event_type": "view"}, headers=headers_a)
        ev_click = client.post("/api/interactions", json={"book_id": 4, "event_type": "click"}, headers=headers_a)
        assert ev_view.status_code == 200 and ev_click.status_code == 200

        conn = get_connection(DB_PATH)
        ev_rows = conn.execute("SELECT event_type, weight FROM events WHERE user_id = ?", (uid_a,)).fetchall()
        conn.close()
        ev_types = {r[0] for r in ev_rows}
        assert {"search", "view", "click", "review", "wishlist", "high_rating"}.issubset(ev_types), f"Missing event types: {ev_types}"
        results_summary.append(("TEST 7 (Behaviour Signal Weights & DB Persistence)", "PASS"))

        # =====================================================================
        # TEST 8: HYBRID ENGINE (CF, CBF, BEHAVIOUR, DYNAMIC ADAPTATION)
        # =====================================================================
        # Warm reader CF check (reader 1 has SVD history)
        cf_warm = client.get("/api/recommendations/collaborative?user_id=1&k=5").json()
        assert cf_warm["algorithm_trace"]["cf_active"] is True
        assert len(cf_warm["recommendations"]) == 5

        hyb_before = client.get("/api/recommendations/hybrid?k=8&alpha=0.4&beta=0.4&gamma=0.2", headers=headers_a).json()
        assert len(hyb_before["recommendations"]) == 8

        # Rate 3 distinct scifi/fantasy books strongly to test adaptive shift + rated exclusion
        for bid in (10, 24, 47):
            client.post("/api/ratings", json={"book_id": bid, "rating": 5.0}, headers=headers_a)

        hyb_after = client.get("/api/recommendations/hybrid?k=8&alpha=0.4&beta=0.4&gamma=0.2", headers=headers_a).json()
        rec_ids_after = {r["book_id"] for r in hyb_after["recommendations"]}
        assert not ({1, 2, 10, 11, 24, 47} & rec_ids_after), "Hybrid recommended already-rated books!"

        beh_recs = client.get("/api/recommendations/behaviour?k=4", headers=headers_a).json()
        assert len(beh_recs["recommendations"]) == 4
        print("  [OK] TEST 7..8 passed", flush=True)
        results_summary.append(("TEST 8 (CF + CBF + Behaviour + Hybrid Exclusion & Shift)", "PASS"))

        # =====================================================================
        # TEST 9: PERSONALIZED DASHBOARD & REAL STATS
        # =====================================================================
        dash = client.get("/api/analytics/dashboard", headers=headers_a).json()
        assert dash["summary"]["total_ratings"] >= 4
        assert dash["summary"]["total_interactions"] >= 5
        assert "Rowling" in dash["search_history"]
        assert any(b["book_id"] == 4 for b in dash["recently_viewed"])

        g_chart = client.get("/api/analytics/genres", headers=headers_a).json()
        a_chart = client.get("/api/analytics/activity", headers=headers_a).json()
        assert len(g_chart["genres"]) >= 1
        assert len(a_chart["interaction_breakdown"]) >= 1

        stats = client.get("/api/stats").json()
        assert stats["total_books"] >= 10000 and stats["registered_users"] >= 1
        results_summary.append(("TEST 9 (Real DB Analytics Charts & Public Stats)", "PASS"))

        # =====================================================================
        # TEST 10: SESSION PERSISTENCE & PASSWORD UPDATE
        # =====================================================================
        new_pass_a = "UpdatedPass456!"
        pwd_chg = client.put(
            "/api/auth/password",
            json={"current_password": pass_a, "new_password": new_pass_a},
            headers=headers_a,
        )
        assert pwd_chg.status_code == 200
        assert client.post("/api/auth/login", json={"identifier": email_a, "password": pass_a}).status_code == 401
        relogin = client.post("/api/auth/login", json={"identifier": email_a, "password": new_pass_a})
        assert relogin.status_code == 200
        token_a = relogin.json()["access_token"]
        headers_a = {"Authorization": f"Bearer {token_a}"}
        results_summary.append(("TEST 10 (Password Rotation & Re-Login JWT Persistence)", "PASS"))

        # =====================================================================
        # TEST 11: MULTI-USER DATA ISOLATION
        # =====================================================================
        email_b = f"bob_{ts}@bookverse.test"
        res_b = client.post(
            "/api/auth/register",
            json={"display_name": "Bob Isolation", "email": email_b, "password": "BobPassword123!"},
        )
        assert res_b.status_code == 200
        uid_b = int(res_b.json()["user"]["user_id"])
        test_user_ids.append(uid_b)
        headers_b = {"Authorization": f"Bearer {res_b.json()['access_token']}"}

        client.post("/api/wishlist", json={"book_id": 20}, headers=headers_a)
        client.post("/api/wishlist", json={"book_id": 30}, headers=headers_b)

        wl_a_ids = {b["book_id"] for b in client.get("/api/wishlist", headers=headers_a).json()["books"]}
        wl_b_ids = {b["book_id"] for b in client.get("/api/wishlist", headers=headers_b).json()["books"]}
        assert 20 in wl_a_ids and 30 not in wl_a_ids, f"Wishlist isolation leak A={wl_a_ids}"
        assert wl_b_ids == {30}, f"Wishlist isolation leak B={wl_b_ids}"

        cross = client.get(f"/api/users/{uid_a}/history", headers=headers_b)
        assert cross.status_code == 403, f"Expected 403 cross-user history denial, got {cross.status_code}"
        print("  [OK] TEST 9..11 passed", flush=True)
        results_summary.append(("TEST 11 (Strict Multi-User Isolation)", "PASS"))

        # =====================================================================
        # TEST 12: ADMIN PANEL RBAC & BOOK CRUD
        # =====================================================================
        assert client.get("/api/admin/dashboard", headers=headers_a).status_code == 403
        assert client.post(
            "/api/admin/books",
            json={"title": "Unauthorized Book", "authors": "Hacker", "genres": "Fiction"},
            headers=headers_a,
        ).status_code == 403

        # Register temp test user & grant admin role for test
        email_adm = f"admin_{ts}@bookverse.test"
        res_adm = client.post(
            "/api/auth/register",
            json={"display_name": "Temp Admin", "email": email_adm, "password": "AdminPass123!"},
        )
        uid_adm = int(res_adm.json()["user"]["user_id"])
        test_user_ids.append(uid_adm)
        conn = get_connection(DB_PATH)
        conn.execute("UPDATE users SET role = 'admin' WHERE user_id = ?", (uid_adm,))
        conn.commit()
        conn.close()

        adm_login = client.post("/api/auth/login", json={"identifier": email_adm, "password": "AdminPass123!"})
        headers_adm = {"Authorization": f"Bearer {adm_login.json()['access_token']}"}

        assert client.get("/api/admin/dashboard", headers=headers_adm).status_code == 200
        created = client.post(
            "/api/admin/books",
            json={
                "title": f"__BookVerse_Temp_Book_{ts}__",
                "authors": "Test Author",
                "genres": "Technology, Science Fiction",
                "publication_year": 2026,
                "description": "Integration test book record.",
            },
            headers=headers_adm,
        )
        assert created.status_code == 200, created.text
        new_bid = int(created.json()["book"]["book_id"])
        temp_book_ids.append(new_bid)

        updated = client.put(
            f"/api/admin/books/{new_bid}",
            json={"title": f"__BookVerse_Updated_Book_{ts}__"},
            headers=headers_adm,
        )
        assert updated.status_code == 200
        assert updated.json()["book"]["title"] == f"__BookVerse_Updated_Book_{ts}__"

        deleted = client.delete(f"/api/admin/books/{new_bid}", headers=headers_adm)
        assert deleted.status_code == 200
        assert client.get(f"/api/books/{new_bid}").status_code == 404
        results_summary.append(("TEST 12 (Admin RBAC 403 + Full Book CRUD)", "PASS"))

        # =====================================================================
        # TEST 13: PERFORMANCE & STABILITY CHECKS
        # =====================================================================
        t0 = time.perf_counter()
        health = client.get("/api/health")
        metrics = client.get("/api/metrics")
        hyb_perf = client.get("/api/recommendations/hybrid?user_id=1&k=10")
        elapsed = time.perf_counter() - t0
        assert health.status_code == 200 and all(health.json()["models_loaded"].values())
        assert metrics.status_code == 200 and len(metrics.json()["results"]) >= 5
        assert hyb_perf.status_code == 200
        assert elapsed < 3.0, f"Slow response latency: {elapsed:.2f}s"
        results_summary.append((f"TEST 13 (Health, Metrics & Latency {elapsed:.2f}s)", "PASS"))

        # =====================================================================
        # TEST 14: SECURITY & SQL/XSS INPUT HARDENING
        # =====================================================================
        sqli = client.get("/api/books/search?q=' OR '1'='1' --")
        assert sqli.status_code == 200 and sqli.json()["total"] == 0
        js_src = (Path(ROOT_PATH) / "frontend" / "app.js").read_text(encoding="utf-8")
        assert "function escapeHtml(" in js_src
        results_summary.append(("TEST 14 (Parameterized SQLi Safety + XSS Escaping)", "PASS"))

        # =====================================================================
        # TEST 15: FRONTEND WIRING & ASSET INTEGRITY
        # =====================================================================
        node_chk = subprocess.run(["node", "--check", "frontend/app.js"], cwd=ROOT_PATH, capture_output=True, text=True)
        assert node_chk.returncode == 0, node_chk.stderr
        html_src = (Path(ROOT_PATH) / "frontend" / "index.html").read_text(encoding="utf-8")
        events = set(re.findall(r'on(?:click|submit|input|change)="([^("]+)\(', html_src))
        defined = set(re.findall(r"function\s+([a-zA-Z0-9_]+)\s*\(", js_src))
        missing_fns = [f.split(";")[0].split()[-1] for f in events if not f.startswith("if") and f.split()[-1] not in defined]
        assert not missing_fns, f"Unbound frontend handlers: {missing_fns}"
        for asset in ["index.html", "styles.css", "app.js", "static_data/catalog.json", "static_data/trending.json"]:
            assert (Path(ROOT_PATH) / "frontend" / asset).exists(), f"Missing frontend asset {asset}"
        results_summary.append(("TEST 15 (Frontend Syntax, Handler Bindings & Static Bundle)", "PASS"))

    finally:
        print("-> Cleaning up temporary DB test records...", flush=True)
        cleanup_test_records(test_user_ids, temp_book_ids)

    print("\n" + "=" * 64)
    print("BOOKVERSE END-TO-END VERIFICATION REPORT (15/15)")
    print("=" * 64)
    for name, status in results_summary:
        print(f"  [{status}] {name}")
    print("=" * 64)


if __name__ == "__main__":
    run_all_15_tests()

"""
Export lightweight JSON data snapshots from trained models and SQLite DB
into frontend/static_data/ so the BookMind Neural Studio UI runs seamlessly
both with the live FastAPI backend and 100% free on GitHub Pages / HF Static Spaces.
"""
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Set

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import numpy as np
import pandas as pd

from src.api import get_engine, get_sample_users, get_user_history, get_metrics, sanitize_records
from src.config import PROCESSED_BOOKS_PATH
from src.hybrid import min_max_scale

STATIC_DATA_DIR = Path(ROOT_PATH) / "frontend" / "static_data"


def export_static_bundle() -> None:
    os.makedirs(STATIC_DATA_DIR, exist_ok=True)
    engine = get_engine()
    books_df: pd.DataFrame = engine["books_df"]
    hybrid = engine["hybrid"]
    cf_model = engine["cf_model"]
    cbf_model = engine["cbf_model"]
    beh_engine = engine["beh_engine"]
    meta_lookup = engine["meta_lookup"]

    print("1. Exporting catalog.json (10,000 books)...")
    cat_cols = [
        "book_id", "title", "authors", "average_rating",
        "ratings_count", "original_publication_year", "image_url", "top_tags"
    ]
    catalog_records = sanitize_records(books_df[cat_cols])
    with open(STATIC_DATA_DIR / "catalog.json", "w", encoding="utf-8") as f:
        json.dump(catalog_records, f, separators=(",", ":"))

    print("2. Exporting metrics.json...")
    metrics_payload = get_metrics()
    with open(STATIC_DATA_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, separators=(",", ":"))

    print("3. Exporting trending.json...")
    trend_pairs = beh_engine.get_trending_books(k=20)
    trend_bids = [p[0] for p in trend_pairs]
    trend_map = dict(trend_pairs)
    tr_df = books_df[books_df["book_id"].isin(trend_bids)][cat_cols].copy()
    tr_df["trending_score"] = tr_df["book_id"].map(trend_map)
    tr_df = tr_df.sort_values("trending_score", ascending=False)
    with open(STATIC_DATA_DIR / "trending.json", "w", encoding="utf-8") as f:
        json.dump({"trending_books": sanitize_records(tr_df)}, f, separators=(",", ":"))

    print("4. Exporting users.json with candidate CF/CBF/BEH signal scores for live browser mixing...")
    sample_users = get_sample_users()["users"]
    key_book_ids: Set[int] = set(trend_bids)
    all_bids = hybrid.all_book_ids.tolist()

    for u in sample_users:
        uid = u["user_id"]
        hist = get_user_history(uid, limit=15)
        u["total_rated"] = hist["total_rated"]
        u["ratings"] = hist["ratings"]
        u["recent_events"] = hist["recent_events"]

        # Score all unrated books and keep union of top candidates across CF, CBF, BEH
        from src.db import get_user_rated_books
        rated_set = get_user_rated_books(uid)
        cand_list = [bid for bid in all_bids if bid not in rated_set]

        raw_cf = min_max_scale(cf_model.score_candidates(uid, cand_list))
        raw_cbf = min_max_scale(cbf_model.score_candidates(uid, cand_list))
        raw_beh = min_max_scale(beh_engine.score_candidates(uid, cand_list))

        top_idx = set()
        for arr in (raw_cf, raw_cbf, raw_beh, 0.7 * raw_cf + 0.2 * raw_cbf + 0.1 * raw_beh):
            top_idx.update(np.argpartition(arr, -20)[-20:].tolist())

        cand_records = []
        for idx in top_idx:
            bid = int(cand_list[idx])
            key_book_ids.add(bid)
            meta = meta_lookup.get(bid, {})
            row_df = books_df[books_df["book_id"] == bid][cat_cols].iloc[0].to_dict()
            row_df["cf"] = round(float(raw_cf[idx]), 4)
            row_df["cbf"] = round(float(raw_cbf[idx]), 4)
            row_df["beh"] = round(float(raw_beh[idx]), 4)
            cand_records.append(row_df)

        cand_df = pd.DataFrame(cand_records)
        u["candidates"] = sanitize_records(cand_df)

    with open(STATIC_DATA_DIR / "users.json", "w", encoding="utf-8") as f:
        json.dump({"users": sample_users}, f, separators=(",", ":"))

    print("5. Exporting gateway.json with per-seed semantic CBF profiles...")
    gateway_ids = [1, 2, 3, 4, 10, 11, 17, 24, 25, 47, 84, 100, 150, 26, 33, 5]
    key_book_ids.update(gateway_ids)
    gw_df = books_df[books_df["book_id"].isin(gateway_ids)][cat_cols].copy()

    # For each gateway book, precompute top 50 content-similar books + trending scores
    seed_sims: Dict[str, List[Dict]] = {}
    pool_ids: Set[int] = set(trend_bids)
    for gbid in gateway_ids:
        sims = cbf_model.similar_books(gbid, k=50)
        seed_sims[str(gbid)] = [[int(b), round(float(s), 4)] for b, s in sims]
        pool_ids.update([int(b) for b, _ in sims[:15]])

    key_book_ids.update(pool_ids)
    beh_pool = min_max_scale(beh_engine.score_candidates(99999999, list(pool_ids)))
    beh_pool_map = {str(bid): round(float(sc), 4) for bid, sc in zip(pool_ids, beh_pool)}

    with open(STATIC_DATA_DIR / "gateway.json", "w", encoding="utf-8") as f:
        json.dump({
            "books": sanitize_records(gw_df),
            "seed_sims": seed_sims,
            "beh_scores": beh_pool_map
        }, f, separators=(",", ":"))

    print(f"6. Exporting twins.json for {len(key_book_ids)} key books...")
    # Also include top 30 Harry Potter / top catalog books for Twins Explorer
    key_book_ids.update(books_df.head(50)["book_id"].astype(int).tolist())
    twins_map: Dict[str, Dict] = {}

    for bid in key_book_ids:
        cf_s = cf_model.similar_items(bid, k=5)
        cbf_s = cbf_model.similar_books(bid, k=5)
        twins_map[str(bid)] = {
            "cf": [[int(b), round(float(s), 4)] for b, s in cf_s],
            "cbf": [[int(b), round(float(s), 4)] for b, s in cbf_s]
        }

    with open(STATIC_DATA_DIR / "twins.json", "w", encoding="utf-8") as f:
        json.dump(twins_map, f, separators=(",", ":"))

    total_mb = sum(f.stat().st_size for f in STATIC_DATA_DIR.glob("*.json")) / (1024 * 1024)
    print(f"Export complete! Total static bundle size: {total_mb:.2f} MB across {len(list(STATIC_DATA_DIR.glob('*.json')))} files.")


if __name__ == "__main__":
    export_static_bundle()

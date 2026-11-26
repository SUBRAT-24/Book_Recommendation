"""
Phase 4: User Behaviour Analytics Module
Computes time-decayed interaction affinities from clickstream and wishlist telemetry.
Maintains trending momentum and global interaction scores.
Exposes log_event(u, b, event_type) and score_candidates(u, book_ids).
"""
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import joblib
import numpy as np
import pandas as pd

from src.config import (
    BEHAVIOUR_MODEL_PATH,
    BEHAVIOUR_TIME_DECAY_HALF_LIFE_DAYS,
    BEHAVIOUR_TRENDING_WINDOW_DAYS,
    DB_PATH,
    EVENT_WEIGHTS,
    PROCESSED_EVENTS_PATH
)
from src.db import get_connection, log_event as db_log_event

class BehaviourAnalyticsEngine:
    """
    User Behaviour Analytics Engine.
    Implements:
    1. Exponential time decay: weight * exp(-lambda * delta_days), where lambda = ln(2) / half_life.
    2. Personal user affinity per book.
    3. Rolling 14-day trending velocity and popularity scores.
    """
    def __init__(
        self,
        half_life_days: float = BEHAVIOUR_TIME_DECAY_HALF_LIFE_DAYS,
        trending_window_days: int = BEHAVIOUR_TRENDING_WINDOW_DAYS,
        db_path: Union[str, Path] = DB_PATH
    ):
        self.half_life_days = half_life_days
        self.decay_lambda = np.log(2) / half_life_days
        self.trending_window_days = trending_window_days
        self.db_path = db_path

        # In-memory caches for fast candidate ranking
        # (user_id, book_id) -> decayed score
        self.user_book_scores: Dict[Tuple[int, int], float] = {}
        # user_id -> set of book_ids interacted with
        self.user_interacted_books: Dict[int, Set[int]] = {}
        # book_id -> trending score in past 14 days
        self.trending_scores: Dict[int, float] = {}
        # book_id -> global behaviour popularity
        self.global_scores: Dict[int, float] = {}

    def fit(self, events_df: Optional[pd.DataFrame] = None) -> "BehaviourAnalyticsEngine":
        """
        Builds in-memory affinity tables and trending velocity from event logs.
        """
        print("Fitting Behaviour Analytics Engine...")
        if events_df is None:
            if os.path.exists(PROCESSED_EVENTS_PATH):
                events_df = pd.read_parquet(PROCESSED_EVENTS_PATH)
            else:
                conn = get_connection(self.db_path)
                events_df = pd.read_sql_query("SELECT user_id, book_id, event_type, weight, days_ago FROM events", conn)
                conn.close()

        # Compute exponential time decay
        # decay_factor = exp(-lambda * days_ago)
        days = events_df["days_ago"].values.astype(np.float32)
        decay_factors = np.exp(-self.decay_lambda * days)
        base_weights = events_df["weight"].values.astype(np.float32)
        decayed_values = base_weights * decay_factors

        events_work = pd.DataFrame({
            "user_id": events_df["user_id"].values,
            "book_id": events_df["book_id"].values,
            "days_ago": days,
            "decayed_score": decayed_values
        })

        # 1. User-Book personal affinities
        print("Aggregating personal user-book interaction affinities...")
        user_book_agg = events_work.groupby(["user_id", "book_id"])["decayed_score"].sum().reset_index()
        self.user_book_scores = dict(
            zip(zip(user_book_agg["user_id"].astype(int), user_book_agg["book_id"].astype(int)),
                user_book_agg["decayed_score"].astype(float))
        )

        for uid, bid in self.user_book_scores.keys():
            if uid not in self.user_interacted_books:
                self.user_interacted_books[uid] = set()
            self.user_interacted_books[uid].add(bid)

        # 2. Trending scores (events in past trending_window_days)
        print(f"Aggregating trending momentum (past {self.trending_window_days} days)...")
        recent_events = events_work[events_work["days_ago"] <= self.trending_window_days]
        trend_agg = recent_events.groupby("book_id")["decayed_score"].sum().reset_index()
        self.trending_scores = dict(
            zip(trend_agg["book_id"].astype(int), trend_agg["decayed_score"].astype(float))
        )

        # 3. Global behaviour popularity
        global_agg = events_work.groupby("book_id")["decayed_score"].sum().reset_index()
        self.global_scores = dict(
            zip(global_agg["book_id"].astype(int), global_agg["decayed_score"].astype(float))
        )

        print(f"Behaviour Engine fitted: {len(self.user_book_scores):,} personal affinity pairs, {len(self.trending_scores):,} trending items.")
        return self

    def log_event(self, user_id: int, book_id: int, event_type: str) -> int:
        """
        Log live event to SQLite and update in-memory cache in real time.
        """
        # Persist to SQLite
        event_id = db_log_event(user_id=user_id, book_id=book_id, event_type=event_type, db_path=self.db_path)

        # Update in-memory cache: fresh event has days_ago = 0.0 -> decay factor = 1.0
        weight = EVENT_WEIGHTS.get(event_type, 1.0)
        pair = (int(user_id), int(book_id))
        self.user_book_scores[pair] = self.user_book_scores.get(pair, 0.0) + weight

        if int(user_id) not in self.user_interacted_books:
            self.user_interacted_books[int(user_id)] = set()
        self.user_interacted_books[int(user_id)].add(int(book_id))

        self.trending_scores[int(book_id)] = self.trending_scores.get(int(book_id), 0.0) + weight
        self.global_scores[int(book_id)] = self.global_scores.get(int(book_id), 0.0) + weight
        return event_id

    def score_candidates(self, user_id: int, book_ids: List[int]) -> np.ndarray:
        """
        Score a list of candidate books for user_id based on behaviour signals.
        Combines personal decayed interaction history + item trending momentum.
        Returns array of float scores.
        """
        uid = int(user_id)
        scores = np.zeros(len(book_ids), dtype=np.float32)

        has_personal = uid in self.user_interacted_books
        
        for i, bid in enumerate(book_ids):
            b_int = int(bid)
            personal_affinity = self.user_book_scores.get((uid, b_int), 0.0)
            trending_boost = self.trending_scores.get(b_int, 0.0)

            if has_personal:
                # Personal interaction is primary signal; small trending prior
                scores[i] = personal_affinity + 0.05 * trending_boost
            else:
                # Cold user: trending momentum drives behaviour signal
                scores[i] = trending_boost

        return scores

    def save(self, path: Union[str, Path] = BEHAVIOUR_MODEL_PATH) -> None:
        """Save fitted behaviour engine to disk."""
        os.makedirs(Path(path).parent, exist_ok=True)
        joblib.dump(self, path)
        print(f"Saved Behaviour Analytics Engine to {path}")

    @staticmethod
    def load(path: Union[str, Path] = BEHAVIOUR_MODEL_PATH, db_path: Union[str, Path] = DB_PATH) -> "BehaviourAnalyticsEngine":
        """Load fitted behaviour engine from disk with instant startup."""
        if os.path.exists(path):
            engine = joblib.load(path)
            engine.db_path = db_path
            return engine
        # Fallback to fitting from events
        engine = BehaviourAnalyticsEngine(db_path=db_path)
        engine.fit()
        engine.save(path)
        return engine

    def get_trending_books(self, k: int = 10, exclude_books: Optional[Set[int]] = None) -> List[Tuple[int, float]]:
        """Return top-k trending books in descending order of momentum."""
        exclude = exclude_books or set()
        sorted_items = sorted(self.trending_scores.items(), key=lambda x: x[1], reverse=True)
        results = [(bid, score) for bid, score in sorted_items if bid not in exclude]
        return results[:k]

def run_phase_4() -> None:
    """Initialize SQLite database and verify Behaviour Analytics Engine."""
    print("Starting Phase 4: Database & Behaviour Analytics setup...")
    from src.db import init_db
    init_db()

    engine = BehaviourAnalyticsEngine()
    engine.fit()
    engine.save()

    # Sanity checks
    sample_uid = list(engine.user_interacted_books.keys())[0]
    interacted_bids = list(engine.user_interacted_books[sample_uid])
    sample_bid = interacted_bids[0]
    print(f"Sanity Check -> User {sample_uid} has {len(interacted_bids)} behaviour interactions.")
    
    # Test logging real-time event
    print(f"Testing live event logging (click) on User {sample_uid}, Book {sample_bid}...")
    eid = engine.log_event(sample_uid, sample_bid, "click")
    print(f"Logged live event with event_id = {eid}.")

    # Score candidates
    candidates = interacted_bids[:3] + [9999, 8888]
    scores = engine.score_candidates(sample_uid, candidates)
    print(f"Candidate scores for {candidates}: {scores}")

    # Top trending
    top_trend = engine.get_trending_books(k=5)
    print(f"Top 5 Trending books (book_id, score): {top_trend}")
    print("Phase 4 completed successfully!")

if __name__ == "__main__":
    run_phase_4()


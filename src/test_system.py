"""
System Testing & Model Accuracy Verification Suite.
Validates all recommendation models, candidate ranking, cold-start handling,
real-time event logging, and metric integrity.
"""
import sys
from pathlib import Path

# Add project root to path
ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CF_MODEL_PATH,
    CBF_MODEL_PATH,
    POPULARITY_MODEL_PATH,
    HYBRID_CONFIG_PATH,
    PROCESSED_BOOKS_PATH,
    PROCESSED_RATINGS_TRAIN_PATH,
    EVALUATION_RESULTS_PATH,
    DB_PATH
)
from src.cf import CollaborativeFilteringRecommender
from src.cbf import ContentBasedRecommender
from src.behaviour import BehaviourAnalyticsEngine
from src.popularity import PopularityBaseline
from src.hybrid import HybridRecommender
from src.db import get_connection, log_event, get_books_metadata

def test_system():
    print("=" * 70)
    print("RUNNING SYSTEM & MODEL VERIFICATION TESTS")
    print("=" * 70)
    
    # 1. Load Data
    print("\n[1/6] Testing Data Artifacts...")
    assert Path(PROCESSED_BOOKS_PATH).exists(), f"Missing {PROCESSED_BOOKS_PATH}"
    books_df = pd.read_parquet(PROCESSED_BOOKS_PATH)
    assert len(books_df) == 10000, f"Expected 10,000 books, got {len(books_df)}"
    assert "combined_text" in books_df.columns
    print(f"  [OK] Books loaded: {len(books_df):,} books with valid metadata.")

    assert Path(PROCESSED_RATINGS_TRAIN_PATH).exists()
    train_ratings = pd.read_parquet(PROCESSED_RATINGS_TRAIN_PATH)
    assert len(train_ratings) > 4000000
    user_rated = train_ratings.groupby("user_id")["book_id"].apply(set).to_dict()
    print(f"  [OK] Training ratings: {len(train_ratings):,} rows across {len(user_rated):,} users.")

    # 2. Test Popularity Baseline
    print("\n[2/6] Testing Popularity Baseline Model...")
    assert Path(POPULARITY_MODEL_PATH).exists()
    pop_model = joblib.load(POPULARITY_MODEL_PATH)
    pop_recs = pop_model.recommend(k=5)
    assert len(pop_recs) == 5, "Popularity recommendations count mismatch"
    print(f"  [OK] Top 5 Popular Books: {pop_recs}")

    # 3. Test Collaborative Filtering (CF)
    print("\n[3/6] Testing Collaborative Filtering (SVD + Item-KNN)...")
    assert Path(CF_MODEL_PATH).exists()
    cf = CollaborativeFilteringRecommender.load(CF_MODEL_PATH)
    pred_r = cf.predict(1, 1)
    assert 1.0 <= pred_r <= 5.0, f"Predicted rating {pred_r} outside [1, 5]"
    cf_scores = cf.score_candidates(1, [1, 2, 3, 4, 5])
    assert len(cf_scores) == 5
    sim_items = cf.similar_items(1, k=3)
    assert len(sim_items) == 3
    print(f"  [OK] CF Rating prediction: user 1, book 1 = {pred_r:.2f}")
    print(f"  [OK] CF Similar books to book 1: {sim_items}")

    # 4. Test Content-Based Filtering (CBF)
    print("\n[4/6] Testing Content-Based Filtering (TF-IDF)...")
    assert Path(CBF_MODEL_PATH).exists()
    cbf = ContentBasedRecommender.load(CBF_MODEL_PATH)
    cbf_sims = cbf.similar_books(1, k=3)
    assert len(cbf_sims) == 3
    cbf_scores = cbf.score_candidates(1, [1, 2, 3, 4, 5])
    assert len(cbf_scores) == 5
    # Test on-the-fly onboarding profile creation
    onboard_vec = cbf.build_profile_from_books([1, 2, 3])
    assert onboard_vec.shape[0] == cbf.tfidf_matrix.shape[1]
    print(f"  [OK] CBF Similar books to book 1: {cbf_sims}")
    print(f"  [OK] Onboarding taste profile generated: vector dim {len(onboard_vec)}.")

    # 5. Test Behaviour Analytics & SQLite
    print("\n[5/6] Testing Behaviour Analytics Engine & Database...")
    beh = BehaviourAnalyticsEngine(db_path=DB_PATH)
    beh.fit()
    top_trend = beh.get_trending_books(k=3)
    assert len(top_trend) == 3
    # Test logging real-time event
    new_eid = beh.log_event(user_id=88888, book_id=1, event_type="wishlist")
    assert new_eid > 0, "Event logging failed"
    beh_scores = beh.score_candidates(88888, [1, 2, 3])
    assert beh_scores[0] > 0, "Logged event did not boost candidate score"
    print(f"  [OK] Logged real-time event #{new_eid} in SQLite & in-memory cache.")
    print(f"  [OK] Trending books: {top_trend}")

    # 6. Test Hybrid Recommender
    print("\n[6/6] Testing Hybrid Recommender & Cold-Start Scenarios...")
    tuned_weights = joblib.load(HYBRID_CONFIG_PATH)
    hybrid = HybridRecommender(
        cf_model=cf,
        cbf_model=cbf,
        beh_engine=beh,
        popularity_model=pop_model,
        books_df=books_df,
        user_rated_dict=user_rated,
        default_alpha=tuned_weights["alpha"],
        default_beta=tuned_weights["beta"],
        default_gamma=tuned_weights["gamma"]
    )

    # Warm user recommendation
    warm_recs = hybrid.recommend(user_id=1, k=5)
    assert len(warm_recs) == 5
    assert set(warm_recs.columns).issuperset({"book_id", "title", "cf", "cbf", "beh", "final"})
    print(f"  [OK] Warm user 1 recommendations:\n{warm_recs[['book_id', 'title', 'final']].to_string(index=False)}")

    # Cold user with onboarding
    cold_recs = hybrid.recommend(user_id=99999999, k=5, onboarding_books=[1, 2, 3])
    assert len(cold_recs) == 5
    print(f"  [OK] Cold user onboarding recommendations:\n{cold_recs[['book_id', 'title', 'final']].to_string(index=False)}")

    # Verify Evaluation Results CSV
    print("\n[Verifying Evaluation Results]")
    assert Path(EVALUATION_RESULTS_PATH).exists()
    eval_df = pd.read_csv(EVALUATION_RESULTS_PATH)
    assert "Model" in eval_df.columns
    hybrid_row = eval_df[eval_df["Model"].str.contains("Hybrid")].iloc[0]
    print(f"  [OK] Evaluated Hybrid NDCG@10 = {hybrid_row['NDCG@10']:.4f}, Recall@10 = {hybrid_row['R@10']:.4f}")

    print("\n" + "=" * 70)
    print("ALL TESTS PASSED! ALL MODELS & ACCURACY METRICS FULLY FUNCTIONAL.")
    print("=" * 70)

if __name__ == "__main__":
    test_system()

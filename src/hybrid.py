"""
Phase 5: Hybrid Recommendation Engine
Combines Collaborative Filtering (CF), Content-Based Filtering (CBF), and User Behaviour Analytics (BEH):
Score(u, b) = alpha * CF(u, b) + beta * CBF(u, b) + gamma * BEH(u, b)
Handles warm and cold-start flows, normalizes component signals to [0, 1],
and tunes (alpha, beta, gamma) via grid search strictly on the VALIDATION split.
"""
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CF_MODEL_PATH,
    CBF_MODEL_PATH,
    DEFAULT_ALPHA_CF,
    DEFAULT_BETA_CBF,
    DEFAULT_GAMMA_BEH,
    HIGH_RATING_THRESHOLD,
    HYBRID_CONFIG_PATH,
    POPULARITY_MODEL_PATH,
    PROCESSED_BOOKS_PATH,
    PROCESSED_RATINGS_TRAIN_PATH,
    PROCESSED_RATINGS_VAL_PATH,
    RANDOM_SEED
)
from src.cf import CollaborativeFilteringRecommender
from src.cbf import ContentBasedRecommender
from src.behaviour import BehaviourAnalyticsEngine
from src.popularity import PopularityBaseline

def min_max_scale(arr: np.ndarray) -> np.ndarray:
    """Normalize numeric array to [0.0, 1.0]. Returns zeros if range is zero."""
    arr = np.asarray(arr, dtype=np.float32)
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    rng = max_v - min_v
    if rng <= 1e-9:
        return np.zeros_like(arr)
    return (arr - min_v) / rng

class HybridRecommender:
    """
    Production-grade Hybrid Recommender integrating:
    1. Collaborative Filtering (CF): latent SVD factor dot products.
    2. Content-Based Filtering (CBF): TF-IDF cosine similarity between book content and user profile.
    3. User Behaviour Analytics (BEH): exponential time-decayed click/view/wishlist affinity & trending.
    """
    def __init__(
        self,
        cf_model: CollaborativeFilteringRecommender,
        cbf_model: ContentBasedRecommender,
        beh_engine: BehaviourAnalyticsEngine,
        popularity_model: PopularityBaseline,
        books_df: pd.DataFrame,
        user_rated_dict: Optional[Dict[int, Set[int]]] = None,
        default_alpha: float = DEFAULT_ALPHA_CF,
        default_beta: float = DEFAULT_BETA_CBF,
        default_gamma: float = DEFAULT_GAMMA_BEH
    ):
        self.cf_model = cf_model
        self.cbf_model = cbf_model
        self.beh_engine = beh_engine
        self.popularity_model = popularity_model
        self.books_df = books_df.copy()
        
        # Fast metadata lookups
        self.book_meta = self.books_df.set_index("book_id").to_dict(orient="index")
        self.all_book_ids = np.array(self.books_df["book_id"].unique(), dtype=int)
        
        # User rated books set
        self.user_rated_dict: Dict[int, Set[int]] = user_rated_dict or {}

        # Default weights
        self.alpha = default_alpha
        self.beta = default_beta
        self.gamma = default_gamma

    def set_weights(self, alpha: float, beta: float, gamma: float) -> None:
        """Update hybrid component weights."""
        total = alpha + beta + gamma
        if total <= 0:
            raise ValueError("Sum of weights must be greater than zero.")
        self.alpha = alpha / total
        self.beta = beta / total
        self.gamma = gamma / total

    def recommend(
        self,
        user_id: int,
        k: int = 10,
        weights: Optional[Dict[str, float]] = None,
        onboarding_books: Optional[List[int]] = None,
        candidate_pool: Optional[List[int]] = None,
        exclude_rated: bool = True
    ) -> pd.DataFrame:
        """
        Produce top-k hybrid recommendations.
        Min-max normalizes CF, CBF, and BEH components to [0, 1] before linear combination.
        Handles cold-start users (alpha=0, onboarding CBF + popularity + trending) and cold items.
        Returns DataFrame with columns: ['book_id', 'title', 'cf', 'cbf', 'beh', 'final', ...]
        """
        # Determine weights
        if weights is not None:
            a = weights.get("alpha", self.alpha)
            b = weights.get("beta", self.beta)
            g = weights.get("gamma", self.gamma)
            tot = a + b + g
            alpha, beta, gamma = a / tot, b / tot, g / tot
        else:
            alpha, beta, gamma = self.alpha, self.beta, self.gamma

        # Check user cold-start status
        is_known_cf_user = user_id in self.cf_model.user2idx
        is_known_cbf_user = user_id in self.cbf_model.user_profiles
        is_known_beh_user = user_id in self.beh_engine.user_interacted_books

        # Candidates to score
        if candidate_pool is not None:
            candidates = np.array(candidate_pool, dtype=int)
        else:
            candidates = self.all_book_ids

        # Filter out already-rated books if requested
        if exclude_rated:
            if self.user_rated_dict and user_id in self.user_rated_dict:
                rated_set = self.user_rated_dict[user_id]
            else:
                from src.db import get_user_rated_books
                rated_set = get_user_rated_books(user_id)
            if rated_set:
                mask = np.isin(candidates, list(rated_set), invert=True)
                candidates = candidates[mask]

        if len(candidates) == 0:
            return pd.DataFrame(columns=["book_id", "title", "cf", "cbf", "beh", "final"])

        cand_list = candidates.tolist()

        # 1. Collaborative Filtering signal
        if is_known_cf_user:
            raw_cf = self.cf_model.score_candidates(user_id, cand_list)
        else:
            # Cold user has no CF history -> alpha becomes 0
            raw_cf = np.zeros(len(cand_list), dtype=np.float32)
            alpha = 0.0

        # 2. Content-Based signal
        if is_known_cbf_user:
            raw_cbf = self.cbf_model.score_candidates(user_id, cand_list)
        elif onboarding_books and len(onboarding_books) > 0:
            # New user cold-start onboarding with 3 selected books
            onboard_profile = self.cbf_model.build_profile_from_books(onboarding_books)
            raw_cbf = self.cbf_model.score_candidates(user_id, cand_list, user_profile_override=onboard_profile)
        else:
            # Fallback to default book centroid
            raw_cbf = self.cbf_model.score_candidates(user_id, cand_list)

        # 3. Behaviour Analytics signal
        raw_beh = self.beh_engine.score_candidates(user_id, cand_list)

        # 4. Popularity Baseline component ONLY for pure cold start (no CF, no CBF profile, no onboarding)
        has_cbf_signal = is_known_cbf_user or (onboarding_books is not None and len(onboarding_books) > 0)
        if not is_known_cf_user and not has_cbf_signal:
            # Pure cold-start: Popularity baseline supplements behaviour trending
            raw_pop = self.popularity_model.score_candidates(cand_list)
            norm_pop = min_max_scale(raw_pop)
        else:
            norm_pop = np.zeros(len(cand_list), dtype=np.float32)

        # Min-Max Normalization to [0, 1]
        norm_cf = min_max_scale(raw_cf)
        norm_cbf = min_max_scale(raw_cbf)
        norm_beh = min_max_scale(raw_beh)

        # Renormalize active weights
        weight_sum = alpha + beta + gamma
        if weight_sum > 0:
            w_cf, w_cbf, w_beh = alpha / weight_sum, beta / weight_sum, gamma / weight_sum
        else:
            w_cf, w_cbf, w_beh = 0.0, 0.5, 0.5

        # Final Hybrid Score
        if not is_known_cf_user and not has_cbf_signal:
            # Pure cold-start: 50% behaviour trending + 50% Bayesian popularity
            final_scores = 0.50 * norm_beh + 0.50 * norm_pop
        else:
            final_scores = (w_cf * norm_cf) + (w_cbf * norm_cbf) + (w_beh * norm_beh)

        # Rank top-k
        top_k_indices = np.argpartition(final_scores, -k)[-k:] if len(final_scores) > k else np.arange(len(final_scores))
        sorted_top_indices = top_k_indices[np.argsort(-final_scores[top_k_indices])]

        results = []
        for idx in sorted_top_indices:
            bid = int(cand_list[idx])
            meta = self.book_meta.get(bid, {})
            results.append({
                "book_id": bid,
                "title": meta.get("title", f"Book {bid}"),
                "authors": meta.get("authors", "Unknown"),
                "image_url": meta.get("image_url", ""),
                "average_rating": meta.get("average_rating", 0.0),
                "cf": float(norm_cf[idx]),
                "cbf": float(norm_cbf[idx]),
                "beh": float(norm_beh[idx]),
                "final": float(final_scores[idx])
            })

        df_recs = pd.DataFrame(results)
        return df_recs

def grid_search_hybrid_weights(
    hybrid: HybridRecommender,
    val_ratings_df: pd.DataFrame,
    step: float = 0.10,
    sample_users: int = 400,
    k: int = 10,
    seed: int = RANDOM_SEED
) -> Dict[str, float]:
    """
    Tuning strictly on the VALIDATION split.
    Evaluates Hit-Rate / Precision@K / NDCG@K across a grid of (alpha, beta, gamma) where alpha + beta + gamma = 1.0.
    Selects optimal parameters without test set leakage.
    Uses vector caching so candidate scores are calculated once per user, enabling instant grid evaluation.
    """
    print(f"Starting Grid Search on VALIDATION split across {sample_users} validation users (step={step})...")
    rng = np.random.RandomState(seed)
    
    # Filter users who have relevant items (rating >= 4.0) in validation set
    val_relevant = val_ratings_df[val_ratings_df["rating"] >= HIGH_RATING_THRESHOLD]
    val_users = val_relevant["user_id"].unique()
    if len(val_users) > sample_users:
        eval_users = rng.choice(val_users, size=sample_users, replace=False)
    else:
        eval_users = val_users

    # Ground truth dict: user_id -> set of relevant book_ids
    user_ground_truth = (
        val_relevant[val_relevant["user_id"].isin(eval_users)]
        .groupby("user_id")["book_id"]
        .apply(set)
        .to_dict()
    )

    # Precompute (candidates, norm_cf, norm_cbf, norm_beh, gt_books) once per user
    print("Pre-computing component candidate tensors for validation users...")
    cached_user_tensors = []
    all_books = hybrid.all_book_ids

    for uid in eval_users:
        gt_books = user_ground_truth.get(uid, set())
        if not gt_books:
            continue

        # Filter unrated books
        rated_set = hybrid.user_rated_dict.get(uid, set())
        mask = np.isin(all_books, list(rated_set), invert=True)
        candidates = all_books[mask]
        if len(candidates) == 0:
            continue

        cand_list = candidates.tolist()

        # Component scores
        raw_cf = hybrid.cf_model.score_candidates(uid, cand_list)
        raw_cbf = hybrid.cbf_model.score_candidates(uid, cand_list)
        raw_beh = hybrid.beh_engine.score_candidates(uid, cand_list)

        norm_cf = min_max_scale(raw_cf)
        norm_cbf = min_max_scale(raw_cbf)
        norm_beh = min_max_scale(raw_beh)

        cached_user_tensors.append((candidates, norm_cf, norm_cbf, norm_beh, gt_books))

    print(f"Tensors cached for {len(cached_user_tensors)} users. Evaluating weight grid...")

    # Generate grid of (alpha, beta, gamma)
    grid_points = []
    steps = np.arange(0.0, 1.01, step)
    for a in steps:
        for b in steps:
            g = 1.0 - a - b
            if g >= -1e-6:
                g = max(0.0, g)
                grid_points.append((round(float(a), 2), round(float(b), 2), round(float(g), 2)))

    print(f"Evaluating {len(grid_points)} candidate weight combinations...")
    best_ndcg = -1.0
    best_weights = {"alpha": DEFAULT_ALPHA_CF, "beta": DEFAULT_BETA_CBF, "gamma": DEFAULT_GAMMA_BEH}

    for (a, b, g) in grid_points:
        tot = a + b + g
        if tot <= 0:
            continue
        w_cf, w_cbf, w_beh = a / tot, b / tot, g / tot
        ndcg_list = []

        for candidates, norm_cf, norm_cbf, norm_beh, gt_books in cached_user_tensors:
            final_scores = (w_cf * norm_cf) + (w_cbf * norm_cbf) + (w_beh * norm_beh)
            n_cands = len(final_scores)
            top_k_idx = np.argpartition(final_scores, -k)[-k:] if n_cands > k else np.arange(n_cands)
            sorted_top_idx = top_k_idx[np.argsort(-final_scores[top_k_idx])]
            top_bids = candidates[sorted_top_idx]

            dcg = 0.0
            for pos, bid in enumerate(top_bids):
                if bid in gt_books:
                    dcg += 1.0 / np.log2(pos + 2)

            idcg = sum(1.0 / np.log2(pos + 2) for pos in range(min(len(gt_books), k)))
            ndcg = (dcg / idcg) if idcg > 0 else 0.0
            ndcg_list.append(ndcg)

        mean_ndcg = float(np.mean(ndcg_list)) if ndcg_list else 0.0
        if mean_ndcg > best_ndcg:
            best_ndcg = mean_ndcg
            best_weights = {"alpha": a, "beta": b, "gamma": g}

    print(f"Validation Grid Search finished! Best NDCG@{k}: {best_ndcg:.4f} with weights: {best_weights}")
    return best_weights

def run_phase_5() -> None:
    """Load models, tune hybrid weights on validation split, and save artifacts."""
    print("Starting Phase 5: Hybrid Recommender integration & validation tuning...")
    books_df = pd.read_parquet(PROCESSED_BOOKS_PATH)
    train_ratings = pd.read_parquet(PROCESSED_RATINGS_TRAIN_PATH)
    val_ratings = pd.read_parquet(PROCESSED_RATINGS_VAL_PATH)

    # Build user rated books dict
    print("Indexing historical rated books per user...")
    user_rated = train_ratings.groupby("user_id")["book_id"].apply(set).to_dict()

    cf_model = CollaborativeFilteringRecommender.load(CF_MODEL_PATH)
    cbf_model = ContentBasedRecommender.load(CBF_MODEL_PATH)
    beh_engine = BehaviourAnalyticsEngine().fit()
    pop_model = joblib.load(POPULARITY_MODEL_PATH)

    hybrid = HybridRecommender(
        cf_model=cf_model,
        cbf_model=cbf_model,
        beh_engine=beh_engine,
        popularity_model=pop_model,
        books_df=books_df,
        user_rated_dict=user_rated
    )

    # Grid search on validation split only
    best_weights = grid_search_hybrid_weights(hybrid, val_ratings, step=0.10, sample_users=300, k=10)
    joblib.dump(best_weights, HYBRID_CONFIG_PATH)
    print(f"Saved tuned hybrid weights to {HYBRID_CONFIG_PATH}: {best_weights}")

    # Set best weights
    hybrid.set_weights(best_weights["alpha"], best_weights["beta"], best_weights["gamma"])

    # Sanity check on warm user
    sample_uid = list(user_rated.keys())[0]
    recs_warm = hybrid.recommend(user_id=sample_uid, k=5)
    print(f"\nSanity Check -> Warm User {sample_uid} Top-5 Recommendations:")
    print(recs_warm[["book_id", "title", "cf", "cbf", "beh", "final"]])

    # Sanity check on cold user with 3 onboarding books
    onboarding_picks = [1, 2, 3]  # The Hunger Games, Harry Potter, etc.
    recs_cold = hybrid.recommend(user_id=9999999, k=5, onboarding_books=onboarding_picks)
    print(f"\nSanity Check -> Cold User with Onboarding {onboarding_picks} Top-5 Recommendations:")
    print(recs_cold[["book_id", "title", "cf", "cbf", "beh", "final"]])
    print("Phase 5 completed successfully!")

if __name__ == "__main__":
    run_phase_5()

"""
Phase 2: Collaborative Filtering (CF) Module
Implements Matrix Factorization via Truncated SVD and Item-based KNN with cosine distance.
Exposes predict(u, b), score_candidates(u, book_ids), and similar_items(b, k).
"""
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

from src.config import (
    CF_MODEL_PATH,
    CF_SVD_FACTORS,
    CF_KNN_NEIGHBORS,
    CF_KNN_METRIC,
    ID_MAPS_PATH,
    PROCESSED_RATINGS_TRAIN_PATH,
    RANDOM_SEED
)

class CollaborativeFilteringRecommender:
    """
    Hybrid Collaborative Filtering Recommender combining:
    1. Matrix Factorization (SVD) for latent semantic rating predictions.
    2. Item-based Cosine Nearest Neighbors (KNN) for neighbor-based recommendations and item similarity.
    """
    def __init__(
        self,
        n_factors: int = CF_SVD_FACTORS,
        n_neighbors: int = CF_KNN_NEIGHBORS,
        metric: str = CF_KNN_METRIC,
        random_state: int = RANDOM_SEED
    ):
        self.n_factors: int = n_factors
        self.n_neighbors: int = n_neighbors
        self.metric: str = metric
        self.random_state: int = random_state

        # ID Mappings
        self.user2idx: Dict[int, int] = {}
        self.idx2user: Dict[int, int] = {}
        self.book2idx: Dict[int, int] = {}
        self.idx2book: Dict[int, int] = {}

        # SVD Components
        self.svd: Optional[TruncatedSVD] = None
        self.user_factors: Optional[np.ndarray] = None
        self.item_factors: Optional[np.ndarray] = None  # Shape: (n_factors, n_books)
        self.global_mean: float = 3.8
        self.book_means: Dict[int, float] = {}
        self.user_means: Dict[int, float] = {}

        # Item-KNN Components
        self.knn: Optional[NearestNeighbors] = None
        self.item_user_csr: Optional[sp.csr_matrix] = None

    def fit(self, train_df: pd.DataFrame, id_maps: Dict[str, Any]) -> "CollaborativeFilteringRecommender":
        """
        Fit Truncated SVD and Item-based KNN on training interaction matrix.
        """
        print(f"Fitting Collaborative Filtering models (SVD factors={self.n_factors}, KNN neighbors={self.n_neighbors})...")
        self.user2idx = id_maps["user2idx"]
        self.idx2user = id_maps["idx2user"]
        self.book2idx = id_maps["book2idx"]
        self.idx2book = id_maps["idx2book"]

        n_users = len(self.user2idx)
        n_books = len(self.book2idx)

        self.global_mean = float(train_df["rating"].mean())
        book_group = train_df.groupby("book_idx")["rating"].mean()
        self.book_means = book_group.to_dict()
        user_group = train_df.groupby("user_idx")["rating"].mean()
        self.user_means = user_group.to_dict()

        # Build sparse User-Item Matrix
        user_indices = train_df["user_idx"].values
        book_indices = train_df["book_idx"].values
        ratings = train_df["rating"].values.astype(np.float32)

        user_item_csr = sp.csr_matrix((ratings, (user_indices, book_indices)), shape=(n_users, n_books), dtype=np.float32)

        # 1. Fit SVD
        self.svd = TruncatedSVD(n_components=self.n_factors, random_state=self.random_state)
        self.user_factors = self.svd.fit_transform(user_item_csr).astype(np.float32)
        self.item_factors = self.svd.components_.astype(np.float32)  # Shape: (factors, books)

        # 2. Fit Item-Based KNN
        self.item_user_csr = user_item_csr.T.tocsr()  # Shape: (books, users)
        self.knn = NearestNeighbors(n_neighbors=self.n_neighbors, metric=self.metric, algorithm="brute")
        self.knn.fit(self.item_user_csr)

        print(f"CF training complete. Explained variance ratio: {self.svd.explained_variance_ratio_.sum():.4f}")
        return self

    def predict(self, user_id: int, book_id: int, clip: bool = True) -> float:
        """
        Predict rating for user u and book b using SVD.
        Gracefully handles cold-start users or books by falling back to historical means.
        """
        u_idx = self.user2idx.get(user_id)
        b_idx = self.book2idx.get(book_id)

        # Cold user or cold book fallback
        if u_idx is None and b_idx is None:
            return self.global_mean
        if u_idx is None:
            return self.book_means.get(b_idx, self.global_mean)
        if b_idx is None:
            return self.user_means.get(u_idx, self.global_mean)

        pred = float(np.dot(self.user_factors[u_idx], self.item_factors[:, b_idx]))
        if clip:
            pred = max(1.0, min(5.0, pred))
        return pred

    def score_candidates(self, user_id: int, book_ids: List[int]) -> np.ndarray:
        """
        Score a list of candidate books for a given user.
        Vectorized dot product for millisecond latency across thousands of candidates.
        """
        u_idx = self.user2idx.get(user_id)
        
        # Cold start user: return item means
        if u_idx is None:
            scores = np.array([self.book_means.get(self.book2idx.get(bid, -1), self.global_mean) for bid in book_ids], dtype=np.float32)
            return scores

        # Map candidate book IDs to indices
        b_indices = [self.book2idx.get(bid) for bid in book_ids]
        valid_mask = [idx is not None for idx in b_indices]
        
        scores = np.full(len(book_ids), self.global_mean, dtype=np.float32)
        if any(valid_mask):
            valid_b_indices = np.array([idx for idx in b_indices if idx is not None], dtype=int)
            u_vec = self.user_factors[u_idx]  # Shape: (n_factors,)
            q_matrix = self.item_factors[:, valid_b_indices]  # Shape: (n_factors, n_valid)
            computed_scores = np.dot(u_vec, q_matrix)  # Shape: (n_valid,)
            
            # Place back in scores array
            ptr = 0
            for i, is_valid in enumerate(valid_mask):
                if is_valid:
                    scores[i] = computed_scores[ptr]
                    ptr += 1

        return scores

    def similar_items(self, book_id: int, k: int = 10) -> List[Tuple[int, float]]:
        """
        Find top-k similar books using Item-Based KNN with cosine similarity.
        Returns list of (book_id, similarity_score).
        """
        b_idx = self.book2idx.get(book_id)
        if b_idx is None or self.knn is None or self.item_user_csr is None:
            return []

        item_vec = self.item_user_csr[b_idx]
        distances, indices = self.knn.kneighbors(item_vec, n_neighbors=min(k + 1, self.n_neighbors))
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == b_idx:
                continue
            sim_score = max(0.0, 1.0 - float(dist))
            rec_bid = self.idx2book.get(idx)
            if rec_bid is not None:
                results.append((int(rec_bid), sim_score))
            if len(results) >= k:
                break
        return results

    def save(self, path: Union[str, Path] = CF_MODEL_PATH) -> None:
        """Save model artifact to disk."""
        os.makedirs(Path(path).parent, exist_ok=True)
        joblib.dump(self, path)
        print(f"Saved Collaborative Filtering model to {path}")

    @staticmethod
    def load(path: Union[str, Path] = CF_MODEL_PATH) -> "CollaborativeFilteringRecommender":
        """Load model artifact from disk."""
        return joblib.load(path)

def run_phase_2() -> None:
    """Train and persist Collaborative Filtering model."""
    print("Starting Phase 2: Collaborative Filtering training...")
    train_df = pd.read_parquet(PROCESSED_RATINGS_TRAIN_PATH)
    id_maps = joblib.load(ID_MAPS_PATH)

    cf_recommender = CollaborativeFilteringRecommender(
        n_factors=CF_SVD_FACTORS,
        n_neighbors=CF_KNN_NEIGHBORS
    )
    cf_recommender.fit(train_df, id_maps)
    cf_recommender.save()

    # Quick sanity test on sample predictions
    sample_uid = list(id_maps["user2idx"].keys())[0]
    sample_bid = list(id_maps["book2idx"].keys())[0]
    pred_r = cf_recommender.predict(sample_uid, sample_bid)
    sims = cf_recommender.similar_items(sample_bid, k=3)
    cands_scores = cf_recommender.score_candidates(sample_uid, [sample_bid, 1, 2, 3])

    print(f"Sanity Check -> User {sample_uid}, Book {sample_bid}: Predicted Rating = {pred_r:.2f}")
    print(f"Sanity Check -> Candidate scores: {cands_scores}")
    print(f"Sanity Check -> 3 Similar books to {sample_bid}: {sims}")
    print("Phase 2 completed successfully!")

if __name__ == "__main__":
    run_phase_2()

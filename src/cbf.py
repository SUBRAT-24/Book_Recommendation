"""
Phase 3: Content-Based Filtering (CBF) Module
Builds TF-IDF representations from book metadata (title + authors + top tags).
Computes user profile vectors as weighted averages of books rated >= 4.0.
Exposes score_candidates(u, book_ids) and similar_books(b, k).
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
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import (
    CBF_MODEL_PATH,
    CBF_TFIDF_MAX_FEATURES,
    CBF_MIN_DF,
    CBF_MAX_DF,
    HIGH_RATING_THRESHOLD,
    PROCESSED_BOOKS_PATH,
    PROCESSED_RATINGS_TRAIN_PATH
)

class ContentBasedRecommender:
    """
    Content-Based Recommender using TF-IDF text features and cosine similarity.
    User profile is constructed as a rating-weighted average of vectors of books rated >= 4.0.
    """
    def __init__(
        self,
        max_features: int = CBF_TFIDF_MAX_FEATURES,
        min_df: int = CBF_MIN_DF,
        max_df: float = CBF_MAX_DF,
        rating_threshold: float = HIGH_RATING_THRESHOLD
    ):
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.rating_threshold = rating_threshold

        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[sp.csr_matrix] = None  # Shape: (num_books, num_features), L2 normalized
        self.book_id_to_idx: Dict[int, int] = {}
        self.idx_to_book_id: Dict[int, int] = {}
        self.user_profiles: Dict[int, np.ndarray] = {}  # user_id -> L2 normalized vector (num_features,)
        self.default_profile: Optional[np.ndarray] = None

    def fit(self, books_df: pd.DataFrame, train_ratings_df: pd.DataFrame) -> "ContentBasedRecommender":
        """
        Fit TF-IDF vectorizer on combined_text and precompute user preference profiles from train ratings.
        """
        print(f"Fitting Content-Based Filtering TF-IDF on {len(books_df):,} books...")
        # Map books
        self.book_id_to_idx = {int(bid): idx for idx, bid in enumerate(books_df["book_id"])}
        self.idx_to_book_id = {idx: int(bid) for idx, bid in enumerate(books_df["book_id"])}

        # Fit TF-IDF
        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features,
            min_df=self.min_df,
            max_df=self.max_df,
            stop_words="english",
            dtype=np.float32
        )
        raw_tfidf = self.vectorizer.fit_transform(books_df["combined_text"].fillna(""))
        # L2 normalize so cosine similarity is direct dot product
        self.tfidf_matrix = normalize(raw_tfidf, norm="l2", axis=1).tocsr()

        # Mean book vector as default fallback
        mean_vec = np.asarray(self.tfidf_matrix.mean(axis=0)).ravel()
        norm = np.linalg.norm(mean_vec)
        self.default_profile = mean_vec / norm if norm > 0 else mean_vec

        # Precompute user profiles from ratings >= rating_threshold
        print(f"Building user preference profiles (ratings >= {self.rating_threshold})...")
        high_ratings = train_ratings_df[train_ratings_df["rating"] >= self.rating_threshold].copy()
        
        # Keep only books present in book_id_to_idx
        high_ratings["b_idx"] = high_ratings["book_id"].map(self.book_id_to_idx)
        high_ratings = high_ratings.dropna(subset=["b_idx"])
        high_ratings["b_idx"] = high_ratings["b_idx"].astype(int)

        # Build sparse matrix of user high ratings: shape (num_users, num_books)
        unique_users = high_ratings["user_id"].unique()
        user_to_row = {uid: i for i, uid in enumerate(unique_users)}
        
        rows = high_ratings["user_id"].map(user_to_row).values
        cols = high_ratings["b_idx"].values
        # Weight by rating (e.g. 4 -> 4.0, 5 -> 5.0)
        weights = high_ratings["rating"].values.astype(np.float32)

        user_item_weights = sp.csr_matrix((weights, (rows, cols)), shape=(len(unique_users), self.tfidf_matrix.shape[0]))
        
        # User profile matrix = user_item_weights * tfidf_matrix (efficient sparse matrix multiply!)
        print("Computing sparse user profile matrix...")
        user_profiles_matrix = user_item_weights.dot(self.tfidf_matrix)  # Shape: (num_users, num_features)
        user_profiles_normalized = normalize(user_profiles_matrix, norm="l2", axis=1)

        # Store in dict for fast lookup
        self.user_profiles = {
            int(uid): np.asarray(user_profiles_normalized[i].todense()).ravel()
            for uid, i in user_to_row.items()
        }

        print(f"CBF training complete: {len(self.user_profiles):,} user profiles computed across {self.tfidf_matrix.shape[1]} features.")
        return self

    def build_profile_from_books(self, book_ids: List[int], ratings: Optional[List[float]] = None) -> np.ndarray:
        """
        Build an ad-hoc user profile vector from an explicit list of books and ratings.
        Essential for cold-start onboarding (e.g. 3 onboarding books).
        """
        if not book_ids or self.tfidf_matrix is None:
            return self.default_profile.copy()

        indices = [self.book_id_to_idx[bid] for bid in book_ids if bid in self.book_id_to_idx]
        if not indices:
            return self.default_profile.copy()

        if ratings is None or len(ratings) != len(indices):
            weights = np.ones(len(indices), dtype=np.float32)
        else:
            weights = np.array(ratings, dtype=np.float32)

        vectors = self.tfidf_matrix[indices].toarray()  # (n_books, n_features)
        profile = np.average(vectors, axis=0, weights=weights)
        norm = np.linalg.norm(profile)
        if norm > 0:
            profile = profile / norm
        return profile

    def score_candidates(
        self,
        user_id: int,
        book_ids: List[int],
        user_profile_override: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Score a list of candidate books for a user based on cosine similarity with user profile.
        Returns array of similarity scores in [0.0, 1.0].
        """
        if user_profile_override is not None:
            profile = user_profile_override
        else:
            profile = self.user_profiles.get(user_id, self.default_profile)

        if profile is None or self.tfidf_matrix is None:
            return np.zeros(len(book_ids), dtype=np.float32)

        indices = [self.book_id_to_idx.get(bid, -1) for bid in book_ids]
        scores = np.zeros(len(book_ids), dtype=np.float32)

        valid_positions = [i for i, idx in enumerate(indices) if idx != -1]
        if valid_positions:
            valid_indices = [indices[i] for i in valid_positions]
            cand_vectors = self.tfidf_matrix[valid_indices]  # Sparse CSR (n_cand, n_features)
            # Cosine similarity: cand_vectors * profile
            cand_scores = cand_vectors.dot(profile)
            scores[valid_positions] = np.clip(cand_scores, 0.0, 1.0)

        return scores

    def similar_books(self, book_id: int, k: int = 10) -> List[Tuple[int, float]]:
        """
        Find top-k most similar books based on TF-IDF cosine similarity.
        Returns list of (book_id, similarity_score).
        """
        b_idx = self.book_id_to_idx.get(book_id)
        if b_idx is None or self.tfidf_matrix is None:
            return []

        item_vec = self.tfidf_matrix[b_idx]  # Shape: (1, n_features)
        # Dot product with all items
        sims = self.tfidf_matrix.dot(item_vec.T).toarray().ravel()  # Shape: (num_books,)
        # Exclude self
        sims[b_idx] = -1.0

        top_indices = np.argpartition(sims, -k)[-k:]
        sorted_top_indices = top_indices[np.argsort(-sims[top_indices])]

        results = []
        for idx in sorted_top_indices:
            rec_bid = self.idx_to_book_id[idx]
            sim_score = float(sims[idx])
            results.append((int(rec_bid), max(0.0, sim_score)))
        return results

    def save(self, path: Union[str, Path] = CBF_MODEL_PATH) -> None:
        """Save model artifact to disk."""
        os.makedirs(Path(path).parent, exist_ok=True)
        joblib.dump(self, path)
        print(f"Saved Content-Based Filtering model to {path}")

    @staticmethod
    def load(path: Union[str, Path] = CBF_MODEL_PATH) -> "ContentBasedRecommender":
        """Load model artifact from disk."""
        return joblib.load(path)

def run_phase_3() -> None:
    """Train and persist Content-Based Filtering model."""
    print("Starting Phase 3: Content-Based Filtering pipeline...")
    books_df = pd.read_parquet(PROCESSED_BOOKS_PATH)
    train_ratings_df = pd.read_parquet(PROCESSED_RATINGS_TRAIN_PATH)

    cbf = ContentBasedRecommender()
    cbf.fit(books_df, train_ratings_df)
    cbf.save()

    # Sanity checks
    sample_bid = 1  # Harry Potter and the Sorcerer's Stone
    sims = cbf.similar_books(sample_bid, k=4)
    print(f"Sanity Check -> Top similar books to book {sample_bid}: {sims}")
    
    # Check titles of similar books
    sim_titles = books_df[books_df["book_id"].isin([b[0] for b in sims])][["book_id", "title"]].to_dict("records")
    print(f"Similar book titles: {sim_titles}")

    sample_uid = list(cbf.user_profiles.keys())[0]
    scores = cbf.score_candidates(sample_uid, [sample_bid, 2, 3, 4, 5])
    print(f"Sanity Check -> Candidate scores for User {sample_uid}: {scores}")
    print("Phase 3 completed successfully!")

if __name__ == "__main__":
    run_phase_3()


"""
Popularity Recommender Baseline using Bayesian Weighted Rating (IMDb formula):
WR = (v / (v + m)) * R + (m / (v + m)) * C
where v is rating count, R is average rating, m is threshold quantile, and C is global mean.
"""
from typing import Dict, List, Set, Optional
import numpy as np
import pandas as pd

class PopularityBaseline:
    """Bayesian Weighted Rating popularity baseline."""
    def __init__(self, m_quantile: float = 0.70):
        self.m_quantile = m_quantile
        self.m: float = 0.0
        self.C: float = 0.0
        self.book_scores: Dict[int, float] = {}
        self.top_books: List[int] = []

    def fit(self, train_df: pd.DataFrame, books_df: pd.DataFrame) -> "PopularityBaseline":
        """Fit Bayesian weighted rating baseline on train ratings."""
        stats = train_df.groupby("book_id")["rating"].agg(["count", "mean"]).reset_index()
        self.C = float(train_df["rating"].mean())
        self.m = float(stats["count"].quantile(self.m_quantile))

        stats["score"] = (stats["count"] / (stats["count"] + self.m)) * stats["mean"] + \
                         (self.m / (stats["count"] + self.m)) * self.C

        self.book_scores = dict(zip(stats["book_id"].astype(int), stats["score"].astype(float)))
        sorted_stats = stats.sort_values(by="score", ascending=False)
        self.top_books = [int(b) for b in sorted_stats["book_id"].tolist()]
        return self

    def score_candidates(self, book_ids: List[int]) -> np.ndarray:
        """Score candidate book IDs based on global popularity."""
        return np.array([self.book_scores.get(int(b), self.C) for b in book_ids], dtype=np.float32)

    def recommend(self, k: int = 10, exclude_books: Optional[Set[int]] = None) -> List[int]:
        """Recommend top-k popular books excluding specified books."""
        exclude = exclude_books or set()
        recs = [b for b in self.top_books if b not in exclude]
        return recs[:k]


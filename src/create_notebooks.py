"""
Generates the 6 notebooks required for the project:
01_eda.ipynb, 02_cf.ipynb, 03_cbf.ipynb, 04_behaviour.ipynb, 05_hybrid.ipynb, 06_eval.ipynb
"""
import json
import os
from pathlib import Path

def make_nb(cells):
    return {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python", "version": "3.13"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }

def md_cell(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}

def code_cell(code):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [code]}

def build_all_notebooks():
    out_dir = Path("notebooks")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 01_eda.ipynb
    nb1 = make_nb([
        md_cell("# 01: Exploratory Data Analysis (Goodbooks-10k)\nExplores rating distributions, user activity profiles, book popularity long-tails, and top genre tags."),
        code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

books = pd.read_parquet("../data/processed/books_clean.parquet")
train = pd.read_parquet("../data/processed/ratings_train.parquet")
print(f"Cleaned books: {len(books):,}, Training ratings: {len(train):,}")
books[['book_id', 'title', 'authors', 'average_rating', 'top_tags']].head()"""),
        code_cell("""print("Rating distribution:")
print(train['rating'].value_counts().sort_index())"""),
        code_cell("""plt.figure(figsize=(7, 4))
train['rating'].value_counts().sort_index().plot(kind='bar', color='#3B82F6')
plt.title('Goodbooks-10k Rating Distribution')
plt.xlabel('Rating (1-5)')
plt.ylabel('Count')
plt.show()""")
    ])

    # 02_cf.ipynb
    nb2 = make_nb([
        md_cell("# 02: Collaborative Filtering (Truncated SVD & Item-KNN)\nInspects latent matrix decomposition, singular value variance ratios, and cosine item similarities."),
        code_cell("""import sys, joblib
sys.path.insert(0, "..")
from src.cf import CollaborativeFilteringRecommender

cf = CollaborativeFilteringRecommender.load("../models/cf_model.joblib")
print(f"SVD Factors: {cf.n_factors}, User latent factors shape: {cf.user_factors.shape}")
print("Explained variance ratio sum:", cf.svd.explained_variance_ratio_.sum())"""),
        code_cell("""print("Top-5 Nearest Neighbors to Book 1 (Harry Potter / The Hunger Games):")
for rec_bid, sim in cf.similar_items(1, k=5):
    print(f"Book {rec_bid} (Cosine Similarity: {sim:.3f})")""")
    ])

    # 03_cbf.ipynb
    nb3 = make_nb([
        md_cell("# 03: Content-Based Filtering (TF-IDF & Preference Centroids)\nEvaluates textual feature vectors and high-rating weighted user taste profiles."),
        code_cell("""import sys, joblib
sys.path.insert(0, "..")
from src.cbf import ContentBasedRecommender

cbf = ContentBasedRecommender.load("../models/cbf_model.joblib")
print(f"Vocabulary size: {cbf.tfidf_matrix.shape[1]}, Active User Profiles: {len(cbf.user_profiles):,}")"""),
        code_cell("""print("Content-based similarity matches for Book 1:")
for rec_bid, sim in cbf.similar_books(1, k=5):
    print(f"Book {rec_bid} (TF-IDF Cosine Similarity: {sim:.3f})")""")
    ])

    # 04_behaviour.ipynb
    nb4 = make_nb([
        md_cell("# 04: User Behaviour Analytics & Clickstream Decay\nAnalyzes exponential time-decayed interaction affinity, trending velocity, and SQLite persistence."),
        code_cell("""import sys
sys.path.insert(0, "..")
from src.behaviour import BehaviourAnalyticsEngine

beh = BehaviourAnalyticsEngine(db_path="../data/processed/recsys.db").fit()
print("Top 5 trending books in the past 14 days:")
for bid, score in beh.get_trending_books(5):
    print(f"Book {bid}: Momentum Score = {score:.2f}")""")
    ])

    # 05_hybrid.ipynb
    nb5 = make_nb([
        md_cell("# 05: Hybrid Recommendation & Validation Grid Search\nDemonstrates min-max normalization, component score linear combination, and validation hyperparameter tuning."),
        code_cell("""import sys, joblib
sys.path.insert(0, "..")
from src.config import HYBRID_CONFIG_PATH

weights = joblib.load(HYBRID_CONFIG_PATH)
print("Optimal validation-tuned hybrid weights:")
for k, v in weights.items():
    print(f"  {k}: {v}")""")
    ])

    # 06_eval.ipynb
    nb6 = make_nb([
        md_cell("# 06: Comprehensive Benchmarking & Ablation Analysis\nEvaluates RMSE, MAE, P@K, R@K, NDCG@K, MAP@K, component ablations, and cold-start cohorts."),
        code_cell("""import pandas as pd
from IPython.display import display

results = pd.read_csv("../reports/results.csv")
display(results)""")
    ])

    notebooks = {
        "01_eda.ipynb": nb1,
        "02_cf.ipynb": nb2,
        "03_cbf.ipynb": nb3,
        "04_behaviour.ipynb": nb4,
        "05_hybrid.ipynb": nb5,
        "06_eval.ipynb": nb6
    }

    for fname, nb in notebooks.items():
        p = out_dir / fname
        with open(p, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=2)
        print(f"Created {p}")

if __name__ == "__main__":
    build_all_notebooks()


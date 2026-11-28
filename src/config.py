"""
Configuration and Hyperparameters for Hybrid Book Recommendation System.
Centralizes all file paths, seeds, thresholds, and model parameters.
"""
import os
import tempfile
from pathlib import Path

# Suppress Matplotlib cache directory warning on non-standard Windows paths
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib_book_recsys"))

# Root directory
ROOT_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Artifact directories
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"
APP_DIR = ROOT_DIR / "app"

# Raw file paths
RAW_BOOKS_PATH = RAW_DATA_DIR / "books.csv"
RAW_RATINGS_PATH = RAW_DATA_DIR / "ratings.csv"
RAW_BOOK_TAGS_PATH = RAW_DATA_DIR / "book_tags.csv"
RAW_TAGS_PATH = RAW_DATA_DIR / "tags.csv"
RAW_TO_READ_PATH = RAW_DATA_DIR / "to_read.csv"

# Processed file paths
PROCESSED_BOOKS_PATH = PROCESSED_DATA_DIR / "books_clean.parquet"
PROCESSED_RATINGS_TRAIN_PATH = PROCESSED_DATA_DIR / "ratings_train.parquet"
PROCESSED_RATINGS_VAL_PATH = PROCESSED_DATA_DIR / "ratings_val.parquet"
PROCESSED_RATINGS_TEST_PATH = PROCESSED_DATA_DIR / "ratings_test.parquet"
PROCESSED_COLD_USERS_PATH = PROCESSED_DATA_DIR / "ratings_cold_users.parquet"
PROCESSED_EVENTS_PATH = PROCESSED_DATA_DIR / "simulated_events.parquet"
ID_MAPS_PATH = PROCESSED_DATA_DIR / "id_mappings.joblib"
DB_PATH = PROCESSED_DATA_DIR / "recsys.db"

# Model artifact paths
CF_MODEL_PATH = MODELS_DIR / "cf_model.joblib"
CBF_MODEL_PATH = MODELS_DIR / "cbf_model.joblib"
POPULARITY_MODEL_PATH = MODELS_DIR / "popularity_model.joblib"
BEHAVIOUR_MODEL_PATH = MODELS_DIR / "behaviour_engine.joblib"
HYBRID_CONFIG_PATH = MODELS_DIR / "hybrid_weights.joblib"
EVALUATION_RESULTS_PATH = REPORTS_DIR / "results.csv"

# Hyperparameters & Constants
RANDOM_SEED = 42

# Data filtering
MIN_USER_RATINGS = 5
MIN_BOOK_RATINGS = 5
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10
HIGH_RATING_THRESHOLD = 4.0

# Collaborative Filtering (CF) Parameters
CF_SVD_FACTORS = 50
CF_KNN_NEIGHBORS = 30
CF_KNN_METRIC = "cosine"
CF_SHRINKAGE = 10.0

# Content-Based Filtering (CBF) Parameters
CBF_TOP_TAGS_PER_BOOK = 10
CBF_TFIDF_MAX_FEATURES = 10000
CBF_MIN_DF = 2
CBF_MAX_DF = 0.8

# Behaviour Analytics Parameters
EVENT_WEIGHTS = {
    "view": 0.8,
    "click": 1.5,
    "search": 1.5,
    "wishlist": 4.0,
    "rating": 2.5,
    "review": 4.5,
    "high_rating": 5.0
}
BEHAVIOUR_TIME_DECAY_HALF_LIFE_DAYS = 30.0
BEHAVIOUR_TRENDING_WINDOW_DAYS = 14

# Hybrid Recommender Default Weights (40% CF / 40% CBF / 20% Behaviour)
DEFAULT_ALPHA_CF = 0.40
DEFAULT_BETA_CBF = 0.40
DEFAULT_GAMMA_BEH = 0.20

# Evaluation Parameters
EVAL_K_LIST = [5, 10, 20]

# Ensure pickle compatibility across diverse modules and scripts
def register_pickle_compatibility():
    """Maps custom recommender classes into __main__ namespace for portable unpickling."""
    import sys
    try:
        import __main__
        from src.cf import CollaborativeFilteringRecommender
        from src.cbf import ContentBasedRecommender
        from src.behaviour import BehaviourAnalyticsEngine
        from src.popularity import PopularityBaseline

        setattr(__main__, "CollaborativeFilteringRecommender", CollaborativeFilteringRecommender)
        setattr(__main__, "ContentBasedRecommender", ContentBasedRecommender)
        setattr(__main__, "BehaviourAnalyticsEngine", BehaviourAnalyticsEngine)
        setattr(__main__, "PopularityBaseline", PopularityBaseline)
    except Exception:
        pass

register_pickle_compatibility()


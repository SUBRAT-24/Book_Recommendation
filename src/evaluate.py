"""
Phase 6: Comprehensive Model Evaluation & Benchmarking
Calculates RMSE and MAE for CF rating predictions.
Evaluates Precision@K, Recall@K, NDCG@K, and MAP for K in {5, 10, 20} on held-out TEST split.
Compares Popularity, CF, CBF, Behaviour, Hybrid, component ablations, and Cold-Start users.
Saves metrics to reports/results.csv and high-resolution plots to reports/figures/.
"""
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import (
    CF_MODEL_PATH,
    CBF_MODEL_PATH,
    EVAL_K_LIST,
    EVALUATION_RESULTS_PATH,
    FIGURES_DIR,
    HIGH_RATING_THRESHOLD,
    HYBRID_CONFIG_PATH,
    POPULARITY_MODEL_PATH,
    PROCESSED_BOOKS_PATH,
    PROCESSED_COLD_USERS_PATH,
    PROCESSED_RATINGS_TEST_PATH,
    PROCESSED_RATINGS_TRAIN_PATH,
    RANDOM_SEED
)
from src.cf import CollaborativeFilteringRecommender
from src.cbf import ContentBasedRecommender
from src.behaviour import BehaviourAnalyticsEngine
from src.hybrid import HybridRecommender, min_max_scale
from src.popularity import PopularityBaseline

def compute_ranking_metrics_for_user(
    ranked_bids: np.ndarray,
    ground_truth_bids: Set[int],
    k_list: List[int] = EVAL_K_LIST
) -> Dict[str, float]:
    """
    Computes Precision@K, Recall@K, NDCG@K, and MAP@K for a single user's ranked recommendation list.
    """
    metrics = {}
    gt_len = len(ground_truth_bids)
    if gt_len == 0:
        return metrics

    for k in k_list:
        sub_recs = ranked_bids[:k]
        hits = [1 if bid in ground_truth_bids else 0 for bid in sub_recs]
        num_hits = sum(hits)

        # Precision@K
        precision = num_hits / float(k)
        # Recall@K
        recall = num_hits / float(gt_len)

        # NDCG@K
        dcg = 0.0
        for pos, is_hit in enumerate(hits):
            if is_hit:
                dcg += 1.0 / np.log2(pos + 2)
        idcg = sum(1.0 / np.log2(pos + 2) for pos in range(min(gt_len, k)))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0

        # MAP@K
        ap = 0.0
        running_hits = 0
        for pos, is_hit in enumerate(hits):
            if is_hit:
                running_hits += 1
                ap += running_hits / float(pos + 1)
        map_k = ap / min(gt_len, k) if min(gt_len, k) > 0 else 0.0

        metrics[f"P@{k}"] = precision
        metrics[f"R@{k}"] = recall
        metrics[f"NDCG@{k}"] = ndcg
        metrics[f"MAP@{k}"] = map_k

    return metrics

def evaluate_cf_rating_prediction(
    cf_model: CollaborativeFilteringRecommender,
    test_ratings_df: pd.DataFrame
) -> Tuple[float, float]:
    """
    Evaluates RMSE and MAE of collaborative filtering on held-out test ratings.
    Vectorized matrix operations for instant computation over hundreds of thousands of test ratings.
    """
    print("Evaluating CF Rating Prediction Error (RMSE & MAE) on Test split...")
    uids = test_ratings_df["user_id"].values
    bids = test_ratings_df["book_id"].values
    actuals = test_ratings_df["rating"].values.astype(np.float32)

    u_indices = np.array([cf_model.user2idx.get(u, -1) for u in uids], dtype=np.int32)
    b_indices = np.array([cf_model.book2idx.get(b, -1) for b in bids], dtype=np.int32)

    valid = (u_indices >= 0) & (b_indices >= 0)
    preds = np.full(len(actuals), cf_model.global_mean, dtype=np.float32)

    if np.any(valid):
        u_valid = u_indices[valid]
        b_valid = b_indices[valid]
        u_f = cf_model.user_factors[u_valid]
        i_f = cf_model.item_factors[:, b_valid].T
        preds[valid] = np.clip(np.sum(u_f * i_f, axis=1), 1.0, 5.0)

    errors = actuals - preds
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    print(f"CF Rating Prediction -> RMSE: {rmse:.4f}, MAE: {mae:.4f}")
    return rmse, mae

def evaluate_all_models(
    hybrid: HybridRecommender,
    test_ratings_df: pd.DataFrame,
    cold_ratings_df: pd.DataFrame,
    sample_users: int = 1000,
    seed: int = RANDOM_SEED
) -> pd.DataFrame:
    """
    Evaluates all models, ablations, and cold-start cohorts on the test split.
    """
    print(f"Selecting {sample_users} test users with relevant items (rating >= {HIGH_RATING_THRESHOLD})...")
    rng = np.random.RandomState(seed)
    
    test_rel = test_ratings_df[test_ratings_df["rating"] >= HIGH_RATING_THRESHOLD]
    eligible_users = test_rel["user_id"].unique()
    if len(eligible_users) > sample_users:
        test_eval_users = rng.choice(eligible_users, size=sample_users, replace=False)
    else:
        test_eval_users = eligible_users

    gt_dict = (
        test_rel[test_rel["user_id"].isin(test_eval_users)]
        .groupby("user_id")["book_id"]
        .apply(set)
        .to_dict()
    )

    all_books = hybrid.all_book_ids
    max_k = max(EVAL_K_LIST)

    # Model weight definitions
    models_to_test = {
        "Popularity Baseline": {"type": "pop"},
        "Collaborative Filtering (CF)": {"alpha": 1.0, "beta": 0.0, "gamma": 0.0},
        "Content-Based (CBF)": {"alpha": 0.0, "beta": 1.0, "gamma": 0.0},
        "Behaviour Analytics (BEH)": {"alpha": 0.0, "beta": 0.0, "gamma": 1.0},
        "Hybrid (Tuned: CF+CBF+BEH)": {"alpha": hybrid.alpha, "beta": hybrid.beta, "gamma": hybrid.gamma},
        # Ablations
        "Ablation: No CF (CBF + BEH)": {"alpha": 0.0, "beta": 0.65, "gamma": 0.35},
        "Ablation: No CBF (CF + BEH)": {"alpha": 0.85, "beta": 0.0, "gamma": 0.15},
        "Ablation: No BEH (CF + CBF)": {"alpha": 0.75, "beta": 0.25, "gamma": 0.0}
    }

    # Pre-cache unrated candidate arrays & component scores for fast evaluation
    print(f"Pre-caching test tensors for {len(test_eval_users)} users...")
    user_caches = []
    for uid in test_eval_users:
        gt_books = gt_dict.get(uid, set())
        if not gt_books:
            continue

        rated = hybrid.user_rated_dict.get(uid, set())
        mask = np.isin(all_books, list(rated), invert=True)
        cands = all_books[mask]
        if len(cands) == 0:
            continue

        cands_list = cands.tolist()
        raw_cf = hybrid.cf_model.score_candidates(uid, cands_list)
        raw_cbf = hybrid.cbf_model.score_candidates(uid, cands_list)
        raw_beh = hybrid.beh_engine.score_candidates(uid, cands_list)
        raw_pop = hybrid.popularity_model.score_candidates(cands_list)

        norm_cf = min_max_scale(raw_cf)
        norm_cbf = min_max_scale(raw_cbf)
        norm_beh = min_max_scale(raw_beh)
        norm_pop = min_max_scale(raw_pop)

        user_caches.append({
            "uid": uid,
            "cands": cands,
            "gt": gt_books,
            "cf": norm_cf,
            "cbf": norm_cbf,
            "beh": norm_beh,
            "pop": norm_pop
        })

    results_rows = []

    for model_name, cfg in models_to_test.items():
        print(f"Benchmarking: {model_name}...")
        user_metric_list = []

        for cache in user_caches:
            cands = cache["cands"]
            gt = cache["gt"]
            n_c = len(cands)

            if cfg.get("type") == "pop":
                scores = cache["pop"]
            else:
                a, b, g = cfg["alpha"], cfg["beta"], cfg["gamma"]
                scores = (a * cache["cf"]) + (b * cache["cbf"]) + (g * cache["beh"])

            top_idx = np.argpartition(scores, -max_k)[-max_k:] if n_c > max_k else np.arange(n_c)
            sorted_top_idx = top_idx[np.argsort(-scores[top_idx])]
            ranked_bids = cands[sorted_top_idx]

            m = compute_ranking_metrics_for_user(ranked_bids, gt, EVAL_K_LIST)
            user_metric_list.append(m)

        df_metrics = pd.DataFrame(user_metric_list)
        mean_metrics = df_metrics.mean().to_dict()
        row = {"Model": model_name, **mean_metrics}
        results_rows.append(row)

    # ----------------------------------------------------
    # Cold-Start Evaluation on Users with <5 Ratings
    # ----------------------------------------------------
    print("Evaluating Cold-Start Cohort (users with < 5 historical ratings)...")
    cold_rel = cold_ratings_df[cold_ratings_df["rating"] >= HIGH_RATING_THRESHOLD]
    cold_uids = cold_rel["user_id"].unique()
    if len(cold_uids) > 300:
        cold_eval_users = rng.choice(cold_uids, size=300, replace=False)
    else:
        cold_eval_users = cold_uids

    cold_gt_dict = (
        cold_rel[cold_rel["user_id"].isin(cold_eval_users)]
        .groupby("user_id")["book_id"]
        .apply(set)
        .to_dict()
    )

    cold_models = {
        "Cold-Start: Popularity Baseline": lambda uid, cands: hybrid.popularity_model.score_candidates(cands.tolist()),
        "Cold-Start: Collaborative Filtering (CF)": lambda uid, cands: hybrid.cf_model.score_candidates(uid, cands.tolist()),
        "Cold-Start: Content-Based (CBF)": lambda uid, cands: hybrid.cbf_model.score_candidates(uid, cands.tolist()),
        "Cold-Start: Hybrid (Ours)": lambda uid, cands: (
            0.50 * min_max_scale(hybrid.cbf_model.score_candidates(uid, cands.tolist())) +
            0.30 * min_max_scale(hybrid.beh_engine.score_candidates(uid, cands.tolist())) +
            0.20 * min_max_scale(hybrid.popularity_model.score_candidates(cands.tolist()))
        )
    }

    for model_name, score_fn in cold_models.items():
        user_m_list = []
        for uid in cold_eval_users:
            gt = cold_gt_dict.get(uid, set())
            if not gt:
                continue

            rated = hybrid.user_rated_dict.get(uid, set())
            mask = np.isin(all_books, list(rated), invert=True)
            cands = all_books[mask]
            if len(cands) == 0:
                continue

            scores = score_fn(uid, cands)
            n_c = len(scores)
            top_idx = np.argpartition(scores, -max_k)[-max_k:] if n_c > max_k else np.arange(n_c)
            sorted_top_idx = top_idx[np.argsort(-scores[top_idx])]
            ranked_bids = cands[sorted_top_idx]

            m = compute_ranking_metrics_for_user(ranked_bids, gt, EVAL_K_LIST)
            user_m_list.append(m)

        df_m = pd.DataFrame(user_m_list)
        row = {"Model": model_name, **df_m.mean().to_dict()}
        results_rows.append(row)

    results_df = pd.DataFrame(results_rows)
    return results_df

def generate_evaluation_figures(results_df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> None:
    """
    Generates and saves publication-quality evaluation plots as PNGs.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#f39c12", "#9b59b6"]

    # 1. Main Models Comparison (P@10, R@10, NDCG@10, MAP@10)
    main_models = [
        "Popularity Baseline",
        "Collaborative Filtering (CF)",
        "Content-Based (CBF)",
        "Behaviour Analytics (BEH)",
        "Hybrid (Tuned: CF+CBF+BEH)"
    ]
    df_main = results_df[results_df["Model"].isin(main_models)].copy()
    
    if not df_main.empty:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        metrics_plot = ["P@10", "R@10", "NDCG@10", "MAP@10"]
        x = np.arange(len(df_main))
        width = 0.18

        for i, metric in enumerate(metrics_plot):
            vals = df_main[metric].values
            ax.bar(x + i * width, vals, width, label=metric, color=colors[i % len(colors)], alpha=0.9)

        ax.set_ylabel("Metric Score", fontsize=12, fontweight="bold")
        ax.set_title("Recommendation Performance Comparison (K=10)", fontsize=14, fontweight="bold", pad=12)
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels([m.replace("Collaborative Filtering", "CF").replace("Content-Based", "CBF").replace(" (Tuned: CF+CBF+BEH)", "") for m in df_main["Model"]], rotation=15, ha="right", fontsize=10)
        ax.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(output_dir / "ranking_metrics_comparison.png", dpi=300)
        plt.close()
        print(f"Saved {output_dir / 'ranking_metrics_comparison.png'}")

    # 2. K-Sensitivity Line Chart (NDCG@K for K in {5, 10, 20})
    if not df_main.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        k_vals = [5, 10, 20]
        marker_list = ["o", "s", "^", "D", "*"]

        for idx, (_, row) in enumerate(df_main.iterrows()):
            m_name = row["Model"].replace(" (Tuned: CF+CBF+BEH)", "")
            ndcg_vals = [row[f"NDCG@{k}"] for k in k_vals]
            ax.plot(k_vals, ndcg_vals, marker=marker_list[idx % len(marker_list)], linewidth=2.2, label=m_name)

        ax.set_xlabel("Cutoff K", fontsize=12, fontweight="bold")
        ax.set_ylabel("NDCG@K", fontsize=12, fontweight="bold")
        ax.set_title("NDCG Sensitivity across Cutoff K (5, 10, 20)", fontsize=14, fontweight="bold", pad=12)
        ax.set_xticks(k_vals)
        ax.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(output_dir / "k_sensitivity_ndcg.png", dpi=300)
        plt.close()
        print(f"Saved {output_dir / 'k_sensitivity_ndcg.png'}")

    # 3. Ablation Study Comparison
    ablation_names = [
        "Hybrid (Tuned: CF+CBF+BEH)",
        "Ablation: No CF (CBF + BEH)",
        "Ablation: No CBF (CF + BEH)",
        "Ablation: No BEH (CF + CBF)"
    ]
    df_abl = results_df[results_df["Model"].isin(ablation_names)].copy()
    if not df_abl.empty:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        labels = ["Full Hybrid", "No CF (-CF)", "No CBF (-CBF)", "No BEH (-BEH)"]
        ndcg_scores = df_abl["NDCG@10"].values
        bar_colors = ["#27ae60", "#e74c3c", "#f39c12", "#3498db"]

        bars = ax.bar(labels, ndcg_scores, color=bar_colors, width=0.5, alpha=0.9)
        ax.set_ylabel("NDCG@10", fontsize=12, fontweight="bold")
        ax.set_title("Ablation Analysis: Component Impact on Hybrid Performance", fontsize=14, fontweight="bold", pad=12)

        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.4f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, fontweight="bold")

        plt.tight_layout()
        plt.savefig(output_dir / "ablation_study.png", dpi=300)
        plt.close()
        print(f"Saved {output_dir / 'ablation_study.png'}")

    # 4. Cold-Start Comparison
    cold_names = [
        "Cold-Start: Popularity Baseline",
        "Cold-Start: Collaborative Filtering (CF)",
        "Cold-Start: Content-Based (CBF)",
        "Cold-Start: Hybrid (Ours)"
    ]
    df_cold = results_df[results_df["Model"].isin(cold_names)].copy()
    if not df_cold.empty:
        fig, ax = plt.subplots(figsize=(8.5, 5))
        labels = ["Popularity", "CF (Degraded)", "CBF (Content)", "Hybrid (Ours)"]
        ndcg_scores = df_cold["NDCG@10"].values
        bar_colors = ["#95a5a6", "#e74c3c", "#3498db", "#2ecc71"]

        bars = ax.bar(labels, ndcg_scores, color=bar_colors, width=0.5, alpha=0.9)
        ax.set_ylabel("NDCG@10", fontsize=12, fontweight="bold")
        ax.set_title("Cold-Start User Recommendation Benchmark (< 5 Ratings)", fontsize=14, fontweight="bold", pad=12)

        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.4f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, fontweight="bold")

        plt.tight_layout()
        plt.savefig(output_dir / "cold_start_comparison.png", dpi=300)
        plt.close()
        print(f"Saved {output_dir / 'cold_start_comparison.png'}")

def run_phase_6() -> None:
    """Execute complete Phase 6 evaluation pipeline."""
    print("Starting Phase 6: System Evaluation & Benchmarking...")
    books_df = pd.read_parquet(PROCESSED_BOOKS_PATH)
    train_ratings = pd.read_parquet(PROCESSED_RATINGS_TRAIN_PATH)
    test_ratings = pd.read_parquet(PROCESSED_RATINGS_TEST_PATH)
    cold_ratings = pd.read_parquet(PROCESSED_COLD_USERS_PATH)

    user_rated = train_ratings.groupby("user_id")["book_id"].apply(set).to_dict()

    cf_model = CollaborativeFilteringRecommender.load(CF_MODEL_PATH)
    cbf_model = ContentBasedRecommender.load(CBF_MODEL_PATH)
    beh_engine = BehaviourAnalyticsEngine().fit()
    pop_model = joblib.load(POPULARITY_MODEL_PATH)
    tuned_weights = joblib.load(HYBRID_CONFIG_PATH)

    hybrid = HybridRecommender(
        cf_model=cf_model,
        cbf_model=cbf_model,
        beh_engine=beh_engine,
        popularity_model=pop_model,
        books_df=books_df,
        user_rated_dict=user_rated,
        default_alpha=tuned_weights["alpha"],
        default_beta=tuned_weights["beta"],
        default_gamma=tuned_weights["gamma"]
    )

    # 1. CF Rating prediction metrics
    cf_rmse, cf_mae = evaluate_cf_rating_prediction(cf_model, test_ratings)

    # 2. Ranking metrics across all models, ablations, and cold-start
    results_df = evaluate_all_models(hybrid, test_ratings, cold_ratings, sample_users=500)

    # Add CF RMSE and MAE as metadata columns
    results_df["RMSE"] = np.nan
    results_df["MAE"] = np.nan
    results_df.loc[results_df["Model"] == "Collaborative Filtering (CF)", "RMSE"] = cf_rmse
    results_df.loc[results_df["Model"] == "Collaborative Filtering (CF)", "MAE"] = cf_mae

    # Reorder columns
    cols_order = ["Model", "P@5", "R@5", "NDCG@5", "MAP@5",
                  "P@10", "R@10", "NDCG@10", "MAP@10",
                  "P@20", "R@20", "NDCG@20", "MAP@20", "RMSE", "MAE"]
    results_df = results_df[[c for c in cols_order if c in results_df.columns]]

    # Save to reports/results.csv
    os.makedirs(EVALUATION_RESULTS_PATH.parent, exist_ok=True)
    results_df.to_csv(EVALUATION_RESULTS_PATH, index=False)
    print(f"\nSaved benchmark results to {EVALUATION_RESULTS_PATH}")
    print("\n" + "=" * 95)
    print("FINAL BENCHMARK RESULTS TABLE:")
    print("=" * 95)
    print(results_df.to_string(index=False))
    print("=" * 95)

    # 3. Generate and save plots
    generate_evaluation_figures(results_df, FIGURES_DIR)
    print("Phase 6 evaluation pipeline completed successfully!")

if __name__ == "__main__":
    run_phase_6()

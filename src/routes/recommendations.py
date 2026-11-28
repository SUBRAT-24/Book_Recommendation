"""
Hybrid, Collaborative Filtering, Content-Based, and Behaviour Recommendation Routes (`/api/recommendations`).
"""
import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field

from src.auth_utils import get_optional_current_user
from src.config import DEFAULT_ALPHA_CF, DEFAULT_BETA_CBF, DEFAULT_GAMMA_BEH
from src.engine_state import (
    enrich_recommendations,
    get_engine,
    sync_user_cbf_profile,
    top_cbf_terms_for_user,
)

router = APIRouter(prefix="/api/recommendations", tags=["Recommendations"])


class ColdStartRequest(BaseModel):
    book_ids: list[int] = Field(..., min_length=1, description="Selected starter book IDs")
    k: int = Field(10, ge=1, le=50)
    beta: float = Field(0.65, ge=0.0, le=1.0)
    gamma: float = Field(0.35, ge=0.0, le=1.0)


def _resolve_target_user(
    user_id: Optional[int],
    current_user: Optional[Dict[str, Any]],
) -> int:
    if isinstance(user_id, int):
        return int(user_id)
    if isinstance(current_user, dict):
        return int(current_user["user_id"])
    return 1


def _run_weighted_recommendation(
    target_uid: int,
    k: int,
    alpha: float,
    beta: float,
    gamma: float,
    mode_label: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    engine = get_engine()
    hybrid = engine["hybrid"]

    sync_user_cbf_profile(target_uid, engine)
    weights = {"alpha": float(alpha), "beta": float(beta), "gamma": float(gamma)}
    recs_df = hybrid.recommend(user_id=target_uid, k=k, weights=weights, exclude_rated=True)
    latency_ms = round((time.perf_counter() - t0) * 1000, 2)

    cf_active = target_uid in engine["cf_model"].user2idx
    cbf_active = target_uid in engine["cbf_model"].user_profiles
    return {
        "user_id": target_uid,
        "k": k,
        "mode": mode_label,
        "weights": weights,
        "algorithm_trace": {
            "cf_active": cf_active,
            "cf_algorithm": "Truncated SVD (50 latent factors)" if cf_active else "Inactive (Cold-Start Fallback)",
            "cbf_active": cbf_active,
            "cbf_algorithm": "TF-IDF Cosine Centroid" if cbf_active else "Global Popularity Fallback",
            "beh_algorithm": "Exponential Time Decay (t1/2=30d) + Momentum",
            "latency_ms": latency_ms,
            "top_taste_terms": top_cbf_terms_for_user(target_uid, engine),
        },
        "recommendations": enrich_recommendations(recs_df, engine["meta_lookup"]),
    }


@router.get("/hybrid")
def recommend_hybrid(
    user_id: Optional[int] = Query(None),
    k: int = Query(10, ge=1, le=50),
    alpha: float = Query(DEFAULT_ALPHA_CF, ge=0.0, le=1.0),
    beta: float = Query(DEFAULT_BETA_CBF, ge=0.0, le=1.0),
    gamma: float = Query(DEFAULT_GAMMA_BEH, ge=0.0, le=1.0),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
    """Combined Hybrid recommendations using normalized 0.40*CF + 0.40*CBF + 0.20*BEH (configurable)."""
    uid = _resolve_target_user(user_id, current_user)
    k_num = k if isinstance(k, int) else 10
    a = float(alpha) if isinstance(alpha, (int, float)) else DEFAULT_ALPHA_CF
    b = float(beta) if isinstance(beta, (int, float)) else DEFAULT_BETA_CBF
    g = float(gamma) if isinstance(gamma, (int, float)) else DEFAULT_GAMMA_BEH
    return _run_weighted_recommendation(uid, k_num, a, b, g, "hybrid")


@router.get("/collaborative")
def recommend_collaborative(
    user_id: Optional[int] = Query(None),
    k: int = Query(10, ge=1, le=50),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
    """Collaborative Filtering recommendations (with popular/content fallback for new users)."""
    uid = _resolve_target_user(user_id, current_user)
    k_num = k if isinstance(k, int) else 10
    return _run_weighted_recommendation(uid, k_num, 1.0, 0.0, 0.0, "collaborative")


@router.get("/content-based")
def recommend_content_based(
    user_id: Optional[int] = Query(None),
    k: int = Query(10, ge=1, le=50),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
    """Content-Based TF-IDF Cosine similarity recommendations from preferences & rated books."""
    uid = _resolve_target_user(user_id, current_user)
    k_num = k if isinstance(k, int) else 10
    return _run_weighted_recommendation(uid, k_num, 0.0, 1.0, 0.0, "content-based")


@router.get("/behaviour")
def recommend_behaviour(
    user_id: Optional[int] = Query(None),
    k: int = Query(10, ge=1, le=50),
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_current_user),
):
    """Behaviour Analytics time-decayed interactions + trending momentum recommendations."""
    uid = _resolve_target_user(user_id, current_user)
    k_num = k if isinstance(k, int) else 10
    return _run_weighted_recommendation(uid, k_num, 0.0, 0.0, 1.0, "behaviour")


@router.get("/user/{user_id}")
def get_user_recommendations(
    user_id: int,
    k: int = Query(10, ge=1, le=50),
    alpha: Optional[float] = Query(None, ge=0.0, le=1.0),
    beta: Optional[float] = Query(None, ge=0.0, le=1.0),
    gamma: Optional[float] = Query(None, ge=0.0, le=1.0),
):
    """Preserved per-user recommendation endpoint."""
    k_num = k if isinstance(k, int) else 10
    a = float(alpha) if isinstance(alpha, (int, float)) else DEFAULT_ALPHA_CF
    b = float(beta) if isinstance(beta, (int, float)) else DEFAULT_BETA_CBF
    g = float(gamma) if isinstance(gamma, (int, float)) else DEFAULT_GAMMA_BEH
    return _run_weighted_recommendation(user_id, k_num, a, b, g, "hybrid")


@router.post("/cold-start")
def get_cold_start_recommendations(payload: ColdStartRequest):
    """Cold-start recommendations seeded from 1-5 starter books."""
    engine = get_engine()
    hybrid = engine["hybrid"]
    b_w = payload.beta if (payload.beta + payload.gamma) > 0 else 0.65
    g_w = payload.gamma if (payload.beta + payload.gamma) > 0 else 0.35

    cold_recs = hybrid.recommend(
        user_id=99999999,
        k=payload.k,
        weights={"alpha": 0.0, "beta": b_w, "gamma": g_w},
        onboarding_books=payload.book_ids,
        exclude_rated=True,
    )
    return {
        "onboarding_books": payload.book_ids,
        "k": payload.k,
        "recommendations": enrich_recommendations(cold_recs, engine["meta_lookup"]),
    }

"""
BookVerse Backend REST API Entrypoint.
Wires modular FastAPI routers (auth, books, recommendations, interactions/analytics, admin),
CORS middleware, static frontend hosting, and lifespan ML model preloading.
"""
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.config import DB_PATH, EVALUATION_RESULTS_PATH, FIGURES_DIR
from src.db_ops import migrate_schema
from src.engine_state import get_engine, sanitize_records

# Modular Routers
from src.routes import admin, auth, books, interactions, recommendations

# Re-export route callables & schemas for backward-compatible direct testing imports
from src.routes.auth import LoginRequest, RegisterRequest, login_user, register_user
from src.routes.books import get_book_details, get_books_trending, get_gateway_books
from src.routes.books import get_trending_legacy as get_trending
from src.routes.books import list_and_filter_books as search_books
from src.routes.interactions import (
    InteractionRequest as EventLogRequest,
    RatingRequest,
    ReviewRequest,
    get_sample_users,
    get_user_history,
)
from src.routes.interactions import log_user_event_legacy as log_user_event
from src.routes.interactions import submit_rating as submit_user_rating
from src.routes.interactions import submit_review as submit_book_review
from src.routes.recommendations import ColdStartRequest, get_cold_start_recommendations, get_user_recommendations

FRONTEND_DIR = Path(ROOT_PATH) / "frontend"


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    """Run safe DB schema migration and preload ML models on startup."""
    migrate_schema(DB_PATH)
    get_engine()
    yield


app = FastAPI(
    title="BookVerse • Hybrid Book Recommendation API",
    description="Modular REST API combining Collaborative Filtering, Content-Based Learning, Behaviour Analytics, JWT Auth, and Admin Controls.",
    version="3.0.0",
    lifespan=lifespan,
)

# Restrictive or configurable CORS
allowed_origins = os.environ.get("BOOKVERSE_CORS_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in allowed_origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Modular API Routers
app.include_router(auth.router)
app.include_router(books.router)
app.include_router(recommendations.router)
app.include_router(interactions.router)
app.include_router(admin.router)


@app.get("/api/health", tags=["System"])
def health_check():
    """Health check and preloaded recommender models confirmation."""
    engine = get_engine()
    return {
        "status": "healthy",
        "models_loaded": {
            "cf": engine["cf_model"] is not None,
            "cbf": engine["cbf_model"] is not None,
            "behaviour": engine["beh_engine"] is not None,
            "popularity": engine["pop_model"] is not None,
            "hybrid": engine["hybrid"] is not None,
        },
        "total_books": len(engine["books_df"]),
        "tuned_weights": engine["tuned_weights"],
    }


@app.get("/api/metrics", tags=["Evaluation"])
def get_metrics():
    """Retrieve held-out test split empirical evaluation metrics."""
    if not os.path.exists(EVALUATION_RESULTS_PATH):
        raise HTTPException(status_code=404, detail="Evaluation results not yet generated.")
    results = pd.read_csv(EVALUATION_RESULTS_PATH)
    return {"results": sanitize_records(results)}


# -------------------------------------------------------------
# Frontend Entrypoint & Static Assets
# -------------------------------------------------------------
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_frontend():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return HTMLResponse("<h1>BookVerse API Running</h1><p>Visit <a href='/docs'>/docs</a> for API documentation.</p>")


@app.get("/styles.css", include_in_schema=False)
def serve_styles():
    return FileResponse(str(FRONTEND_DIR / "styles.css"), media_type="text/css")


@app.get("/app.js", include_in_schema=False)
def serve_app_js():
    return FileResponse(str(FRONTEND_DIR / "app.js"), media_type="application/javascript")


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")
    if (FRONTEND_DIR / "static_data").exists():
        app.mount("/static_data", StaticFiles(directory=str(FRONTEND_DIR / "static_data")), name="static_data")
if FIGURES_DIR.exists():
    app.mount("/reports/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api:app", host="0.0.0.0", port=8000, reload=True)

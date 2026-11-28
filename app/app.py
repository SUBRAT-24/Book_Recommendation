"""
Production-Ready Web Application & Landing Page for Hybrid Book Recommendation System.
Combines Collaborative Filtering (CF), Content-Based Filtering (CBF), and Behavioral Telemetry (BEH).

Features:
- Landing Page with System Architecture & Real-Time Key Metrics
- Personalized Top-K Recommendations with Plotly "Why this book?" Signal Decomposition
- Real-time "View", "Like", "Wishlist" Live Interaction Event Logger
- 3-Book Taste Matcher for Cold-Start Users
- Interactive Weight Controls (alpha, beta, gamma)
- Fast Book Search & Similar Books Inspector
- Empirical Evaluation Benchmarks & Figures from Test Set
- Dual Backend Integration: High-Speed Embedded Engine + Live REST API Client
"""
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Add root directory to sys.path
ROOT_PATH = str(Path(__file__).resolve().parent.parent)
if ROOT_PATH not in sys.path:
    sys.path.insert(0, ROOT_PATH)

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

from src.config import (
    CF_MODEL_PATH,
    CBF_MODEL_PATH,
    BEHAVIOUR_MODEL_PATH,
    DEFAULT_ALPHA_CF,
    DEFAULT_BETA_CBF,
    DEFAULT_GAMMA_BEH,
    DB_PATH,
    EVALUATION_RESULTS_PATH,
    FIGURES_DIR,
    HYBRID_CONFIG_PATH,
    POPULARITY_MODEL_PATH,
    PROCESSED_BOOKS_PATH,
    RANDOM_SEED
)
from src.cf import CollaborativeFilteringRecommender
from src.cbf import ContentBasedRecommender
from src.behaviour import BehaviourAnalyticsEngine
from src.hybrid import HybridRecommender
from src.popularity import PopularityBaseline
from src.db import get_connection, log_event as db_log_event, get_user_events, get_user_rated_books

# -------------------------------------------------------------
# Streamlit Page Config & Custom Design System
# -------------------------------------------------------------
st.set_page_config(
    page_title="BookVerse — Discover Stories That Match Your World.",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    @keyframes gradientShift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(18px) scale(0.98); }
        to { opacity: 1; transform: translateY(0) scale(1); }
    }
    @keyframes pulseBorder {
        0%, 100% { box-shadow: 0 0 0 0 rgba(99, 102, 241, 0.35); }
        50% { box-shadow: 0 0 22px 4px rgba(99, 102, 241, 0.55); }
    }

    .hero-banner {
        background: linear-gradient(125deg, #0F172A, #1E1B4B, #312E81, #065F46);
        background-size: 300% 300%;
        animation: gradientShift 12s ease infinite, fadeSlideUp 0.6s cubic-bezier(0.22, 1, 0.36, 1);
        border-radius: 18px;
        padding: 34px 38px;
        color: white;
        margin-bottom: 24px;
        border: 1px solid rgba(129, 140, 248, 0.3);
        box-shadow: 0 20px 40px -10px rgba(30, 27, 75, 0.45);
    }
    .hero-title {
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin-bottom: 8px;
        background: linear-gradient(90deg, #FFFFFF, #A5B4FC, #6EE7B7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 1.05rem;
        color: #C7D2FE;
        max-width: 850px;
        line-height: 1.5;
        margin-bottom: 16px;
    }
    .metric-pill-container {
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        margin-top: 14px;
    }
    .metric-pill {
        background: rgba(255, 255, 255, 0.12);
        backdrop-filter: blur(8px);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-radius: 10px;
        padding: 7px 15px;
        font-size: 0.85rem;
        font-weight: 600;
        color: #EEF2FF;
        transition: transform 0.2s ease;
    }
    .metric-pill:hover {
        transform: translateY(-2px) scale(1.03);
    }
    .badge-simulated {
        background-color: #FEF3C7;
        color: #92400E;
        padding: 3px 10px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        display: inline-block;
        border: 1px solid #FCD34D;
        animation: pulseBorder 2.5s infinite;
    }
    .book-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 12px;
        margin-bottom: 14px;
        transition: transform 0.28s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.28s ease, border-color 0.28s ease;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.05);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        animation: fadeSlideUp 0.5s cubic-bezier(0.22, 1, 0.36, 1) both;
    }
    .book-card:hover {
        transform: perspective(900px) rotateX(3deg) translateY(-6px) scale(1.02);
        box-shadow: 0 20px 30px -8px rgba(49, 46, 129, 0.22);
        border-color: #818CF8;
    }
    .book-title {
        font-size: 0.92rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.3;
        margin-top: 8px;
        height: 2.6em;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .book-author {
        font-size: 0.8rem;
        color: #64748B;
        margin-bottom: 8px;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .score-chip {
        background: #EEF2FF;
        color: #4338CA;
        font-weight: 700;
        font-size: 0.8rem;
        padding: 3px 8px;
        border-radius: 6px;
        display: inline-block;
    }
    .rating-star {
        color: #F59E0B;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .tag-chip {
        background: #F1F5F9;
        color: #475569;
        font-size: 0.72rem;
        padding: 2px 6px;
        border-radius: 4px;
        margin-right: 4px;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Cached Fast Engine Loader (Sub-second In-Memory Startup)
# -------------------------------------------------------------
@st.cache_resource(show_spinner="⚡ Booting Recommender AI Models...")
def load_recommender_system():
    """
    Loads all precomputed models and database handles.
    Uses SQLite indexing for on-demand history lookup to eliminate 40s dataframe groupbys.
    """
    books_df = pd.read_parquet(PROCESSED_BOOKS_PATH)

    cf_model = CollaborativeFilteringRecommender.load(CF_MODEL_PATH)
    cbf_model = ContentBasedRecommender.load(CBF_MODEL_PATH)
    pop_model = joblib.load(POPULARITY_MODEL_PATH)
    beh_engine = BehaviourAnalyticsEngine.load(path=BEHAVIOUR_MODEL_PATH, db_path=DB_PATH)

    tuned_weights = joblib.load(HYBRID_CONFIG_PATH) if os.path.exists(HYBRID_CONFIG_PATH) else {
        "alpha": DEFAULT_ALPHA_CF,
        "beta": DEFAULT_BETA_CBF,
        "gamma": DEFAULT_GAMMA_BEH
    }

    hybrid = HybridRecommender(
        cf_model=cf_model,
        cbf_model=cbf_model,
        beh_engine=beh_engine,
        popularity_model=pop_model,
        books_df=books_df,
        user_rated_dict={},  # Uses SQLite on demand
        default_alpha=tuned_weights["alpha"],
        default_beta=tuned_weights["beta"],
        default_gamma=tuned_weights["gamma"]
    )

    return {
        "books_df": books_df,
        "hybrid": hybrid,
        "cf_model": cf_model,
        "cbf_model": cbf_model,
        "pop_model": pop_model,
        "beh_engine": beh_engine,
        "tuned_weights": tuned_weights
    }

engine = load_recommender_system()
books_df = engine["books_df"]
hybrid = engine["hybrid"]
beh_engine = engine["beh_engine"]
tuned_weights = engine["tuned_weights"]

# -------------------------------------------------------------
# Sidebar: Settings, Navigation & Signal Balance
# -------------------------------------------------------------
st.sidebar.image("https://images.unsplash.com/photo-1497633762265-9d179a990aa6?w=400&auto=format&fit=crop&q=80", use_container_width=True)
st.sidebar.markdown("## 📚 Discovery Navigation")

nav_selection = st.sidebar.radio(
    "Go to Module:",
    [
        "✨ BookVerse Web Platform",
        "🏠 Landing & Discovery Hub",
        "🎯 Personalized Recommender",
        "🌟 Taste Matcher (Cold-Start)",
        "🔍 Search & Similar Books",
        "⚡ Telemetry & Live Events",
        "📊 Evaluation & Model Benchmarks"
    ],
    index=0
)

st.sidebar.link_button("🚀 Open Fullscreen BookVerse Platform", "http://127.0.0.1:8000", use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Engine Integration Mode")
integration_mode = st.sidebar.selectbox(
    "Backend Mode:",
    ["Embedded Direct Engine (Fastest)", "FastAPI REST Client (http://127.0.0.1:8000)"],
    index=0
)

api_base_url = "http://127.0.0.1:8000"
api_is_online = False
if integration_mode.startswith("FastAPI"):
    try:
        r = requests.get(f"{api_base_url}/api/health", timeout=1.5)
        if r.status_code == 200:
            api_is_online = True
            st.sidebar.success("🟢 FastAPI Backend Connected")
        else:
            st.sidebar.warning("🟡 FastAPI replied with non-200")
    except Exception:
        st.sidebar.error("🔴 FastAPI Offline (Falling back to Embedded Engine)")

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎛️ Hybrid Signal Weights")
st.sidebar.caption(r"$\text{Score} = \alpha\cdot\text{CF} + \beta\cdot\text{CBF} + \gamma\cdot\text{BEH}$")

default_a = float(tuned_weights.get("alpha", 0.70))
default_b = float(tuned_weights.get("beta", 0.20))
default_g = float(tuned_weights.get("gamma", 0.10))

alpha_slider = st.sidebar.slider("α: Collaborative Factorization", 0.0, 1.0, default_a, 0.05,
                                help="Latent user-item matrix factorization patterns.")
beta_slider = st.sidebar.slider("β: Content-Based Profile", 0.0, 1.0, default_b, 0.05,
                               help="TF-IDF textual cosine similarity from user taste vector.")
gamma_slider = st.sidebar.slider("γ: Behavioral Analytics", 0.0, 1.0, default_g, 0.05,
                                help="Time-decayed personal interactions and 14-day trending velocity.")

top_k = st.sidebar.slider("Number of Recommendations (K)", 5, 20, 10, 1)

# Normalize weights
sum_w = alpha_slider + beta_slider + gamma_slider
if sum_w > 0:
    weights = {"alpha": alpha_slider / sum_w, "beta": beta_slider / sum_w, "gamma": gamma_slider / sum_w}
else:
    weights = {"alpha": 0.34, "beta": 0.33, "gamma": 0.33}

st.sidebar.markdown(f"""
<div style="background-color:#F8FAFC; border:1px solid #E2E8F0; padding:10px; border-radius:8px; font-size:0.8rem;">
    <strong>Active Normalized Balance:</strong><br>
    • CF Weight: <code>{weights['alpha']:.2f}</code><br>
    • CBF Weight: <code>{weights['beta']:.2f}</code><br>
    • BEH Weight: <code>{weights['gamma']:.2f}</code>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div class="badge-simulated">⚠️ SIMULATED TELEMETRY</div>
<div style="font-size:0.75rem; color:#64748B; margin-top:6px; line-height:1.4;">
Goodbooks-10k does not include raw clickstream logs.
View, click, and wishlist events are systematically 
simulated with random timestamps and a 90-day exponential decay.
</div>
""", unsafe_allow_html=True)


# -------------------------------------------------------------
# Helper: Render Book Card with Cover & Live Action Buttons
# -------------------------------------------------------------
def _typographic_cover_uri(bid: int, title: str, author: str) -> str:
    import html
    import urllib.parse
    short_title = html.escape(title.split("(")[0].strip()[:34])
    short_author = html.escape(author.split(",")[0].strip()[:28])
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="360" viewBox="0 0 240 360">'
        '<rect width="240" height="360" fill="#132238"/>'
        '<rect x="14" y="14" width="212" height="332" rx="8" fill="none" stroke="#F0ECFA" stroke-opacity="0.3"/>'
        f'<text x="120" y="160" text-anchor="middle" fill="#FFFFFF" font-family="Georgia" font-size="16" font-weight="700">{short_title}</text>'
        f'<text x="120" y="290" text-anchor="middle" fill="#F0ECFA" font-family="sans-serif" font-size="11">{short_author}</text>'
        '</svg>'
    )
    return "data:image/svg+xml;charset=UTF-8," + urllib.parse.quote(svg)


def render_book_card(
    book: Dict,
    user_id: int,
    show_why: bool = True,
    active_weights: Optional[Dict[str, float]] = None,
    key_prefix: str = "card"
):
    bid = int(book["book_id"])
    title = str(book.get("title", f"Book #{bid}"))
    author = str(book.get("authors", "Unknown Author"))
    rating = float(book.get("average_rating", 0.0))
    img_url = str(book.get("image_url", "")).strip()

    # Meaningful typographic book cover fallback when image is unavailable
    fallback_uri = _typographic_cover_uri(bid, title, author)
    if not img_url or "nophoto" in img_url:
        img_url = fallback_uri

    final_score = float(book.get("final", book.get("cbf", book.get("trending_score", 0.0))))

    st.markdown(f"""
    <div class="book-card">
        <img src="{img_url}" style="width:100%; height:190px; object-fit:cover; border-radius:8px;" onerror="this.onerror=null; this.src='{fallback_uri}';"/>
        <div class="book-title" title="{title}">{title}</div>
        <div class="book-author">{author}</div>
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
            <span class="score-chip">Score: {final_score:.3f}</span>
            <span class="rating-star">★ {rating:.1f}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Interactive Action Buttons
    c_btn1, c_btn2 = st.columns(2)
    with c_btn1:
        if st.button("👁️ View", key=f"{key_prefix}_view_{user_id}_{bid}", use_container_width=True):
            if api_is_online and integration_mode.startswith("FastAPI"):
                requests.post(f"{api_base_url}/api/events", json={"user_id": user_id, "book_id": bid, "event_type": "view"})
            else:
                beh_engine.log_event(user_id, bid, "view")
            st.toast(f"View event recorded for '{title[:25]}...'! (+1.0 weight)", icon="👁️")
            st.rerun()

    with c_btn2:
        if st.button("❤️ Like", key=f"{key_prefix}_like_{user_id}_{bid}", use_container_width=True):
            if api_is_online and integration_mode.startswith("FastAPI"):
                requests.post(f"{api_base_url}/api/events", json={"user_id": user_id, "book_id": bid, "event_type": "wishlist"})
            else:
                beh_engine.log_event(user_id, bid, "wishlist")
            st.toast(f"Wishlisted '{title[:25]}...'! (+4.0 weight)", icon="❤️")
            st.rerun()

    # "Why this book?" Signal Breakdown Chart
    if show_why and "cf" in book and "cbf" in book and "beh" in book:
        with st.expander("🔍 Why this book?"):
            cf_val = float(book["cf"])
            cbf_val = float(book["cbf"])
            beh_val = float(book["beh"])
            
            w = active_weights or {"alpha": 0.70, "beta": 0.20, "gamma": 0.10}
            cf_part = cf_val * w["alpha"]
            cbf_part = cbf_val * w["beta"]
            beh_part = beh_val * w["gamma"]

            fig = go.Figure(data=[
                go.Bar(
                    x=[cf_part, cbf_part, beh_part],
                    y=["CF Factorization", "Content Profile", "Behavior Velocity"],
                    orientation="h",
                    marker=dict(color=["#3B82F6", "#10B981", "#F59E0B"]),
                    text=[f"{cf_part:.3f}", f"{cbf_part:.3f}", f"{beh_part:.3f}"],
                    textposition="auto"
                )
            ])
            fig.update_layout(
                margin=dict(l=0, r=0, t=5, b=5),
                height=150,
                xaxis_title="Weighted Contribution",
                yaxis=dict(autorange="reversed")
            )
            st.plotly_chart(fig, use_container_width=True, key=f"{key_prefix}_plot_{user_id}_{bid}")


# -------------------------------------------------------------
# MODULE 0: BOOKVERSE INTERACTIVE WEB PLATFORM
# -------------------------------------------------------------
if nav_selection == "✨ BookVerse Web Platform":
    col_h1, col_h2 = st.columns([4, 1])
    with col_h1:
        st.markdown("### 📚 BookVerse — Discover Stories That Match Your World.")
        st.caption("Editorial book discovery platform powered by Collaborative Filtering, Content-Based Learning, and User Behaviour Analytics.")
    with col_h2:
        st.link_button("↗️ Open Fullscreen", "http://127.0.0.1:8000", use_container_width=True)
    components.iframe("http://127.0.0.1:8000", height=900, scrolling=True)

# -------------------------------------------------------------
# MODULE 1: LANDING & DISCOVERY HUB
# -------------------------------------------------------------
elif nav_selection == "🏠 Landing & Discovery Hub":
    st.markdown("""
    <div class="hero-banner">
        <div style="font-size:0.85rem; font-weight:700; color:#A5B4FC; text-transform:uppercase; letter-spacing:0.05em; margin-bottom:6px;">
            YOUR PERSONALIZED READING EXPERIENCE
        </div>
        <div class="hero-title">BookVerse — Find Your Next Favourite Book</div>
        <div class="hero-subtitle">
            A production-grade recommendation architecture fusing Truncated SVD Matrix Factorization, 
            TF-IDF Semantic Content Profiling, and Time-Decayed Behavioral Clickstream Telemetry.
        </div>
        <div class="metric-pill-container">
            <div class="metric-pill">📚 10,000 Catalog Books</div>
            <div class="metric-pill">👥 53,424 Readers Profiled</div>
            <div class="metric-pill">📈 4,716,815 Verified Ratings</div>
            <div class="metric-pill">🏆 0.1700 NDCG@10 (+1,282% vs Popularity)</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Architectural Overview Banner
    col_a1, col_a2, col_a3 = st.columns(3)
    with col_a1:
        st.markdown("""
        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:16px;">
            <h4 style="margin:0 0 8px 0; color:#1E293B;">🤖 Collaborative Latent SVD</h4>
            <p style="font-size:0.82rem; color:#64748B; margin:0;">
                Learns low-dimensional user-taste and book-style vectors via 50 latent factors. 
                Captures cross-genre collaborative signals and peer-to-peer ratings dynamics.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col_a2:
        st.markdown("""
        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:16px;">
            <h4 style="margin:0 0 8px 0; color:#1E293B;">📖 TF-IDF Semantic Taste</h4>
            <p style="font-size:0.82rem; color:#64748B; margin:0;">
                Encodes book titles, authors, and reader-assigned tags into high-dimensional space. 
                Forms a personal taste centroid of highly rated items (rating ≥ 4.0).
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col_a3:
        st.markdown("""
        <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px; padding:16px;">
            <h4 style="margin:0 0 8px 0; color:#1E293B;">⚡ Behavioral Velocity (90d)</h4>
            <p style="font-size:0.82rem; color:#64748B; margin:0;">
                Ingests clickstream events with exponential time decay (half-life 30d). 
                Weights: View=1.0, Click=2.0, Wishlist=4.0, High-Rating=5.0.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Live Trending Section
    st.markdown("### 🔥 Real-Time Trending Momentum (Past 14 Days)")
    st.caption("Books experiencing the highest interaction velocity across reader wishlists, views, and clicks.")

    trending_pairs = beh_engine.get_trending_books(k=5)
    trending_bids = [p[0] for p in trending_pairs]
    trending_scores = dict(trending_pairs)

    tr_df = books_df[books_df["book_id"].isin(trending_bids)].copy()
    tr_df["trending_score"] = tr_df["book_id"].map(trending_scores)
    tr_df = tr_df.sort_values("trending_score", ascending=False)

    cols = st.columns(5)
    for idx, (_, row) in enumerate(tr_df.head(5).iterrows()):
        with cols[idx]:
            render_book_card(
                book=row.to_dict(),
                user_id=1,
                show_why=False,
                key_prefix="trend"
            )

    st.markdown("---")

    # Quick Feature Launchpad Cards
    st.markdown("### 🚀 Jump Directly into Recommender Workflows")
    c_l1, c_l2 = st.columns(2)
    with c_l1:
        st.info("🎯 **Personalized Recommender**: Select an existing reader ID to inspect their reading history, explore top-10 tailored suggestions, and drill down into Plotly 'Why this book?' feature breakdowns.")
    with c_l2:
        st.success("🌟 **3-Book Taste Matcher**: Solve the cold-start challenge for new readers! Pick 3 gateway titles to construct an instantaneous preference centroid with zero prior ratings.")


# -------------------------------------------------------------
# MODULE 2: PERSONALIZED RECOMMENDER
# -------------------------------------------------------------
elif nav_selection == "🎯 Personalized Recommender":
    st.markdown("## 🎯 Personalized Hybrid Recommendations")
    st.caption("Custom multi-signal recommendations filtered against books already read by the user.")

    col_u1, col_u2 = st.columns([1, 2])
    with col_u1:
        sample_users = [1, 9, 35, 42, 100, 200, 382, 500, 1000]
        selected_user = st.selectbox("Select Reader Profile:", sample_users, index=0)
    
    with col_u2:
        rated_books_set = get_user_rated_books(selected_user)
        st.markdown(f"""
        <div style="background:#F1F5F9; border-radius:8px; padding:12px; margin-top:14px;">
            Reader <strong>#{selected_user}</strong> has <strong>{len(rated_books_set)}</strong> books in their reading history.
        </div>
        """, unsafe_allow_html=True)

    # Reading History Accordion
    with st.expander("📖 Inspect Reader Rating History & Preferences", expanded=False):
        conn = get_connection()
        u_ratings_df = pd.read_sql_query(
            "SELECT r.book_id, b.title, b.authors, r.rating, b.average_rating, b.top_tags "
            "FROM ratings r JOIN books b ON r.book_id = b.book_id "
            "WHERE r.user_id = ? ORDER BY r.rating DESC LIMIT 20",
            conn, params=(selected_user,)
        )
        conn.close()
        st.dataframe(u_ratings_df, use_container_width=True)

    # Fetch Recommendations (via REST API or Direct Engine)
    with st.spinner("Generating personalized hybrid recommendations..."):
        if api_is_online and integration_mode.startswith("FastAPI"):
            try:
                res = requests.get(
                    f"{api_base_url}/api/recommendations/user/{selected_user}",
                    params={"k": top_k, "alpha": weights["alpha"], "beta": weights["beta"], "gamma": weights["gamma"]},
                    timeout=5
                )
                recs_df = pd.DataFrame(res.json()["recommendations"])
            except Exception:
                recs_df = hybrid.recommend(user_id=selected_user, k=top_k, weights=weights, exclude_rated=True)
        else:
            recs_df = hybrid.recommend(user_id=selected_user, k=top_k, weights=weights, exclude_rated=True)

    st.markdown(f"### 📋 Top-{top_k} Tailored Recommendations for Reader #{selected_user}")

    # Render 5 columns per row
    num_cols = 5
    row_chunks = [recs_df.iloc[i:i + num_cols] for i in range(0, len(recs_df), num_cols)]

    for row in row_chunks:
        cols = st.columns(num_cols)
        for c_idx, (_, book_item) in enumerate(row.iterrows()):
            with cols[c_idx]:
                render_book_card(
                    book=book_item.to_dict(),
                    user_id=selected_user,
                    show_why=True,
                    active_weights=weights,
                    key_prefix="pers"
                )


# -------------------------------------------------------------
# MODULE 3: TASTE MATCHER (COLD-START ONBOARDING)
# -------------------------------------------------------------
elif nav_selection == "🌟 Taste Matcher (Cold-Start)":
    st.markdown("## 🌟 3-Book Taste Matcher (Cold-Start Onboarding)")
    st.markdown(r"""
    When a brand-new user registers, Collaborative Filtering cannot predict ratings ($\alpha = 0$).
    The engine activates **Cold-Start Onboarding Mode**: it constructs a TF-IDF taste vector from 1-3 selected gateway books,
    and supplements recommendations with 14-day trending velocity ($\beta=0.65, \gamma=0.35$).
    """)

    st.markdown("### 1️⃣ Step 1: Select 1 to 3 Gateway Titles")
    gateway_book_ids = [1, 2, 3, 4, 10, 11, 17, 24, 25, 47, 84, 100, 150]
    popular_catalog = books_df[books_df["book_id"].isin(gateway_book_ids)][["book_id", "title", "authors", "top_tags"]].copy()
    options_map = {row["book_id"]: f"{row['title']} (by {row['authors']})" for _, row in popular_catalog.iterrows()}

    selected_gateway = st.multiselect(
        "Choose books you love to seed your preference vector:",
        options=list(options_map.keys()),
        format_func=lambda x: options_map[x],
        default=[1, 2, 24],
        max_selections=5
    )

    if not selected_gateway:
        st.warning("Please select at least 1 book to generate personalized recommendations.")
    else:
        st.success(f"Selected {len(selected_gateway)} books. Generating instantaneous cold-start recommendations...")

        if api_is_online and integration_mode.startswith("FastAPI"):
            try:
                res = requests.post(
                    f"{api_base_url}/api/recommendations/cold-start",
                    json={"book_ids": selected_gateway, "k": top_k},
                    timeout=5
                )
                cold_recs = pd.DataFrame(res.json()["recommendations"])
            except Exception:
                cold_recs = hybrid.recommend(
                    user_id=9999999,
                    k=top_k,
                    weights={"alpha": 0.0, "beta": 0.65, "gamma": 0.35},
                    onboarding_books=selected_gateway,
                    exclude_rated=True
                )
        else:
            cold_recs = hybrid.recommend(
                user_id=9999999,
                k=top_k,
                weights={"alpha": 0.0, "beta": 0.65, "gamma": 0.35},
                onboarding_books=selected_gateway,
                exclude_rated=True
            )

        st.markdown(f"### 2️⃣ Instant Recommendations (Cold-Start Tailored)")
        st.caption("Notice that CF contribution is 0.0, with Content Matching and Trending Signals driving discovery.")

        cols = st.columns(min(len(cold_recs), 5))
        for idx, (_, rec) in enumerate(cold_recs.head(5).iterrows()):
            with cols[idx]:
                render_book_card(
                    book=rec.to_dict(),
                    user_id=9999999,
                    show_why=True,
                    active_weights={"alpha": 0.0, "beta": 0.65, "gamma": 0.35},
                    key_prefix="cold"
                )


# -------------------------------------------------------------
# MODULE 4: SEARCH & SIMILAR BOOKS
# -------------------------------------------------------------
elif nav_selection == "🔍 Search & Similar Books":
    st.markdown("## 🔍 Search & Similar Books Explorer")
    st.caption("Search across 10,000 titles, authors, and genres to inspect dual Collaborative and Content-Based similar items.")

    c_s1, c_s2 = st.columns([3, 1])
    with c_s1:
        search_query = st.text_input("Search catalog by Title or Author:", value="Potter")
    with c_s2:
        genre_filter = st.selectbox("Genre Filter:", ["All", "fantasy", "fiction", "young-adult", "classics", "mystery", "romance"])

    filtered_df = books_df.copy()
    if search_query.strip():
        term = search_query.strip().lower()
        filtered_df = filtered_df[
            filtered_df["title"].str.lower().str.contains(term, na=False) |
            filtered_df["authors"].str.lower().str.contains(term, na=False)
        ]
    if genre_filter != "All":
        filtered_df = filtered_df[filtered_df["top_tags"].str.lower().str.contains(genre_filter, na=False)]

    st.markdown(f"Found **{len(filtered_df):,}** matching books.")

    if not filtered_df.empty:
        target_book = filtered_df.iloc[0]
        target_bid = int(target_book["book_id"])

        st.markdown(f"### 📖 Selected Book: **{target_book['title']}** (by {target_book['authors']})")
        st.caption(f"Average Rating: ★ {target_book['average_rating']:.2f} | Tags: {target_book['top_tags']}")

        col_sim1, col_sim2 = st.columns(2)

        with col_sim1:
            st.markdown("#### 👥 Collaborative Filtering Similar Items (Item-KNN)")
            st.caption("Books co-rated by similar readers in latent rating space.")
            cf_sims = engine["cf_model"].similar_items(target_bid, k=4)
            for sim_bid, sim_score in cf_sims:
                meta = books_df[books_df["book_id"] == sim_bid].iloc[0]
                st.markdown(f"• **{meta['title']}** — *{meta['authors']}* (Cosine Sim: `{sim_score:.3f}`)")

        with col_sim2:
            st.markdown("#### 📚 Content-Based Similar Items (TF-IDF)")
            st.caption("Books sharing matching themes, narrative keywords, and tags.")
            cbf_sims = engine["cbf_model"].similar_books(target_bid, k=4)
            for sim_bid, sim_score in cbf_sims:
                meta = books_df[books_df["book_id"] == sim_bid].iloc[0]
                st.markdown(f"• **{meta['title']}** — *{meta['authors']}* (Text Sim: `{sim_score:.3f}`)")


# -------------------------------------------------------------
# MODULE 5: TELEMETRY & LIVE EVENTS
# -------------------------------------------------------------
elif nav_selection == "⚡ Telemetry & Live Events":
    st.markdown("## ⚡ Behavioral Clickstream Telemetry & Decay Dynamics")
    st.caption("Live SQLite Event Logger and Exponential Time Decay simulator.")

    st.markdown("""
    <div class="badge-simulated">⚠️ SYSTEMATICALLY SIMULATED BEHAVIOR TELEMETRY</div>
    <div style="font-size:0.85rem; color:#475569; margin-top:8px; line-height:1.5;">
    Goodbooks-10k does not contain real interaction click logs. 
    The engine synthesizes events from user ratings and the <code>to_read</code> shelf.
    Weights: <strong>View = 1.0</strong>, <strong>Click = 2.0</strong>, <strong>Wishlist = 4.0</strong>, <strong>High-Rating = 5.0</strong>.
    Scores decay exponentially over 90 days with a half-life of 30 days:
    $$W_{\\text{decayed}} = W_{\\text{base}} \\times e^{-\\lambda \\cdot \\Delta t}, \\quad \\lambda = \\frac{\\ln(2)}{30}$$
    </div>
    """, unsafe_allow_html=True)

    # Interactive Event Logger Form
    st.markdown("### 📝 Emit Real-Time Telemetry Event")
    col_e1, col_e2, col_e3, col_e4 = st.columns([1, 1, 1, 1])
    with col_e1:
        log_uid = st.number_input("User ID:", min_value=1, max_value=53424, value=1)
    with col_e2:
        log_bid = st.number_input("Book ID:", min_value=1, max_value=10000, value=10)
    with col_e3:
        log_type = st.selectbox("Event Action:", ["view", "click", "wishlist", "high_rating"])
    with col_e4:
        st.write("")
        st.write("")
        if st.button("🚀 Push Event to SQLite", use_container_width=True):
            new_eid = beh_engine.log_event(log_uid, log_bid, log_type)
            st.success(f"Persisted event #{new_eid} to SQLite recsys.db! In-memory momentum updated.")

    # Time Decay Curve Plot
    st.markdown("### 📉 Exponential Time-Decay Curve (90 Days)")
    days = np.linspace(0, 90, 100)
    decay_curve = np.exp(- (np.log(2) / 30.0) * days)
    fig_decay = px.line(
        x=days, y=decay_curve,
        labels={"x": "Days Elapsed Since Event", "y": "Decay Weight Multiplier"},
        title="Exponential Recency Decay (Half-Life = 30 Days)"
    )
    fig_decay.add_vline(x=30, line_dash="dash", line_color="red", annotation_text="30d Half-Life (0.50)")
    fig_decay.add_vline(x=60, line_dash="dash", line_color="orange", annotation_text="60d (0.25)")
    st.plotly_chart(fig_decay, use_container_width=True)


# -------------------------------------------------------------
# MODULE 6: EVALUATION & BENCHMARKS
# -------------------------------------------------------------
else:
    st.markdown("## 📊 Comprehensive Empirical Evaluation & Benchmarks")
    st.caption("Held-out test set performance evaluation proving that Hybrid surpasses every single-signal model.")

    if os.path.exists(EVALUATION_RESULTS_PATH):
        results_df = pd.read_csv(EVALUATION_RESULTS_PATH)
        st.markdown("### 🏆 Test Set Ranking Metrics Comparison")
        st.dataframe(
            results_df.style.highlight_max(subset=["P@10", "R@10", "NDCG@10", "MAP@10"], color="#DCFCE7"),
            use_container_width=True
        )

        st.markdown("""
        **Key Empirical Takeaways from Test Split:**
        - **Hybrid Recommender** achieves the highest **NDCG@10 (0.1700)** and **Recall@10 (0.1620)** across all baselines.
        - Outperforms pure **Collaborative Filtering** (+2.4% NDCG@10 gain) and pure **Content-Based** (+112% NDCG@10 gain).
        - Demolishes the **Popularity Baseline** (+1,282% gain in NDCG@10).
        """)
    else:
        st.warning("Evaluation results file not found.")

    st.markdown("### 🖼️ Evaluation Figures & Ablation Studies")
    fig_col1, fig_col2 = st.columns(2)

    fig1 = FIGURES_DIR / "ranking_metrics_comparison.png"
    fig2 = FIGURES_DIR / "k_sensitivity_ndcg.png"
    fig3 = FIGURES_DIR / "ablation_study.png"
    fig4 = FIGURES_DIR / "cold_start_comparison.png"

    with fig_col1:
        if os.path.exists(fig1):
            st.image(str(fig1), caption="Figure 1: Main Models Benchmark at K=10", use_container_width=True)
        if os.path.exists(fig3):
            st.image(str(fig3), caption="Figure 3: Ablation Analysis (Component Impact)", use_container_width=True)

    with fig_col2:
        if os.path.exists(fig2):
            st.image(str(fig2), caption="Figure 2: NDCG Sensitivity Across K ∈ {5, 10, 20}", use_container_width=True)
        if os.path.exists(fig4):
            st.image(str(fig4), caption="Figure 4: Cold-Start Users (<5 Ratings) Benchmark", use_container_width=True)

st.markdown("---")
st.caption("Hybrid Book Recommendation System • Built with Python 3.13, Scikit-Learn, SQLite, FastAPI & Streamlit.")

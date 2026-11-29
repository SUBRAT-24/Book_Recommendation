# BOOKVERSE: A HYBRID BOOK RECOMMENDATION PLATFORM USING COLLABORATIVE FILTERING, CONTENT-BASED LEARNING, AND TIME-DECAYED USER BEHAVIOUR ANALYTICS

**Institute:** Noida Institute of Engineering and Technology (An Autonomous Institute of AKTU, Lucknow)  
**Degree:** B. Tech. in [DEPARTMENT NAME]  
**Author:** [NAME OF STUDENT] (Enrollment No.: [XXXXXXXXXXXXX])  
**Supervisor:** Prof. (Dr.) [NAME OF SUPERVISOR]  

> Submission-ready Microsoft Word document (with official NIET & AKTU logos, Times New Roman 12pt formatting, embedded figures, and complete tables):  
> `reports/BTech_Project_Report_Book_Recommendation.docx`

---

## 1. What Was Used to Build BookVerse (Complete Technology Stack)

| Layer | Technology / Library | Exact Version | Purpose |
| :--- | :--- | :--- | :--- |
| Language | Python | `3.13.5` | Backend REST API, ML pipelines, ORM, automated tests & report generation |
| Web Backend | FastAPI + Uvicorn + Pydantic | `0.131.0` / `0.41.0` / `2.12.5` | Modular API routers (`auth`, `books`, `recommendations`, `interactions`, `admin`) |
| Database & ORM | SQLite 3 + SQLAlchemy | `2.0.46` | Relational persistence across `users`, `books`, `ratings`, `reviews`, `wishlist`, `user_preferences`, `events` |
| Auth & Security | PyJWT + Passlib + bcrypt + PBKDF2 | `2.13.0` / `1.7.4` / `4.0.1` | HS256 JWT tokens, salted SHA-256 password hashing & admin RBAC |
| ML & Data Science | scikit-learn, SciPy, NumPy, Pandas, Joblib | `1.7.1` / `1.16.1` / `2.2.6` / `2.3.1` / `1.5.1` | 50-factor `TruncatedSVD`, Cosine `NearestNeighbors`, 6,960-term `TfidfVectorizer`, sparse CSR matrices |
| Visualization & Portal | Streamlit, Plotly, Matplotlib | `1.48.1` / `6.5.1` / `3.10.5` | Companion analytics portal (`app/app.py`) & high-DPI academic evaluation figures |
| Web Frontend | HTML5, CSS3, Vanilla ES6 JS, Inline SVG | Built-in | Responsive light/dark UI, onboarding, debounced search autocomplete & SVG analytics charts |
| Testing & Docs | FastAPI TestClient, python-docx, Node CLI | Verified | 15/15 integration test suite (`src/test_full_product.py`) & automated NIET Word export |
| CI/CD & Static Edge | GitHub Actions, GitHub Pages, Static JSON | `.github/workflows/ci-and-deploy.yml` | Free static edge hosting via pre-exported JSON snapshots (`frontend/static_data/`) |

---

## 2. Empirical Model Benchmark Summary (Held-Out Test Split)

- **Hybrid (Tuned Optimal: alpha=0.70, beta=0.20, gamma=0.10):** `NDCG@10 = 0.1700` (+1,282% over Popularity), `Recall@10 = 0.1620`, `Precision@10 = 0.1238`, `MAP@10 = 0.0830`, `NDCG@20 = 0.2007`, `Recall@20 = 0.2331`
- **Live Interactive Hybrid Default:** `alpha=0.40 (CF) + beta=0.40 (CBF) + gamma=0.20 (BEH)` (user-tunable in Model Insights)
- **Collaborative Filtering (CF):** `NDCG@10 = 0.1661`, `Recall@10 = 0.1546`, `RMSE = 2.9165`, `MAE = 2.7289`
- **Content-Based Filtering (CBF):** `NDCG@10 = 0.0802`, `Recall@10 = 0.0824`
- **Behaviour Analytics (BEH):** `NDCG@10 = 0.0434`, `Recall@10 = 0.0457` (30-day half-life decay)
- **Popularity Baseline:** `NDCG@10 = 0.0123`, `Recall@10 = 0.0158`
- **Cold-Start Hybrid (<5 ratings):** `NDCG@10 = 0.2956` (+313% over Cold-Start Popularity `0.0716`)

---

## 3. Verification & Quality Assurance (15/15 PASS)

All 15 automated end-to-end test cases in `src/test_full_product.py` (Registration/409, JWT Login/401, Onboarding, Search/Sort/Pagination, Book Details/Author Books, Upsert Ratings/Reviews/Wishlist, Behaviour Events, CF/CBF/BEH/Hybrid, Real DB Dashboard Analytics, Password Rotation, Multi-User Isolation, Admin 403/CRUD, Latency 0.06s, SQLi/XSS checks, and Frontend Asset Bindings) plus `src/verify_bookverse.py` passed cleanly after final edits.

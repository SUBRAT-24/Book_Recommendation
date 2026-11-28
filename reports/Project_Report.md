# HYBRID BOOK RECOMMENDATION USING COLLABORATIVE FILTERING, CONTENT-BASED LEARNING AND USER BEHAVIOUR ANALYTICS

**Institute:** Noida Institute of Engineering and Technology (An Autonomous Institute of AKTU, Lucknow)  
**Degree:** B. Tech. in [DEPARTMENT NAME]  
**Author:** [NAME OF STUDENT] (Enrollment No.: [XXXXXXXXXXXXX])  
**Supervisor:** Prof. (Dr.) [NAME OF SUPERVISOR]  

> Formatted Microsoft Word version ready for submission: `reports/BTech_Project_Report_Book_Recommendation.docx` (Times New Roman 12pt, single-spaced Abstract, embedded figures & tables).

## Empirical Summary (Held-Out Test Split)
- **Hybrid (Tuned: alpha=0.70, beta=0.20, gamma=0.10):** `NDCG@10 = 0.1700`, `Recall@10 = 0.1620`, `Precision@10 = 0.1238`, `MAP@10 = 0.0830`, `NDCG@20 = 0.2007`, `Recall@20 = 0.2331`
- **Collaborative Filtering (CF):** `NDCG@10 = 0.1661`, `Recall@10 = 0.1546`, `RMSE = 2.9165`, `MAE = 2.7289`
- **Content-Based (CBF):** `NDCG@10 = 0.0802`, `Recall@10 = 0.0824`
- **Behaviour Analytics (BEH):** `NDCG@10 = 0.0434`, `Recall@10 = 0.0457`
- **Popularity Baseline:** `NDCG@10 = 0.0123`, `Recall@10 = 0.0158`
- **Cold-Start Hybrid (<5 ratings):** `NDCG@10 = 0.2956` (+313% over Cold-Start Popularity `0.0716`)

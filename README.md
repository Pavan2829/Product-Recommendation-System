# ðŸ›ï¸ Product Recommendation Web App

An intelligent e-commerce product recommendation platform built with **Streamlit**, powered by **Truncated SVD**, **MiniBatch K-Means Clustering**, and **Cluster-Constrained Cosine Similarity Collaborative Filtering**, ready for instant public deployment via **Ngrok**.

---

## ðŸš€ Quick Start

### 1. Run Locally with Streamlit
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

### 2. Deploy to the Public Web via Ngrok
Ngrok allows you to generate a secure, public HTTPS URL so anyone can interact with your recommendation model from any device.

1. Get your free Ngrok authtoken from [Ngrok Dashboard](https://dashboard.ngrok.com/get-started/your-authtoken).
2. Launch with:
```bash
python launch_app.py --authtoken YOUR_NGROK_TOKEN
```
*(Or simply run `python launch_app.py` and enter your token when prompted).*

The launcher will display your public URL:
```text
=================================================================
ðŸŽ‰ DEPLOYMENT SUMMARY
=================================================================
ðŸ“ Local Streamlit URL : http://localhost:8501
ðŸŒ Public Ngrok URL    : https://xxxx-xx-xx.ngrok-free.app
=================================================================
```

---

## ðŸ“ Project Architecture & Files

| File | Description |
|---|---|
| [app.py](app.py) | Streamlit web application with interactive recommendation modules |
| [recommender.py](recommender.py) | Recommendation engine implementing clustering and collaborative filtering |
| [launch_app.py](launch_app.py) | Deployment launcher for Streamlit and Ngrok |
| [recommender_artifacts.joblib](recommender_artifacts.joblib) | Trained model artifacts required by the application |
| [requirements.txt](requirements.txt) | Python dependencies |
| [Product_Recommendation_System.ipynb](Product_Recommendation_System.ipynb) | Exploratory data analysis, matrix decomposition, clustering, and model development |

---

## ðŸ§  Recommendation Pipeline Overview

1. **Latent Space Projection (Truncated SVD)**:
   - Projects high-dimensional, sparse user interaction vectors into dense latent preference embeddings ($k$ components) with L2 normalization.
2. **Behavioral Segmentation (MiniBatch K-Means)**:
   - Groups users with similar latent taste profiles into distinct clusters.
3. **Cluster-Constrained Collaborative Filtering**:
   - For a given user, limits pairwise Cosine Similarity calculations exclusively to peers within their cluster ($O(N_{\text{cluster}})$ instead of $O(N_{\text{total}})$).
4. **Peer-Weighted Voting**:
   - Aggregates peer ratings weighted by cosine similarity scores $\ge \text{threshold}$.
5. **Deduplication & Cold-Start Fallback**:
   - Strips previously rated/purchased items. If peer density is insufficient or for brand-new users without ratings, falls back to globally popular products.
6. **New User Latent Mapping**:
   - Brand-new users can rate items on-the-fly; their vector is projected via `svd.transform()` and assigned to the nearest cluster dynamically.

---

## ðŸŽ¯ Application Features

- **Tab 1: Existing User Recommender**:
  - Search or select existing user IDs.
  - "ðŸŽ² Random User" selector for fast testing.
  - User history drawer showing past rated products.
  - Configurable Top-$N$ recommendations (3â€“20) and cosine similarity threshold.
  - Interactive Altair peer similarity bar chart.
- **Tab 2: Interactive / Cold-Start User Onboarding**:
  - Rate 1â€“5 sample products with star sliders.
  - Real-time SVD latent space projection and cluster assignment.
  - Tailored recommendations dynamically generated for the new user profile.
- **Tab 3: Trending & Global Popular Catalog**:
  - High-confidence fallback product showcase with rankings and confidence tiers.
- **Tab 4: Model Analytics & Clustering**:
  - Cluster size distribution chart.
  - End-to-end pipeline architecture workflow.
  - Model bundle metadata and matrix dimensions.



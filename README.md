# Product Recommendation System

A hybrid product recommendation web application built using Python and Streamlit. It combines **Truncated Singular Value Decomposition (SVD)**, **MiniBatch K-Means Clustering**, and **Cosine Similarity-based Collaborative Filtering** to generate personalized product recommendations.

The application supports existing users, cold-start users, product popularity analysis, shopping cart simulations, and customer segmentation.

## Project Overview

The system analyzes user-product rating interactions to identify similar customer preferences and recommend products that users have not previously rated.

### Key Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Streamlit
- Altair
- Joblib

## Recommendation Workflow

1. **User-Item Matrix:** Represents user interactions and product ratings.
2. **Dimensionality Reduction:** Truncated SVD transforms high-dimensional user-item data into a lower-dimensional latent feature space.
3. **User Clustering:** MiniBatch K-Means groups users into six behavioral clusters.
4. **Similarity Calculation:** Cosine similarity identifies users with similar preferences within the same cluster.
5. **Recommendation Generation:** Peer ratings are weighted by similarity to rank candidate products.
6. **Filtering:** Products already rated by the target user are excluded.
7. **Fallback Recommendations:** Globally popular products are used when personalized recommendations are insufficient.

For new users, their initial ratings are projected into the learned latent space and assigned to an appropriate cluster.

## Application Features

The Streamlit application includes seven interactive modules:

### 1. Existing User Recommender
- Search and select existing user IDs.
- View previous product ratings.
- Generate personalized product recommendations.
- Explore similar users and their similarity scores.
- Adjust recommendation count and similarity threshold.

### 2. Interactive / Cold-Start User
- Enter ratings for sample products.
- Project new user preferences into the latent space.
- Dynamically assign users to clusters.
- Generate personalized recommendations.

### 3. Smart Shopping Cart Simulator
- Simulate shopping cart interactions.
- Explore product recommendations based on cart selections.

### 4. Interactive 2D Cluster Map
- Explore user clusters through a two-dimensional visualization.
- Understand customer segmentation patterns.

### 5. Trending & Popular Catalog
- Explore globally popular products.
- View popularity-based recommendations.

### 6. Model Analytics & Clustering
- Analyze cluster distributions.
- Explore model information and recommendation workflow.
- View model and user-item matrix details.

### 7. Campaign Export & Marketing Hub
- Explore customer segments for marketing campaigns.
- Generate campaign-oriented product and customer data exports.

## Project Structure

```text
ProductRecommendationSystem/
│
├── app.py
├── recommender.py
├── recommender_artifacts.joblib
├── requirements.txt
├── Product_Recommendation_System.ipynb
├── README.md
├── .gitignore
│
└── data/
    └── ratings (1).csv
```

**Note:** The raw dataset is excluded from this GitHub repository because of its large size. The trained model artifact is included so that the application can run without rebuilding the model from the original dataset.

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/Pavan2829/Product-Recommendation-System.git
```

### 2. Navigate to the Project Directory

```bash
cd Product-Recommendation-System
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### 5. Open the Application

Open the following URL in your browser:

```text
http://localhost:8501
```

## Model Information

| Component | Configuration |
|---|---|
| Dimensionality Reduction | Truncated SVD |
| Latent Features | 30 |
| Clustering Algorithm | MiniBatch K-Means |
| Number of Clusters | 6 |
| Similarity Measure | Cosine Similarity |
| Recommendation Method | Cluster-Constrained Collaborative Filtering |
| Model Serialization | Joblib |

### Dataset and Recommendation Output

The model was developed using user-product rating interactions.

- User-item matrix: 1,105 users × 2,090 products.
- Product identifiers are displayed as ASINs.
- Product titles and descriptions are not included in the available dataset.

## Important Notes

- Keep `app.py`, `recommender.py`, and `recommender_artifacts.joblib` in the same project directory.
- The application requires the trained model artifact to generate recommendations.
- The raw dataset is required for retraining or reproducing the original data preparation workflow, but not for running the supplied trained model.
- Recommendation scores represent model-generated scores, not guaranteed purchase probabilities.

## Author

**Pavan Kumar Jangala**

B.Tech – Computer Science and Engineering (Data Science)

GitHub: [Pavan2829](https://github.com/Pavan2829)

---

If you find this project useful, feel free to explore the repository and its implementation.
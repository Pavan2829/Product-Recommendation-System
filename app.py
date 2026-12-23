
import os
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from recommender import RecommenderEngine

# --- Application Directory ---
BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = BASE_DIR / "recommender_artifacts.joblib"

# --- Page Configuration ---
st.set_page_config(
    page_title="Product Recommendation System",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Custom Styling ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .hero-banner {
        background: linear-gradient(135deg, #1E1E2F 0%, #2D2254 50%, #161838 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 18px;
        color: white;
        margin-bottom: 2rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.25);
    }

    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
        background: linear-gradient(90deg, #FFFFFF 0%, #B8C2FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        font-size: 1.05rem;
        color: #A3A8D3;
        font-weight: 400;
        line-height: 1.5;
    }

    .stat-card {
        background: #181926;
        border-radius: 14px;
        padding: 1.2rem;
        border: 1px solid rgba(255, 255, 255, 0.06);
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.15);
    }

    .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #6C5CE7;
    }

    .stat-label {
        font-size: 0.85rem;
        color: #8E92B2;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.2rem;
    }

    .rec-card {
        background: #1F2033;
        border: 1px solid rgba(108, 92, 231, 0.25);
        border-radius: 14px;
        padding: 1.4rem;
        margin-bottom: 1rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .rec-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(108, 92, 231, 0.25);
        border-color: rgba(108, 92, 231, 0.6);
    }

    .badge-personalized {
        background: rgba(108, 92, 231, 0.2);
        color: #A29BFE;
        border: 1px solid #6C5CE7;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    .badge-popular {
        background: rgba(255, 159, 67, 0.2);
        color: #FF9F43;
        border: 1px solid #FF9F43;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }

    .xai-box {
        background: rgba(108, 92, 231, 0.08);
        border-left: 3px solid #6C5CE7;
        padding: 10px 12px;
        border-radius: 6px;
        font-size: 0.82rem;
        color: #C3C7E8;
        margin-top: 10px;
        line-height: 1.4;
    }

    .cart-pill {
        display: inline-block;
        background: #2D2254;
        color: #E2E8F0;
        padding: 6px 14px;
        border-radius: 20px;
        margin: 4px;
        font-size: 0.85rem;
        border: 1px solid rgba(255,255,255,0.12);
    }
</style>
""", unsafe_allow_html=True)


# --- Engine Loader with Caching ---
@st.cache_resource(show_spinner=False)
def load_recommender():
    if not ARTIFACT_PATH.exists():
        return None

    return RecommenderEngine(str(ARTIFACT_PATH))


engine = load_recommender()


# --- Sidebar Configuration ---
with st.sidebar:

    st.image(
        "https://img.icons8.com/isometric/100/shopping-cart-loaded.png",
        width=64
    )

    st.title("Product Recommendation System")

    st.markdown(
        "**Hybrid SVD + K-Means Clustering + Cosine Similarity Recommender**"
    )

    st.divider()
    st.markdown("### 🧭 Navigation")

    menu_option = st.radio(
        "Select View:",
        options=[
            "🎯 Existing User Recommender",
            "🌟 Interactive / Cold-Start User",
            "🛒 Smart Shopping Cart Simulator",
            "🌌 Interactive 2D Cluster Map",
            "🔥 Trending & Popular Catalog",
            "📊 Model Analytics & Clustering",
            "📥 Campaign Export & Marketing Hub"
        ],
        index=0
    )

    st.divider()

    if engine is None:

        st.error("⚠️ Model file not found!")

        st.warning(
            "Please ensure that recommender_artifacts.joblib "
            "is present in the application directory."
        )

    else:

        st.success("✅ Model Artifacts Loaded")

        st.caption(
            "📁 Path: recommender_artifacts.joblib"
        )

        if st.button("🔄 Reload Model", width="stretch"):
            st.cache_resource.clear()
            st.rerun()

    st.divider()
    st.caption("Product Recommendation System")


# --- Stop Application if Model is Missing ---
if engine is None:

    st.error("### 📦 Model Artifact Missing")

    st.markdown("""
    The trained recommendation model could not be loaded.

    Please ensure that the following file is available
    in the application directory:

    `recommender_artifacts.joblib`

    Restart the application after adding the model file.
    """)

    st.stop()


# --- Top Hero Banner ---
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🛍️ Product Recommendation System</div>
    <div class="hero-subtitle">
        Enterprise-grade recommendation pipeline utilizing Truncated SVD Latent Space Representation,
        MiniBatch K-Means Behavioral Clustering, and Cluster-Constrained Cosine Collaborative Filtering.
    </div>
</div>
""", unsafe_allow_html=True)


# --- Metric Cards Row ---
n_users = len(engine.user_cluster_map)
n_products = len(engine.all_products)
n_clusters = len(set(engine.user_cluster_map.values()))
n_svd_comp = engine.svd.n_components

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Catalog Users", f"{n_users:,}")

with col2:
    st.metric("Product Catalog Size", f"{n_products:,}")

with col3:
    st.metric("K-Means Segments", f"{n_clusters} Clusters")

with col4:
    st.metric("SVD Latent Features", f"{n_svd_comp} Components")

st.markdown("<br>", unsafe_allow_html=True)


# =========================================================================
# MODULE 1: Existing User Recommender
# =========================================================================

if menu_option == "🎯 Existing User Recommender":

    st.subheader("Personalized Recommendations for Existing Users")

    st.caption(
        "Retrieve cluster peers, calculate cosine similarity weights, "
        "and surface top unrated items with Explainable AI."
    )

    all_users = list(engine.user_cluster_map.keys())

    u_col1, u_col2 = st.columns([3, 1])

    if "selected_user_index" not in st.session_state:
        st.session_state.selected_user_index = 0

    with u_col2:

        st.write("")
        st.write("")

        if st.button("🎲 Random User", width="stretch"):

            st.session_state.selected_user_index = int(
                np.random.randint(0, len(all_users))
            )

            st.rerun()

    with u_col1:

        selected_user = st.selectbox(
            "Select or Search User ID:",
            options=all_users,
            index=st.session_state.selected_user_index
        )

    p_col1, p_col2 = st.columns(2)

    with p_col1:

        top_n = st.slider(
            "Number of Recommendations (Top-N):",
            min_value=3,
            max_value=20,
            value=6,
            step=1
        )

    with p_col2:

        sim_threshold = st.slider(
            "Cosine Similarity Threshold (Cluster Peers):",
            min_value=0.0,
            max_value=0.5,
            value=0.1,
            step=0.02
        )

    if selected_user:

        with st.spinner("Executing Cluster Collaborative Filtering..."):

            result = engine.recommend(
                selected_user,
                top_n=top_n,
                sim_threshold=sim_threshold
            )

            user_ratings = engine.get_user_ratings(selected_user)

        st.markdown("---")

        info_c1, info_c2, info_c3 = st.columns(3)

        with info_c1:
            st.info(
                f"**Assigned K-Means Cluster:** Cluster {result['cluster_id']}"
            )

        with info_c2:
            st.info(
                f"**Cluster Peer Community:** {result['cluster_size']} active users"
            )

        with info_c3:
            st.info(
                f"**User History:** {result['user_rated_count']} items rated"
            )

        with st.expander(
            f"📜 View Past Ratings by User: {selected_user} ({len(user_ratings)} items)"
        ):

            if user_ratings:

                hist_df = pd.DataFrame(
                    list(user_ratings.items()),
                    columns=["Product ID", "Rating"]
                )

                st.dataframe(
                    hist_df.sort_values(
                        by="Rating",
                        ascending=False
                    ),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.write("No recorded ratings.")

        st.markdown(
            f"### 🎯 Top {top_n} Recommendations for `{selected_user}`"
        )

        recs = result["recommendations"]

        if not recs:

            st.warning(
                "No recommendations could be generated with the current "
                "similarity threshold. Try lowering the threshold!"
            )

        else:

            grid_cols = st.columns(min(3, len(recs)))

            for idx, item in enumerate(recs):

                col_target = grid_cols[idx % min(3, len(recs))]

                with col_target:

                    badge_class = (
                        "badge-personalized"
                        if "Cluster" in item["type"]
                        else "badge-popular"
                    )

                    score_display = (
                        f"{item['score']:.2f} / 5.0"
                        if item["score"] is not None
                        else "High Popularity"
                    )

                    explanation_text = item.get(
                        "explanation",
                        "Recommended based on community taste affinity."
                    )

                    st.markdown(f"""
                    <div class="rec-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 0.8rem;">
                            <span style="font-size:1.1rem; font-weight:700; color:#FFFFFF;">#{idx+1} {item['product_id']}</span>
                            <span class="{badge_class}">{item['type']}</span>
                        </div>
                        <p style="color:#A3A8D3; font-size:0.85rem; margin-bottom: 0.3rem;">Predicted Relevance / Score:</p>
                        <h4 style="color:#6C5CE7; margin-top:0; font-weight:800; margin-bottom:0.6rem;">{score_display}</h4>
                        <div class="xai-box">
                            <strong>💡 Why am I seeing this?</strong><br>
                            {explanation_text}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        if result["top_peers"]:

            with st.expander("🤝 Most Similar Peers in K-Means Cluster"):

                peer_df = pd.DataFrame(result["top_peers"])

                peer_df.columns = [
                    "Peer User ID",
                    "Cosine Similarity"
                ]

                chart = alt.Chart(peer_df).mark_bar(
                    cornerRadius=4,
                    color="#6C5CE7"
                ).encode(
                    x=alt.X(
                        "Cosine Similarity:Q",
                        scale=alt.Scale(domain=[0, 1])
                    ),
                    y=alt.Y("Peer User ID:N", sort="-x"),
                    tooltip=[
                        "Peer User ID",
                        "Cosine Similarity"
                    ]
                ).properties(height=250)

                st.altair_chart(
                    chart,
                    width="stretch"
                )

        export_recs_df = pd.DataFrame([
            {
                "User ID": selected_user,
                "Cluster": result["cluster_id"],
                "Rank": i + 1,
                "Product ID": r["product_id"],
                "Score": r["score"],
                "Type": r["type"],
                "Explanation": r.get("explanation", "")
            }
            for i, r in enumerate(recs)
        ])

        csv_data = export_recs_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label=f"📥 Export Recommendations for {selected_user} (CSV)",
            data=csv_data,
            file_name=f"recommendations_{selected_user}.csv",
            mime="text/csv"
        )


# =========================================================================
# MODULE 2: Interactive / Cold-Start User
# =========================================================================

elif menu_option == "🌟 Interactive / Cold-Start User":

    st.subheader("Cold-Start / Interactive User Onboarding")

    st.caption(
        "Provide ratings for a few products to project your tastes "
        "into the SVD latent space and predict your segment."
    )

    st.markdown("#### 1. Rate Catalog Products")

    sample_catalog = engine.global_popular[:15] + engine.all_products[:15]

    sample_catalog = list(
        dict.fromkeys(sample_catalog)
    )[:20]

    chosen_prods = st.multiselect(
        "Choose products to rate:",
        options=sample_catalog,
        default=sample_catalog[:3]
    )

    ratings_input = {}

    if chosen_prods:

        rating_cols = st.columns(
            min(len(chosen_prods), 4)
        )

        for i, prod in enumerate(chosen_prods):

            with rating_cols[i % 4]:

                r = st.slider(
                    f"Rating for `{prod}`:",
                    min_value=1.0,
                    max_value=5.0,
                    value=4.0,
                    step=0.5,
                    key=f"rate_{prod}"
                )

                ratings_input[prod] = r

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button(
        "✨ Project Preferences & Generate Recommendations",
        type="primary",
        use_container_width=True
    ):

        if not ratings_input:

            st.warning(
                "Please select and rate at least one product above!"
            )

        else:

            with st.spinner(
                "Projecting through SVD latent space into K-Means..."
            ):

                new_user_res = engine.recommend_for_new_user(
                    ratings_input,
                    top_n=6
                )

            pred_cluster = new_user_res["predicted_cluster"]

            st.success(
                f"🎯 Successfully mapped into **Cluster {pred_cluster}** "
                f"({new_user_res['cluster_size']} active peers)!"
            )

            st.markdown(
                "### 🎁 Personalized Recommendations for You"
            )

            new_recs = new_user_res["recommendations"]

            if new_recs:

                grid_cols_new = st.columns(
                    min(3, len(new_recs))
                )

                for idx, item in enumerate(new_recs):

                    col_target = grid_cols_new[
                        idx % min(3, len(new_recs))
                    ]

                    with col_target:

                        badge_class = (
                            "badge-personalized"
                            if "Cluster" in item["type"]
                            else "badge-popular"
                        )

                        score_display = (
                            f"{item['score']:.2f} / 5.0"
                            if item["score"] is not None
                            else "High Popularity"
                        )

                        explanation_text = item.get(
                            "explanation",
                            "Recommended based on latent space mapping."
                        )

                        st.markdown(f"""
                        <div class="rec-card">
                            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 0.8rem;">
                                <span style="font-size:1.1rem; font-weight:700; color:#FFFFFF;">#{idx+1} {item['product_id']}</span>
                                <span class="{badge_class}">{item['type']}</span>
                            </div>
                            <p style="color:#A3A8D3; font-size:0.85rem; margin-bottom: 0.3rem;">Predicted Match:</p>
                            <h4 style="color:#6C5CE7; margin-top:0; font-weight:800; margin-bottom:0.6rem;">{score_display}</h4>
                            <div class="xai-box">
                                <strong>💡 Why am I seeing this?</strong><br>
                                {explanation_text}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

            else:
                st.info("No recommendations available for these preferences.")


# =========================================================================
# MODULE 3: Smart Shopping Cart Simulator
# =========================================================================

elif menu_option == "🛒 Smart Shopping Cart Simulator":

    st.subheader("🛒 Smart Shopping Cart & Real-Time Basket Recommender")

    st.caption(
        "Simulate an e-commerce checkout flow. Add items to your cart "
        "to trigger dynamic next-item recommendations."
    )

    if "shopping_cart" not in st.session_state:

        st.session_state.shopping_cart = [
            engine.all_products[0]
        ]

    cart_add_col1, cart_add_col2, cart_add_col3 = st.columns(
        [3, 1, 1]
    )

    with cart_add_col1:

        item_to_add = st.selectbox(
            "Choose a product to add to cart:",
            options=engine.all_products
        )

    with cart_add_col2:

        st.write("")
        st.write("")

        if st.button(
            "➕ Add to Basket",
            use_container_width=True
        ):

            if item_to_add not in st.session_state.shopping_cart:

                st.session_state.shopping_cart.append(
                    item_to_add
                )

                st.rerun()

    with cart_add_col3:

        st.write("")
        st.write("")

        if st.button(
            "🗑️ Clear Basket",
            use_container_width=True
        ):

            st.session_state.shopping_cart = []

            st.rerun()

    st.markdown("#### 🧺 Current Items in Basket:")

    if not st.session_state.shopping_cart:

        st.info(
            "Your shopping cart is empty! Add products above "
            "to get instant basket recommendations."
        )

    else:

        pills_html = "".join([
            f"<span class='cart-pill'>🛍️ {item}</span>"
            for item in st.session_state.shopping_cart
        ])

        st.markdown(
            f"<div>{pills_html}</div><br>",
            unsafe_allow_html=True
        )

        with st.spinner(
            "Calculating Complementary Basket Items..."
        ):

            cart_recs = engine.recommend_from_cart(
                st.session_state.shopping_cart,
                top_n=4
            )

        st.markdown(
            "### ⚡ Recommended to Complement Your Basket:"
        )

        c_items = cart_recs["recommendations"]

        if c_items:

            c_cols = st.columns(
                min(4, len(c_items))
            )

            for idx, c_item in enumerate(c_items):

                with c_cols[idx % min(4, len(c_items))]:

                    score_disp = (
                        f"{c_item['score']:.2f} Match"
                        if c_item["score"]
                        else "Top Pick"
                    )

                    st.markdown(f"""
                    <div class="rec-card">
                        <div style="font-weight:700; color:#FFFFFF; margin-bottom:0.4rem; font-size:1.05rem;">{c_item['product_id']}</div>
                        <span class="badge-personalized">{score_disp}</span>
                        <div class="xai-box" style="margin-top:0.6rem;">
                            <strong>💡 Why am I seeing this?</strong><br>
                            Frequently added by shoppers purchasing items in your current basket.
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    if st.button(
                        "➕ Add to Cart",
                        key=f"add_rec_{c_item['product_id']}",
                        use_container_width=True
                    ):

                        if c_item["product_id"] not in st.session_state.shopping_cart:

                            st.session_state.shopping_cart.append(
                                c_item["product_id"]
                            )

                            st.rerun()


# =========================================================================
# MODULE 4: Interactive 2D Cluster Map
# =========================================================================

elif menu_option == "🌌 Interactive 2D Cluster Map":

    st.subheader("🌌 Interactive 2D Latent Space & Cluster Map")

    st.caption(
        "Visualizing user taste representations in the Truncated SVD "
        "2D coordinate space colored by K-Means segments."
    )

    with st.spinner("Generating 2D Latent Projections..."):

        embed_df = engine.get_user_embeddings_2d()

    highlight_user = st.selectbox(
        "Highlight a specific user on the map:",
        options=["None"] + list(embed_df["User ID"].values)
    )

    base_chart = alt.Chart(embed_df).mark_circle(
        size=60,
        opacity=0.75
    ).encode(
        x=alt.X(
            "SVD Dimension 1:Q",
            title="Latent Component 1"
        ),
        y=alt.Y(
            "SVD Dimension 2:Q",
            title="Latent Component 2"
        ),
        color=alt.Color(
            "Cluster:N",
            scale=alt.Scale(scheme="category10"),
            legend=alt.Legend(title="K-Means Cluster")
        ),
        tooltip=[
            "User ID",
            "Cluster",
            "Ratings Count",
            "SVD Dimension 1",
            "SVD Dimension 2"
        ]
    ).properties(height=520)

    if highlight_user != "None":

        highlight_data = embed_df[
            embed_df["User ID"] == highlight_user
        ]

        highlight_chart = alt.Chart(
            highlight_data
        ).mark_point(
            shape="star",
            size=320,
            color="#FFD700",
            filled=True
        ).encode(
            x="SVD Dimension 1:Q",
            y="SVD Dimension 2:Q",
            tooltip=[
                "User ID",
                "Cluster",
                "Ratings Count"
            ]
        )

        final_chart = base_chart + highlight_chart

        st.altair_chart(
            final_chart,
            width="stretch"
        )

        st.success(
            f"⭐ **{highlight_user}** highlighted as a gold star "
            f"inside `{highlight_data['Cluster'].values[0]}`!"
        )

    else:

        st.altair_chart(
            base_chart,
            width="stretch"
        )


# =========================================================================
# MODULE 5: Trending & Popular Catalog
# =========================================================================

elif menu_option == "🔥 Trending & Popular Catalog":

    st.subheader("🔥 Global Popular Products")

    st.caption(
        "Top rated items across all users, serving as the "
        "high-confidence fallback baseline."
    )

    top_n_pop = st.slider(
        "Show Top Popular Items:",
        min_value=5,
        max_value=50,
        value=15,
        step=5
    )

    popular_items = engine.global_popular[:top_n_pop]

    pop_df = pd.DataFrame({
        "Rank": range(1, len(popular_items) + 1),
        "Product ID": popular_items,
        "Recommendation Tier": [
            "Tier 1 (High Confidence)" if i < 10 else "Tier 2"
            for i in range(len(popular_items))
        ]
    })

    st.dataframe(
        pop_df,
        use_container_width=True,
        hide_index=True
    )


# =========================================================================
# MODULE 6: Model Analytics & Clustering
# =========================================================================

elif menu_option == "📊 Model Analytics & Clustering":

    st.subheader("📊 Model Architecture & Cluster Insights")

    st.caption(
        "Exploratory metrics from the Latent SVD and K-Means clustering stages."
    )

    c_col1, c_col2 = st.columns(2)

    with c_col1:

        st.markdown(
            "#### User Distribution Across K-Means Clusters"
        )

        cluster_df = engine.get_cluster_stats()

        chart_cluster = alt.Chart(
            cluster_df
        ).mark_bar(
            cornerRadius=6,
            color="#6C5CE7"
        ).encode(
            x=alt.X("Cluster:N", sort=None),
            y=alt.Y("User Count:Q"),
            tooltip=[
                "Cluster",
                "User Count"
            ]
        ).properties(height=300)

        st.altair_chart(
            chart_cluster,
            use_container_width=True
        )

    with c_col2:

        st.markdown("#### Pipeline Architecture")

        st.markdown("""
        ```
        Raw Ratings (userId, productId, Rating)
                    │
                    ▼
        Data Filtering (User >= 5, Item >= 10)
                    │
                    ▼
        Pivot Interaction Matrix (csr_matrix)
                    │
                    ▼
        TruncatedSVD + L2 Normalization (Latent Features)
                    │
                    ▼
        MiniBatchKMeans (Cluster Segments)
                    │
                    ▼
        Inside Target Cluster: Cosine Similarity
                    │
                    ▼
        Weighted Collaborative Filtering & Deduplication
        ```
        """)

    st.markdown("---")

    st.markdown("#### Model Bundle Metadata")

    meta_df = pd.DataFrame([
        {
            "Parameter": "TruncatedSVD Latent Components",
            "Value": str(engine.svd.n_components)
        },
        {
            "Parameter": "K-Means Clusters",
            "Value": str(engine.kmeans.n_clusters)
        },
        {
            "Parameter": "User-Item Matrix Shape",
            "Value": (
                f"{engine.user_item_matrix.shape[0]} users × "
                f"{engine.user_item_matrix.shape[1]} products"
            )
        },
        {
            "Parameter": "Global Popular Catalog Cache",
            "Value": f"{len(engine.global_popular)} items"
        }
    ])

    st.table(meta_df)


# =========================================================================
# MODULE 7: Campaign Export & Marketing Hub
# =========================================================================

elif menu_option == "📥 Campaign Export & Marketing Hub":

    st.subheader("📥 Campaign Export & Marketing Hub")

    st.caption(
        "Generate and export bulk personalized recommendations for "
        "email marketing campaigns, CRM syncing, or reporting."
    )

    export_col1, export_col2 = st.columns(2)

    with export_col1:

        export_user_limit = st.slider(
            "Number of Users to Export:",
            min_value=5,
            max_value=min(100, len(engine.user_cluster_map)),
            value=25,
            step=5
        )

    with export_col2:

        export_recs_count = st.slider(
            "Recommendations per User:",
            min_value=3,
            max_value=10,
            value=5
        )

    if st.button(
        "🚀 Generate Marketing Export Data",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "Compiling batch recommendations across users..."
        ):

            export_rows = []

            target_users = list(
                engine.user_cluster_map.keys()
            )[:export_user_limit]

            for u in target_users:

                u_res = engine.recommend(
                    u,
                    top_n=export_recs_count
                )

                rec_ids = [
                    r["product_id"]
                    for r in u_res["recommendations"]
                ]

                export_rows.append({
                    "User ID": u,
                    "Cluster": u_res["cluster_id"],
                    "Cluster Size": u_res["cluster_size"],
                    "Top Recommendations": ", ".join(rec_ids),
                    "Primary Recommended Product": (
                        rec_ids[0] if rec_ids else "N/A"
                    )
                })

            export_df = pd.DataFrame(export_rows)

            st.session_state.batch_export_df = export_df

    if "batch_export_df" in st.session_state:

        st.markdown("#### 📋 Campaign Data Preview:")

        st.dataframe(
            st.session_state.batch_export_df,
            use_container_width=True,
            hide_index=True
        )

        down_col1, down_col2 = st.columns(2)

        with down_col1:

            csv_export = (
                st.session_state.batch_export_df
                .to_csv(index=False)
                .encode("utf-8")
            )

            st.download_button(
                label="📥 Download Campaign CSV",
                data=csv_export,
                file_name="marketing_campaign_recommendations.csv",
                mime="text/csv",
                use_container_width=True
            )

        with down_col2:

            json_export = (
                st.session_state.batch_export_df
                .to_json(orient="records", indent=2)
                .encode("utf-8")
            )

            st.download_button(
                label="📥 Download Campaign JSON",
                data=json_export,
                file_name="marketing_campaign_recommendations.json",
                mime="application/json",
                use_container_width=True
            )

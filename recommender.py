"""
Recommender Engine Module
Implements the hybrid Latent SVD + K-Means Clustering + Cosine Similarity Collaborative Filtering
with Explainable AI (XAI), 2D Latent Space Projections, and Real-Time Cart Basket Recommendations.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

class RecommenderEngine:
    def __init__(self, artifact_path="recommender_artifacts.joblib"):
        if not os.path.exists(artifact_path):
            raise FileNotFoundError(
                f"Model file '{artifact_path}' not found! "
                "Please place your trained recommender_artifacts.joblib in the project directory, "
                "or run generate_sample_artifacts.py to create demo artifacts."
            )
        bundle = joblib.load(artifact_path)
        self.svd = bundle["svd_model"]
        self.kmeans = bundle["kmeans_model"]
        self.user_cluster_map = bundle["user_cluster_map"]
        self.user_item_matrix = bundle["user_item_matrix"]
        self.user_seen_items = bundle["user_seen_items"]
        self.global_popular = bundle["global_popular"]
        self.all_products = bundle["all_products"]

        # Cache cluster -> list of users for fast retrieval
        self.cluster_to_users = {}
        for uid, cid in self.user_cluster_map.items():
            self.cluster_to_users.setdefault(cid, []).append(uid)

        # Precompute item stats summary for fast retrieval
        item_counts = (self.user_item_matrix > 0).sum(axis=0)
        item_sums = self.user_item_matrix.sum(axis=0)
        item_means = np.divide(item_sums, item_counts, out=np.zeros_like(item_sums, dtype=float), where=item_counts > 0)
        self.item_stats = pd.DataFrame({"count": item_counts, "mean": item_means}, index=self.user_item_matrix.columns)

        # Precompute 2D projection for fast visual mapping
        self._cached_embeddings_2d = None

    def get_cluster_for_user(self, user_id: str):
        return self.user_cluster_map.get(user_id, None)

    def get_user_seen_items(self, user_id: str):
        return self.user_seen_items.get(user_id, set())

    def get_user_ratings(self, user_id: str) -> dict:
        if user_id in self.user_item_matrix.index:
            row = self.user_item_matrix.loc[user_id]
            non_zero = row[row > 0]
            return non_zero.to_dict()
        return {}

    def recommend(self, user_id: str, top_n: int = 5, sim_threshold: float = 0.1) -> dict:
        """
        Generates recommendations for an existing user with Explainable AI (XAI) diagnostics.
        """
        # Case 1: Unseen or Cold-Start User -> Return Popular Fallback
        if user_id not in self.user_cluster_map:
            recs = self.global_popular[:top_n]
            return {
                "user_id": user_id,
                "is_cold_start": True,
                "cluster_id": None,
                "cluster_size": 0,
                "recommendations": [
                    {
                        "product_id": pid,
                        "score": None,
                        "type": "Global Popular",
                        "explanation": "High catalog popularity & top customer review consensus across all segments."
                    }
                    for pid in recs
                ],
                "top_peers": [],
                "user_rated_count": 0
            }

        # Case 2: Known User -> Cluster-Constrained Collaborative Filtering
        cluster_id = self.user_cluster_map[user_id]
        cluster_users = self.cluster_to_users.get(cluster_id, [])

        cluster_df = self.user_item_matrix.loc[cluster_users]
        target_vec = self.user_item_matrix.loc[[user_id]]

        # Compute cosine similarity with peers in the same cluster
        sim_scores = cosine_similarity(target_vec, cluster_df)[0]
        sim_series = pd.Series(sim_scores, index=cluster_users).drop(user_id, errors="ignore")
        peers = sim_series[sim_series >= sim_threshold].sort_values(ascending=False).head(20)

        top_peer_name = peers.index[0] if len(peers) > 0 else "peers"
        top_peer_sim = f"{peers.iloc[0]*100:.0f}%" if len(peers) > 0 else "high"

        # Weight candidate item ratings
        if len(peers) == 0 or peers.sum() == 0:
            candidate_scores = cluster_df.mean(axis=0)
        else:
            peer_ratings = cluster_df.loc[peers.index].values
            weighted_ratings = peers.values.dot(peer_ratings) / peers.sum()
            candidate_scores = pd.Series(weighted_ratings, index=self.all_products)

        # Exclude already seen products
        seen = self.user_seen_items.get(user_id, set())
        unrated_scores = candidate_scores.drop(labels=list(seen), errors="ignore")
        top_items = unrated_scores.sort_values(ascending=False).head(top_n)

        # If not enough items found via peer ratings, supplement with global popular
        recommended_list = []
        for pid, score in top_items.items():
            if score > 0:
                explanation = f"Top-rated by {len(peers)} peers in Cluster {cluster_id} (Closest peer: {top_peer_name} with {top_peer_sim} taste similarity)."
                recommended_list.append({
                    "product_id": pid,
                    "score": float(score),
                    "type": "Personalized (Cluster CF)",
                    "explanation": explanation
                })

        if len(recommended_list) < top_n:
            seen_and_recommended = seen.union({r["product_id"] for r in recommended_list})
            for pop_pid in self.global_popular:
                if pop_pid not in seen_and_recommended:
                    recommended_list.append({
                        "product_id": pop_pid,
                        "score": None,
                        "type": "Popularity Fallback",
                        "explanation": "High catalog popularity & top customer review consensus across all segments."
                    })
                if len(recommended_list) == top_n:
                    break

        top_peers_data = [
            {"peer_user_id": pid, "similarity_score": round(float(sim), 4)}
            for pid, sim in peers.head(10).items()
        ]

        return {
            "user_id": user_id,
            "is_cold_start": False,
            "cluster_id": cluster_id,
            "cluster_size": len(cluster_users),
            "recommendations": recommended_list,
            "top_peers": top_peers_data,
            "user_rated_count": len(seen)
        }

    def assign_new_user_cluster(self, user_ratings_dict: dict) -> int:
        """
        Projects a brand-new user with a few ratings into the latent space
        using the saved TruncatedSVD and assigns them to a K-Means cluster.
        """
        vector = np.zeros((1, len(self.all_products)), dtype=np.float32)
        prod_to_idx = {p: i for i, p in enumerate(self.all_products)}

        for prod_id, rating in user_ratings_dict.items():
            if prod_id in prod_to_idx:
                vector[0, prod_to_idx[prod_id]] = float(rating)

        # Transform through saved SVD and L2-normalize
        latent_vec = self.svd.transform(vector)
        norm_vec = normalize(latent_vec)

        # Predict cluster using saved K-Means
        predicted_cluster = int(self.kmeans.predict(norm_vec)[0])
        return predicted_cluster

    def recommend_for_new_user(self, user_ratings_dict: dict, top_n: int = 5, sim_threshold: float = 0.05) -> dict:
        """
        Projects a new user into the latent space, finds their cluster peers,
        weights their peer ratings, and provides personalized recommendations with XAI.
        """
        if not user_ratings_dict:
            recs = self.global_popular[:top_n]
            return {
                "predicted_cluster": None,
                "cluster_size": 0,
                "recommendations": [
                    {
                        "product_id": p,
                        "score": None,
                        "type": "Global Popular",
                        "explanation": "High catalog popularity & top customer review consensus."
                    }
                    for p in recs
                ],
                "top_peers": []
            }

        predicted_cluster = self.assign_new_user_cluster(user_ratings_dict)
        cluster_users = self.cluster_to_users.get(predicted_cluster, [])

        if not cluster_users:
            recs = [p for p in self.global_popular if p not in user_ratings_dict][:top_n]
            return {
                "predicted_cluster": predicted_cluster,
                "cluster_size": 0,
                "recommendations": [
                    {
                        "product_id": p,
                        "score": None,
                        "type": "Global Popular",
                        "explanation": "High catalog popularity fallback for newly created segment."
                    }
                    for p in recs
                ],
                "top_peers": []
            }

        cluster_df = self.user_item_matrix.loc[cluster_users]

        # Construct new user vector
        vector = np.zeros((1, len(self.all_products)), dtype=np.float32)
        prod_to_idx = {p: i for i, p in enumerate(self.all_products)}
        for prod_id, rating in user_ratings_dict.items():
            if prod_id in prod_to_idx:
                vector[0, prod_to_idx[prod_id]] = float(rating)

        target_df = pd.DataFrame(vector, columns=self.all_products)
        sim_scores = cosine_similarity(target_df, cluster_df)[0]
        sim_series = pd.Series(sim_scores, index=cluster_users)
        peers = sim_series[sim_series >= sim_threshold].sort_values(ascending=False).head(20)

        if len(peers) == 0 or peers.sum() == 0:
            candidate_scores = cluster_df.mean(axis=0)
        else:
            peer_ratings = cluster_df.loc[peers.index].values
            weighted_ratings = peers.values.dot(peer_ratings) / peers.sum()
            candidate_scores = pd.Series(weighted_ratings, index=self.all_products)

        # Exclude items the new user already rated
        rated_items = set(user_ratings_dict.keys())
        unrated_scores = candidate_scores.drop(labels=list(rated_items), errors="ignore")
        top_items = unrated_scores.sort_values(ascending=False).head(top_n)

        recommended_list = []
        for pid, score in top_items.items():
            if score > 0:
                explanation = f"Matches behavioral preferences of active shoppers in your assigned Cluster {predicted_cluster}."
                recommended_list.append({
                    "product_id": pid,
                    "score": float(score),
                    "type": "Cluster-Personalized",
                    "explanation": explanation
                })

        if len(recommended_list) < top_n:
            seen_prods = rated_items.union({r["product_id"] for r in recommended_list})
            for pop_pid in self.global_popular:
                if pop_pid not in seen_prods:
                    recommended_list.append({
                        "product_id": pop_pid,
                        "score": None,
                        "type": "Popularity Fallback",
                        "explanation": "High catalog popularity & top customer review consensus."
                    })
                if len(recommended_list) == top_n:
                    break

        top_peers_data = [
            {"peer_user_id": pid, "similarity_score": round(float(sim), 4)}
            for pid, sim in peers.head(10).items()
        ]

        return {
            "predicted_cluster": predicted_cluster,
            "cluster_size": len(cluster_users),
            "recommendations": recommended_list,
            "top_peers": top_peers_data
        }

    def recommend_from_cart(self, cart_products: list, top_n: int = 4) -> dict:
        """
        Smart Cart Basket Simulator:
        Treats items in the cart as rated 5.0 and predicts the optimal complementary items.
        """
        if not cart_products:
            recs = self.global_popular[:top_n]
            return {
                "recommendations": [
                    {
                        "product_id": p,
                        "score": None,
                        "type": "Trending Addition",
                        "explanation": "Top-trending item frequently purchased by shoppers."
                    }
                    for p in recs
                ]
            }

        cart_dict = {p: 5.0 for p in cart_products if p in self.all_products}
        res = self.recommend_for_new_user(cart_dict, top_n=top_n)
        
        # Ensure cart items are excluded
        filtered_recs = [r for r in res["recommendations"] if r["product_id"] not in cart_products][:top_n]
        return {"recommendations": filtered_recs, "cluster": res.get("predicted_cluster")}

    def get_user_embeddings_2d(self) -> pd.DataFrame:
        """
        Computes 2D coordinate projections of all catalog users for interactive cluster mapping.
        """
        if self._cached_embeddings_2d is not None:
            return self._cached_embeddings_2d

        # Transform user-item matrix into SVD space
        matrix_vals = self.user_item_matrix.values
        latent = self.svd.transform(matrix_vals)
        norm_latent = normalize(latent)

        uids = self.user_item_matrix.index.tolist()
        dim1 = norm_latent[:, 0]
        dim2 = norm_latent[:, 1] if norm_latent.shape[1] > 1 else np.zeros_like(dim1)
        clusters = [f"Cluster {self.user_cluster_map.get(u, 0)}" for u in uids]
        ratings_cnt = [len(self.user_seen_items.get(u, set())) for u in uids]

        df_2d = pd.DataFrame({
            "User ID": uids,
            "SVD Dimension 1": dim1.round(4),
            "SVD Dimension 2": dim2.round(4),
            "Cluster": clusters,
            "Ratings Count": ratings_cnt
        })

        self._cached_embeddings_2d = df_2d
        return df_2d

    def get_similar_items(self, product_id: str, top_n: int = 5) -> list:
        """
        Calculates item-to-item similarity across the user interaction space.
        """
        if product_id not in self.all_products or product_id not in self.user_item_matrix.columns:
            fallback = [p for p in self.global_popular if p != product_id][:top_n]
            return [
                {
                    "product_id": p,
                    "similarity_score": 85.0,
                    "total_ratings": int((self.user_item_matrix[p] > 0).sum()) if p in self.user_item_matrix.columns else 0,
                    "average_rating": round(float(self.user_item_matrix[p].replace(0, np.nan).mean()), 2) if p in self.user_item_matrix.columns else 4.5
                }
                for p in fallback
            ]

        target_item_vec = self.user_item_matrix[[product_id]].T
        item_matrix_t = self.user_item_matrix.T
        
        sim_scores = cosine_similarity(target_item_vec, item_matrix_t)[0]
        sim_series = pd.Series(sim_scores, index=self.user_item_matrix.columns).drop(product_id, errors="ignore")
        top_peers = sim_series.sort_values(ascending=False).head(top_n)

        results = []
        for pid, score in top_peers.items():
            col = self.user_item_matrix[pid]
            non_zero = col[col > 0]
            cnt = int(len(non_zero))
            avg_r = round(float(non_zero.mean()), 2) if cnt > 0 else 0.0
            results.append({
                "product_id": pid,
                "similarity_score": round(float(score) * 100, 1),
                "total_ratings": cnt,
                "average_rating": avg_r
            })
        return results

    def get_cluster_stats(self) -> pd.DataFrame:
        counts = {}
        for c in set(self.user_cluster_map.values()):
            counts[f"Cluster {c}"] = len(self.cluster_to_users.get(c, []))
        return pd.DataFrame(list(counts.items()), columns=["Cluster", "User Count"])


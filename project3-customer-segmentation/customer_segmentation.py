"""
Project 3: Unsupervised Learning - Customer Segmentation
Goal: discover hidden groupings in unlabeled retail data using PCA + K-Means,
pick optimal K via Elbow Method + Silhouette Score, and translate clusters
into business personas.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RANDOM_STATE = 42


# ---------- 1. Generate a realistic 20+ column unlabeled retail dataset ----------
def make_retail_dataset(n_samples=2000, n_clusters=4):
    X, _ = make_blobs(
        n_samples=n_samples,
        centers=n_clusters,
        n_features=22,
        cluster_std=2.5,
        random_state=RANDOM_STATE,
    )
    cols = [
        "total_spend_12m", "num_orders_12m", "avg_order_value", "days_since_last_purchase",
        "num_categories_bought", "return_rate", "loyalty_points", "app_sessions_30d",
        "web_sessions_30d", "email_open_rate", "coupon_usage_rate", "avg_basket_size",
        "weekend_purchase_ratio", "night_purchase_ratio", "discount_sensitivity",
        "referral_count", "wishlist_items", "cart_abandon_rate", "support_tickets",
        "review_count", "subscription_flag", "premium_category_ratio"
    ]
    df = pd.DataFrame(X, columns=cols)
    # scale a few into believable real-world ranges
    df["total_spend_12m"] = np.abs(df["total_spend_12m"] * 800 + 3000).round(2)
    df["num_orders_12m"] = np.abs(df["num_orders_12m"] * 3 + 12).round(0)
    df["days_since_last_purchase"] = np.abs(df["days_since_last_purchase"] * 10 + 20).round(0)
    return df


def main():
    print("Generating synthetic retail customer data...")
    df = make_retail_dataset()
    print(f"Shape: {df.shape}")

    # ---------- 2. Scale + PCA ----------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)

    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    print(f"Explained variance (3 PCs): {pca.explained_variance_ratio_.round(3)}")
    print(f"Total variance captured: {pca.explained_variance_ratio_.sum():.3f}")

    # ---------- 3. Elbow Method + Silhouette Score to pick K ----------
    k_range = range(2, 9)
    inertias = []
    sil_scores = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_pca)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_pca, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(list(k_range), inertias, marker="o")
    axes[0].set_title("Elbow Method")
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Inertia")

    axes[1].plot(list(k_range), sil_scores, marker="o", color="orange")
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Score")
    plt.tight_layout()
    plt.savefig("elbow_silhouette.png", dpi=150)
    print("Saved elbow_silhouette.png")

    best_k = list(k_range)[int(np.argmax(sil_scores))]
    print(f"\nOptimal K (best silhouette): {best_k}")

    # ---------- 4. Final K-Means fit ----------
    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_pca)

    # ---------- 5. Visualize clusters (first 2 PCs) ----------
    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df["cluster"], cmap="tab10", alpha=0.6, s=15)
    plt.title(f"Customer Segments (K={best_k}) - PCA projection")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig("clusters_pca.png", dpi=150)
    print("Saved clusters_pca.png")

    # ---------- 6. Translate clusters into personas ----------
    profile = df.groupby("cluster").mean(numeric_only=True).round(1)
    profile["count"] = df["cluster"].value_counts().sort_index()
    print("\n=== Cluster Profiles ===")
    print(profile[["total_spend_12m", "num_orders_12m", "days_since_last_purchase",
                    "discount_sensitivity", "count"]])

    personas = []
    spend_median = profile["total_spend_12m"].median()
    recency_median = profile["days_since_last_purchase"].median()

    for c in profile.index:
        spend = profile.loc[c, "total_spend_12m"]
        recency = profile.loc[c, "days_since_last_purchase"]
        if spend >= spend_median and recency <= recency_median:
            persona = "High-Value Engaged Shopper"
        elif spend >= spend_median and recency > recency_median:
            persona = "High-Value At-Risk (Win-back target)"
        elif spend < spend_median and recency <= recency_median:
            persona = "Frequent Bargain Shopper"
        else:
            persona = "Low-Activity Churn Risk"
        personas.append(persona)

    profile["persona"] = personas
    profile.to_csv("cluster_personas.csv")
    print("\n=== Personas ===")
    print(profile[["persona", "count"]])
    print("\nSaved cluster_personas.csv")


if __name__ == "__main__":
    main()

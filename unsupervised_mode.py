
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


# ==================================================
# 1. LOAD DATASET
# ==================================================

data = pd.read_csv("creditcard.csv")

print("Dataset shape:", data.shape)

print("\nOriginal class distribution:")
print(data["Class"].value_counts())


# ==================================================
# 2. PREPROCESSING
# ==================================================

# Keep Class separately for evaluation only.
# It will NOT be used for clustering.

X = data.drop(columns=["Class"])
y = data["Class"]


# Standardize the features

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("\nStandardization completed.")


# ==================================================
# 3. APPLY K-MEANS CLUSTERING
# ==================================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10,
    max_iter=300
)

start_time = time.time()

clusters = kmeans.fit_predict(X_scaled)

end_time = time.time()

print("\nK-Means Training Time:",
      round(end_time - start_time, 2), "seconds")


# Store cluster assignments

data["Cluster"] = clusters


# ==================================================
# 4. CLUSTER DISTRIBUTION
# ==================================================

print("\nCluster Distribution:")

print(data["Cluster"].value_counts().sort_index())


# ==================================================
# 5. COMPARE CLUSTERS WITH ACTUAL FRAUD LABELS
# ==================================================

print("\nFraud Distribution Across Clusters:")

cluster_comparison = pd.crosstab(
    data["Cluster"],
    y,
    rownames=["Cluster"],
    colnames=["Actual Class"]
)

print(cluster_comparison)


# Calculate fraud percentage in each cluster

fraud_percentage = (
    data.groupby("Cluster")["Class"].mean() * 100
)

print("\nFraud Percentage Per Cluster:")

print(fraud_percentage)


# ==================================================
# 6. PCA DIMENSIONALITY REDUCTION
# ==================================================

pca = PCA(
    n_components=2,
    random_state=42
)

X_pca = pca.fit_transform(X_scaled)

print("\nPCA Explained Variance:")

print(pca.explained_variance_ratio_)

print(
    "Total variance retained:",
    round(pca.explained_variance_ratio_.sum() * 100, 2),
    "%"
)


# ==================================================
# 7. VISUALIZE K-MEANS CLUSTERS
# ==================================================

plt.figure(figsize=(12, 8))

plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=clusters,
    cmap="viridis",
    s=5,
    alpha=0.5
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title("Credit Card Transactions - K-Means Clustering")

plt.colorbar(label="Cluster")

plt.tight_layout()
plt.show()


# ==================================================
# 8. VISUALIZE ACTUAL FRAUD VS LEGITIMATE
# ==================================================

plt.figure(figsize=(12, 8))

plt.scatter(
    X_pca[y == 0, 0],
    X_pca[y == 0, 1],
    label="Legitimate",
    s=5,
    alpha=0.3
)

plt.scatter(
    X_pca[y == 1, 0],
    X_pca[y == 1, 1],
    label="Fraud",
    s=15,
    alpha=0.8
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.title("Actual Fraud vs Legitimate Transactions (PCA)")

plt.legend()

plt.tight_layout()
plt.show()


# ==================================================
# 9. SILHOUETTE SCORE
# ==================================================

# Sample observations to make computation faster

sample_size = min(10000, len(X_scaled))

silhouette = silhouette_score(
    X_scaled,
    clusters,
    sample_size=sample_size,
    random_state=42
)

print("\nSilhouette Score:", round(silhouette, 4))

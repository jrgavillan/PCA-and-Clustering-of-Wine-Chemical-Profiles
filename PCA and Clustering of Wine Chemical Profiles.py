# -*- coding: utf-8 -*-
"""
Created on Sun Nov 30 10:23:27 2025

@author: jrgav
"""

# Wine Data: PCA, k-means, and Hierarchical Clustering
import os
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import dendrogram, linkage

sns.set(style="whitegrid", context="notebook")

# results folder
RESULTS_PATH = "results"
os.makedirs(RESULTS_PATH, exist_ok=True)

# Load and Inspect Data

data_path = "wine-clustering.csv"  
df = pd.read_csv(data_path)

print("Shape:", df.shape)
display(df.head())
display(df.describe())

print("\nMissing values per column:")
print(df.isna().sum())

# Standardize Features

features = df.columns
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])
print("Scaled data shape:", X_scaled.shape)

# PCA: Full Decomposition and Variance Explained

pca_full = PCA()
pca_full.fit(X_scaled)

explained_var = pca_full.explained_variance_ratio_
cum_explained_var = np.cumsum(explained_var)

print("\nExplained variance by component:")
for i, (ev, cev) in enumerate(zip(explained_var, cum_explained_var), start=1):
    print(f"PC{i}: {ev:.3f}, cumulative: {cev:.3f}")

plt.figure()
plt.plot(range(1, len(explained_var) + 1), cum_explained_var, marker="o")
plt.axhline(y=0.80, color="r", linestyle="--", label="80% variance threshold")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Cumulative Explained Variance")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, "01_pca_cumulative_variance.png"))
plt.show()

# PCA: Retain Components for 80% Variance

pca = PCA(n_components=0.80)
X_pca = pca.fit_transform(X_scaled)

print("\nNumber of principal components selected:", pca.n_components_)
print("Shape of PCA-transformed data:", X_pca.shape)

loadings = pd.DataFrame(
    pca.components_.T,
    columns=[f"PC{i+1}" for i in range(pca.n_components_)],
    index=features
)

display(loadings.head())

plt.figure(figsize=(8, 6))
sns.heatmap(loadings, cmap="viridis")
plt.title("PCA Loadings")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, "02_pca_loadings_heatmap.png"))
plt.show()

loadings.to_csv(os.path.join(RESULTS_PATH, "pca_loadings.csv"))

# k-means: Evaluate k = 2–9

k_values = range(2, 10)
inertias = []
silhouette_scores = []

for k in k_values:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_pca)
    inertias.append(kmeans.inertia_)
    sil = silhouette_score(X_pca, labels)
    silhouette_scores.append(sil)
    print(f"k = {k}: inertia = {kmeans.inertia_:.1f}, silhouette = {sil:.3f}")

plt.figure()
plt.plot(k_values, inertias, marker="o")
plt.title("k-means Elbow Plot")
plt.xlabel("k")
plt.ylabel("Inertia")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, "03_kmeans_elbow_plot.png"))
plt.show()

plt.figure()
plt.plot(k_values, silhouette_scores, marker="o")
plt.title("k-means Silhouette Scores")
plt.xlabel("k")
plt.ylabel("Silhouette Score")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, "04_kmeans_silhouette_scores.png"))
plt.show()

# k-means Final Model (k = 3)

best_k = 3

kmeans_best = KMeans(n_clusters=best_k, n_init=10, random_state=42)
df["kmeans_cluster"] = kmeans_best.fit_predict(X_pca)

print(df["kmeans_cluster"].value_counts())

kmeans_centers_pca = pd.DataFrame(
    kmeans_best.cluster_centers_,
    columns=[f"PC{i+1}" for i in range(pca.n_components_)]
)

plt.figure()
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=df["kmeans_cluster"], palette="Set1")
plt.title("k-means Clusters (PC1 vs PC2)")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, "05_kmeans_clusters_pca.png"))
plt.show()

cluster_means_kmeans = df.groupby("kmeans_cluster")[features].mean()
cluster_means_kmeans.to_csv(os.path.join(RESULTS_PATH, "kmeans_cluster_means_original_features.csv"))
kmeans_centers_pca.to_csv(os.path.join(RESULTS_PATH, "kmeans_cluster_centers_pca.csv"))

# Hierarchical Clustering

Z = linkage(X_pca, method="ward")

plt.figure(figsize=(10, 4))
dendrogram(Z)
plt.title("Hierarchical Clustering Dendrogram")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, "06_hierarchical_dendrogram.png"))
plt.show()

hc = AgglomerativeClustering(
    n_clusters=best_k,
    metric="euclidean",
    linkage="ward"
)
df["hc_cluster"] = hc.fit_predict(X_pca)

print(df["hc_cluster"].value_counts())

plt.figure()
sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=df["hc_cluster"], palette="Set2")
plt.title("Hierarchical Clusters (PC1 vs PC2)")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, "07_hierarchical_clusters_pca.png"))
plt.show()

cluster_means_hc = df.groupby("hc_cluster")[features].mean()
cluster_means_hc.to_csv(os.path.join(RESULTS_PATH, "hierarchical_cluster_means_original_features.csv"))

# Compare Both Models & Export All Results

contingency = pd.crosstab(df["kmeans_cluster"], df["hc_cluster"])
contingency.to_csv(os.path.join(RESULTS_PATH, "kmeans_vs_hierarchical_contingency.csv"))
display(contingency)

pca_scores = pd.DataFrame(
    X_pca,
    columns=[f"PC{i+1}" for i in range(pca.n_components_)]
)

results_df = pd.concat(
    [df[features].reset_index(drop=True),
     pca_scores,
     df[["kmeans_cluster", "hc_cluster"]].reset_index(drop=True)],
    axis=1
)

results_df.to_csv(os.path.join(RESULTS_PATH, "wine_clustering_complete_results.csv"), index=False)

print("\n✓ All CSV and PNG files saved to the 'results/' folder.")

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import umap
import hdbscan
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# 1. SIMULATE / PREPARE ADD-ONE DEVIANCE EXPLAINED DATA
# ==============================================================================
np.random.seed(42)

n_samples = 25000
n_clusters = 22

# Generating structured multi-cluster deviance patterns
X_deviance, _ = make_blobs(
    n_samples=n_samples,
    n_features=30,
    centers=n_clusters,
    cluster_std=1.7,
    random_state=42
)

# Standardize features
X_scaled = StandardScaler().fit_transform(X_deviance)

# ==============================================================================
# 2. UMAP DIMENSIONALITY REDUCTION
# ==============================================================================
reducer = umap.UMAP(
    n_neighbors=20,
    min_dist=0.1,
    n_components=2,
    metric='euclidean',
    random_state=42
)
embedding = reducer.fit_transform(X_scaled)

# ==============================================================================
# 3. HDBSCAN CLUSTERING
# ==============================================================================
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=200,
    min_samples=15
)
cluster_labels = clusterer.fit_predict(embedding)

# ==============================================================================
# 4. PLOT WITH TITLE AND AXES (NO POINT LABELS / ANNOTATIONS)
# ==============================================================================
fig, ax = plt.subplots(figsize=(10, 9), dpi=300)

# Dense scatter plot (matching example screenshot density & point style)
scatter = ax.scatter(
    embedding[:, 0],
    embedding[:, 1],
    c=cluster_labels,
    cmap='tab20',
    s=0.8,
    alpha=0.7,
    linewidths=0
)

# Clean bounding box spines
for spine in ax.spines.values():
    spine.set_linewidth(1.2)
    spine.set_color('black')

# Axis formatting
ax.tick_params(
    axis='both',
    which='both',
    direction='out',
    length=5,
    width=1.2,
    labelsize=11
)

# Titles and Axis Labels
ax.set_title("UMAP Clustering of Predictor-Level Deviance Explained", fontsize=14, fontweight='bold', pad=12)
ax.set_xlabel("UMAP 1", fontsize=12, labelpad=8)
ax.set_ylabel("UMAP 2", fontsize=12, labelpad=8)

plt.tight_layout()
plt.show()
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs


def initialize_centroids(X, n_clusters, random_state=None):
    if random_state:
        np.random.seed(random_state)
    
    n_samples = X.shape[0]
    random_idx = np.random.choice(n_samples, n_clusters, replace=False)
    return X[random_idx].copy()


def assign_labels(X, centroids):
    distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
    return np.argmin(distances, axis=1)


def update_centroids(X, labels, centroids, n_clusters):
    new_centroids = np.array([
        X[labels == k].mean(axis=0) if np.any(labels == k) else centroids[k]
        for k in range(n_clusters)
    ])
    return new_centroids


def check_convergence(old_centroids, new_centroids, tol):
    shift = np.linalg.norm(new_centroids - old_centroids, axis=1)
    return np.all(shift < tol)


def fit_kmeans(X, n_clusters=3, max_iter=100, tol=1e-4, random_state=None):
    centroids = initialize_centroids(X, n_clusters, random_state)
    
    for i in range(max_iter):
        labels = assign_labels(X, centroids)
        new_centroids = update_centroids(X, labels, centroids, n_clusters)
        
        if check_convergence(centroids, new_centroids, tol):
            break
        
        centroids = new_centroids
    
    return centroids, labels

X, _ = make_blobs(n_samples=300, centers=4, cluster_std=1.0, random_state=42)

centroids, labels = fit_kmeans(X, n_clusters=4, random_state=42)

plt.figure(figsize=(10, 7))
plt.scatter(X[:, 0], X[:, 1], c=labels, s=30, cmap='viridis', alpha=0.6)
plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=200, edgecolors='black', label='Центроиды')
plt.show()

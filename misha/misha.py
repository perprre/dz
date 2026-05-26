import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from tqdm import tqdm
from sklearn.decomposition import PCA

def optimal_k(data_scaled, n=10):
    np.random.seed(42)
    sample_size = 5000
    if len(data_scaled) > sample_size:
        idx = np.random.choice(len(data_scaled), sample_size, replace=False)
        data_sample = data_scaled[idx]
    else:
        data_sample = data_scaled

    sc = []
    k_s = list(range(2, n + 1))
    ints = []
    
    for i in tqdm(k_s):
        km = KMeans(n_clusters=i, n_init=10, max_iter=300, random_state=42)
        labels = km.fit_predict(data_sample)
        ints.append(km.inertia_)
        sc.append(silhouette_score(data_sample, labels))

    best_k = k_s[np.argmax(sc)]

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(k_s, ints, marker='o', linestyle='-', color='b')
    plt.title('Метод локтя (Inertia)')
    plt.xlabel('Количество кластеров (k)')

    plt.subplot(1, 2, 2)
    plt.plot(k_s, sc, marker='o', linestyle='-', color='orange')
    plt.title(f'Silhouette Score (оптимум при k={best_k})')
    plt.xlabel('Количество кластеров (k)')
    plt.tight_layout()
    plt.show()

    return best_k

def main():
    data = pd.read_csv('data.csv')
    
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    optimal = optimal_k(data_scaled, n=10)

    km = KMeans(n_clusters=optimal, n_init=10, max_iter=300, random_state=42)
    labels = km.fit_predict(data_scaled)
    data['cluster'] = labels 

    pca = PCA(n_components=2)
    data_2d = pca.fit_transform(data_scaled)
    
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=data_2d[:, 0], y=data_2d[:, 1], hue=data['cluster'], 
                    palette='Set1', alpha=0.5, s=15, edgecolor='w', linewidth=0.5)
    plt.title(f'K-Means Clustering (k={optimal}) на PCA проекции')
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.show()

    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=data, x='x7', y='x3', hue='cluster', 
                    palette='Set1', alpha=0.5, s=15, linewidths=0)
    plt.title('Хорошо')
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.show()

if __name__ == '__main__':
    main()
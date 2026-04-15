import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.metrics import silhouette_samples, silhouette_score

# Set environment variable to control thread usage
os.environ["OMP_NUM_THREADS"] = "1"
n_clusters = 2

# Load the wine dataset
wine = pd.read_csv("winequality-red.csv", sep=";")
df = pd.DataFrame(wine, columns=wine.columns)
x_data = np.array(df[["residual sugar", "alcohol"]])
y_data = np.array(df["quality"])

# Instantiate the KMeans model
kmeans = KMeans(n_clusters=n_clusters, n_init=20, max_iter=500)

# Fit the model to the entire dataset
kmeans.fit(x_data)
centroides = kmeans.cluster_centers_

# Predict labels for the entire dataset
labels = kmeans.predict(x_data)

# Visualize the results
plt.figure(figsize=(8, 6))

# Graficar los puntos de datos
for j in range(n_clusters):
    plt.scatter(x_data[labels == j, 0], x_data[labels == j, 1], label=f'Cluster {j+1}')

# Graficar los centros de los clústeres
for cluster_center in centroides:
    plt.scatter(cluster_center[0], cluster_center[1], marker='*', s=200, c='black')

plt.title("KMeans Clustering (Wine Dataset)")
plt.xlabel("Residual Sugar")
plt.ylabel("Alcohol")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# Imprimir información sobre los clústeres en consola
for j, cluster_center in enumerate(centroides):
    cluster_values = x_data[labels == j]
    cluster_size = len(cluster_values)
    print(f"Cluster {j+1}:")
    print(f"Cantidad de puntos: {cluster_size}")
    print(f"Centro del clúster: {cluster_center}\n")

# Método de codo para la validación de inercia
def inertia_validation(k, x_data):
    k_values = np.arange(2, k)
    inertia_values = []

    for k in k_values:
        kmeans = KMeans(n_clusters=k, n_init=10, max_iter=300)
        kmeans.fit(x_data)
        inertia = kmeans.inertia_
        inertia_values.append(inertia)

    plt.figure(figsize=(8, 6))
    plt.plot(k_values, inertia_values, marker="o", linestyle='-', color='r')
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Inertia")
    plt.title("Inertia vs. Number of Clusters (Elbow Method)")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()

# Validación de Silueta
def silhouette_validation(k, x_data):
    k_values = np.arange(2, k)
    silhouette_avg_values = []

    for k in k_values:
        kmeans = KMeans(n_clusters=k, n_init=10, max_iter=300)
        kmeans.fit(x_data)

        sample_silhouette_values = silhouette_samples(x_data, kmeans.labels_)
        silhouette_avg = silhouette_score(x_data, kmeans.labels_)
        silhouette_avg_values.append(silhouette_avg)

    plt.figure(figsize=(8, 6))
    plt.plot(k_values, silhouette_avg_values, marker="o", linestyle='-', color='b')
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Score vs. Number of Clusters")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()

# Realizar validaciones
inertia_validation(10, x_data)
silhouette_validation(10, x_data)

import numpy as np
import skfuzzy as fuzz
import matplotlib.pyplot as plt
import pandas as pd

# Cargar la base de datos del vino
wine = pd.read_csv("winequality-red.csv", sep=";")
df = pd.DataFrame(wine, columns=wine.columns)
x_data = np.array(df[["residual sugar", "alcohol"]])

# Configurar parámetros del algoritmo FCM
num_clusters = 2
max_iterations = 500
m = 2.0  # Exponente de pertenencia, típicamente >= 1.0

# Aplicar FCM
cntr, u, _, _, _, _, _ = fuzz.cluster.cmeans(
    x_data.T, num_clusters, m, error=0.005, maxiter=max_iterations, init=None
)

# Calcular la partición
cluster_membership = np.argmax(u, axis=0)

# Visualización de los centros de los clústeres y sus puntos
plt.figure(figsize=(8, 6))
for j in range(num_clusters):
    cluster_values = x_data[cluster_membership == j]
    plt.scatter(cluster_values[:, 0], cluster_values[:, 1], label=f'Cluster {j+1}')

# Visualización de los centros de los clústeres
for cluster_center in cntr:
    plt.scatter(cluster_center[0], cluster_center[1], marker='*', s=200, c='black')

plt.title('Fuzzy C-Means Clustering (Wine Dataset)')
plt.xlabel('Residual Sugar')
plt.ylabel('Alcohol')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# Mostrar la partición como mapa de calor
plt.figure(figsize=(8, 6))
plt.imshow(u, cmap='viridis', aspect='auto')
plt.colorbar(label='Pertenencia')
plt.title('Matriz de Pertenencia a Clusters')
plt.xlabel('Clusters')
plt.ylabel('Puntos de Datos')
plt.show()



# Gráfica de la entropía por punto
def calculate_entropy(u):
    u_normalized = u / u.sum(axis=0, keepdims=1)
    entropy_per_point = -np.sum(u_normalized * np.log(u_normalized), axis=0)
    mean_entropy = np.mean(entropy_per_point)
    return entropy_per_point, mean_entropy

entropy_per_point, mean_entropy = calculate_entropy(u)

plt.figure(figsize=(8, 6))
plt.hist(entropy_per_point, bins=20, edgecolor='black')
plt.title('Distribución de Entropía de los Puntos de Datos')
plt.xlabel('Entropía por Punto')
plt.ylabel('Frecuencia')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# Mostrar información sobre la entropía
print(f"Pertenencia a los clusters:\n{u}")
print(f"Pertenencia máxima por punto:\n{cluster_membership}")
print(f"Entropía por punto:\n{entropy_per_point}")
print(f"Entropía media del conjunto de datos: {mean_entropy}")

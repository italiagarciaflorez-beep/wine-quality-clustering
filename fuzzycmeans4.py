import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
import pandas as pd

wine = pd.read_csv("C:/Users/USUARIO/Desktop/XXX/SISTEMAS_INTELIGENTES/REDES/winequality-white.csv", sep=";")
df = pd.DataFrame(wine, columns=wine.columns)
data = np.array(df[["residual sugar", "alcohol"]])
obj=np.array(df[["quality"]])

print(obj)
# Crear datos de ejemplo (en este caso, 2D)
#np.random.seed(0)
#data = np.random.rand(100, 2)

# Función para inicializar los centroides de manera aleatoria
def initialize_centroids(data, num_clusters):
    # Selecciona aleatoriamente 'num_clusters' puntos como centroides iniciales
    centroids = data[np.random.choice(data.shape[0], num_clusters, replace=False)]
    return centroids

# Función para inicializar la matriz de pertenencia de manera aleatoria
def initialize_membership(data, num_clusters):
    membership = np.random.rand(data.shape[0], num_clusters)
    membership = membership / np.sum(membership, axis=1)[:, None]  # Normaliza para sumar 1 por fila
    return membership

# Función para actualizar los centroides
def update_centroids(data, membership, m):
    membership_m = membership ** m
    centroids = np.dot(membership_m.T, data) / np.sum(membership_m, axis=0)[:, None]
    return centroids

# Función para actualizar la matriz de pertenencia
def update_membership(data, centroids, m):
    distances = np.linalg.norm(data[:, None] - centroids, axis=2)
    membership = 1 / distances ** (2 / (m - 1))
    membership = membership / np.sum(membership, axis=1)[:, None]  # Normaliza para sumar 1 por fila
    return membership


def fuzzy_c_means(data, num_clusters, m, max_iterations=100, error=1e-6):
    centroids = initialize_centroids(data, num_clusters)
    membership = initialize_membership(data, num_clusters)

    for _ in range(max_iterations):
        prev_centroids = centroids.copy()

        centroids = update_centroids(data, membership, m)
        membership = update_membership(data, centroids, m)

        if np.linalg.norm(centroids - prev_centroids) < error:
            break

    return centroids, membership


# Parámetros del algoritmo FCM
num_clusters = 2
max_iterations = 500
m = 2.0  # Exponente de pertenencia, típicamente >= 1.0

# Aplicar FCM
centroids, membership = fuzzy_c_means(data, num_clusters, m, max_iterations)

# Obtener la pertenencia máxima por punto
#cluster_membership = np.argmax(membership, axis=0)

print("lo hice")

# Calcular la partición
cluster_membership = np.argmax(membership, axis=0)

# Calcular la entropía
#from sklearn.metrics import entropy
# Función para calcular la entropía
def entropy_calculation(u):
    u_normalized = u / u.sum(axis=0, keepdims=1)
    entropy_per_point = -np.sum(u_normalized * np.log(u_normalized), axis=0)
    mean_entropy = np.mean(entropy_per_point)
    return entropy_per_point, mean_entropy

# Calcular la entropía
entropy_per_point, mean_entropy = entropy_calculation(membership)

#print(f"Pertenencia a los clusters:\n{membership}")
print(f"Pertenencia máxima por punto:\n{cluster_membership}")
print(f"Entropía por punto:\n{entropy_per_point}")
print(f"Entropía media del conjunto de datos: {mean_entropy}")



# Graficar los datos y los clústeres
plt.figure(figsize=(8, 6))
# Graficar los puntos de datos
#for j in range(num_clusters):
    #plt.scatter(data[cluster_membership == j, 0], data[cluster_membership == j, 1], label=f'Cluster {j+1}')
# Graficar los puntos de datos
plt.scatter(data[:, 0], data[:, 1], s=50, label='Datos')

# Graficar los centroides
plt.scatter(centroids[:, 0], centroids[:, 1], marker='*', s=200, c='red', label='Centroides')
#sns.scatterplot(df,x='residual sugar', y='alcohol', hue=obj)


plt.title(f'Fuzzy C-Means Clustering - {num_clusters} Clústeres')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()
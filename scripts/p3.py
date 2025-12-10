# %% [Ejercicio 3]
# # K-Means Housing


# %% 
# Importar librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# %% 
df = pd.read_csv("../datasets/housing.csv") # Cargar dataset
df.head() # Leer el dataset


# %%
df = df.dropna() # Limpieza: eliminar filas con valores faltantes


# %%
X = df[["housing_median_age", "total_rooms", "total_bedrooms",
        "population", "households", "median_income", "median_house_value"]] # Selección de variables numéricas para clustering
# Escalado de variables
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# %% 
# Método del codo para determinar k óptimo
inertia = []
K_range = range(1, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(K_range, inertia, marker="o")
plt.xlabel("Número de clusters (k)")
plt.ylabel("Inertia")
plt.title("Método del codo para determinar k óptimo")
plt.show()


# %% 
# Método del Silhouette para validar k
silhouette_scores = []
K_range_sil = range(2, 11)
for k in K_range_sil:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    silhouette_scores.append(score)
plt.figure(figsize=(8,5))
plt.plot(K_range_sil, silhouette_scores, marker="o", color="green")
plt.xlabel("Número de clusters (k)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score para distintos k")
plt.show()


# %%
# Entrenamiento final con k óptimo (por ejemplo k=4)
k_opt = 4
kmeans_final = KMeans(n_clusters=k_opt, random_state=42, n_init=10)
labels_final = kmeans_final.fit_predict(X_scaled)
# Guardamos los clusters en el dataframe
df["Cluster"] = labels_final


# %%
# Visualización 2D de clusters usando dos variables importantes
plt.figure(figsize=(10,6))
sns.scatterplot(
    x="median_income", 
    y="median_house_value", 
    hue="Cluster", 
    data=df, 
    palette="Set1"
)
plt.title("Clusters de viviendas según ingreso y valor de la casa")
plt.xlabel("Median Income")
plt.ylabel("Median House Value")
plt.show()


# %%
# Interpretación básica de clusters
cluster_summary = df.groupby("Cluster")[["housing_median_age", "total_rooms", 
                                        "total_bedrooms", "population", 
                                        "households", "median_income", 
                                        "median_house_value"]].mean()
print(cluster_summary)

# %%

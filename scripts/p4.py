# %% [Ejercicio 4]
# # Reducción de dimensionalidad con PCA sobre el dataset de vinos


# %% 
# Importar librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# %% 
df = pd.read_csv("../datasets/load_wine.csv") # Cargar dataset
df.head() # Leer el dataset


# %%
# Selección de características numéricas
X = df.drop(columns=["class"], errors="ignore")  # Si existe columna de clase, se elimina
# Escalado de los datos
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# %%
# Aplicar PCA sin reducir componentes (para analizar varianza explicada)
pca = PCA()
pca.fit(X_scaled)
var_exp = pca.explained_variance_ratio_
cum_var_exp = np.cumsum(var_exp)


# %%
# Gráfica de varianza explicada
plt.figure(figsize=(8,5))
plt.bar(range(1,len(var_exp)+1), var_exp, alpha=0.5, align='center', label='Individual')
plt.step(range(1,len(cum_var_exp)+1), cum_var_exp, where='mid', label='Acumulada')
plt.xlabel('Componente Principal')
plt.ylabel('Varianza Explicada')
plt.title('Varianza explicada por cada componente')
plt.legend()
plt.show()


# %%
# Selección de número de componentes: elegimos n_components=2 para visualización 2D
pca_final = PCA(n_components=2)
X_pca = pca_final.fit_transform(X_scaled)


# %%
# Crear DataFrame con las dos primeras componentes
df_pca = pd.DataFrame(X_pca, columns=['PC1','PC2'])


# %%
# Gráfica de dispersión de los dos primeros componentes
plt.figure(figsize=(8,6))
sns.scatterplot(x='PC1', y='PC2', data=df_pca)
plt.title("Proyección PCA (2 componentes)")
plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.show()


# %%
# Interpretación: varianza acumulada de las dos primeras componentes
print("Varianza explicada por PC1 y PC2:", np.sum(pca_final.explained_variance_ratio_))

# %%

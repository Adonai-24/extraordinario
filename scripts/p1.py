# %% [Ejercicio 1]
# # Modelo de Regresión para predicción de Shares


# %%
# Importar las librerias correspondientes
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# %%
df = pd.read_csv("../datasets/articulos_ml.csv") # Cargar el CSV
df.head() # Mostrar datos


# %%
df = df.fillna(0) # Limpieza
X = df[["Word count", "# of Links", "# of comments", "# Images video", "Elapsed days"]] # Selección de características
y = df["# Shares"]


# %%
# Gráfica de dispersión para ver comportamiento
plt.figure(figsize=(10,5))
plt.scatter(df["Word count"], y, color="blue")
plt.xlabel("Word count")
plt.ylabel("Shares")
plt.title("Dispersión Word Count vs Shares")
plt.show()


# %%
# Correlación
plt.figure(figsize=(8,5))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, cmap="viridis")
plt.title("Mapa de correlaciones")
plt.show()


# %%
# División Train/Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)


# %%
# Entrenamiento de Regresión Lineal
lin_model = LinearRegression()
lin_model.fit(X_train, y_train)
y_pred_lin = lin_model.predict(X_test) # Predicción
# Métricas
print("Regresión Lineal:")
print("MAE:", mean_absolute_error(y_test, y_pred_lin))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_lin)))
print("R2:", r2_score(y_test, y_pred_lin))


# %%
# Ridge Regression + GridSearch
params = {"alpha": [0.01, 0.1, 1, 10, 50, 100]}
ridge = Ridge()
grid = GridSearchCV(ridge, params, cv=3, scoring="neg_mean_squared_error")
grid.fit(X_train, y_train)
ridge_best = grid.best_estimator_
print("Mejor Ridge o:", grid.best_params_)


# %%
# Evaluación de Ridge
y_pred_ridge = ridge_best.predict(X_test)
print("RIDGE REGRESSION:")
print("MAE:", mean_absolute_error(y_test, y_pred_ridge))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred_ridge)))
print("R2:", r2_score(y_test, y_pred_ridge))


# %%
# Gráfica comparativa Real vs Predicho
plt.figure(figsize=(10,5))
plt.plot(y_test.values, label="Valores reales", marker="o")
plt.plot(y_pred_ridge, label="Predicción Ridge", marker="x")
plt.legend()
plt.title("Comparación Real vs Predicho (Ridge)")
plt.xlabel("Muestras")
plt.ylabel("Shares")
plt.show()

# %%

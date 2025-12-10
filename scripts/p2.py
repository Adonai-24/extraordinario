# %% [Ejercicio 2]
# # Clasificación de usuarios Win / Mac / Linux


# %%
# Importar librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle


# %% 
df = pd.read_csv("../datasets/usuarios_win_mac_lin.csv") # Cargar el CSV
df.head()


# %%
# Exploración inicial
plt.figure(figsize=(8,5))
sns.scatterplot(data=df, x="duracion", y="valor", hue="clase", palette="deep")
plt.title("Dispersión duración vs valor por clase")
plt.show()
# Correlación
plt.figure(figsize=(7,5))
sns.heatmap(df.corr(), annot=True, cmap="magma")
plt.title("Mapa de calor de correlaciones")
plt.show()


# %%
# Separación de características y etiqueta
X = df[["duracion", "paginas", "acciones", "valor"]]
y = df["clase"]
# División Train/Test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# %%
# Escalado de datos
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# %%
# Modelo base de Regresión Logística
log_reg = LogisticRegression(max_iter=500)
log_reg.fit(X_train_scaled, y_train)
y_pred_base = log_reg.predict(X_test_scaled)
print("Accuracy (modelo base):", accuracy_score(y_test, y_pred_base))


# %%
# Optimización con GridSearchCV
params = {
    "C": [0.01, 0.1, 1, 10, 50],
}
grid = GridSearchCV(
    LogisticRegression(max_iter=500),
    params,
    cv=3,
    scoring="accuracy"
)
grid.fit(X_train_scaled, y_train)
best_model = grid.best_estimator_
print("Mejores parámetros:", grid.best_params_)


# %%
# Evaluación del modelo optimizado
y_pred = best_model.predict(X_test_scaled)
print("\nAccuracy Optimizado:", accuracy_score(y_test, y_pred))
print("\nReporte de Clasificación:")
print(classification_report(y_test, y_pred))
# Matriz de confusión
plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap="Blues", fmt="d")
plt.title("Matriz de confusión - Modelo Logístico")
plt.xlabel("Predicho")
plt.ylabel("Real")
plt.show()

# %%

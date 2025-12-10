# Evaluación Extraordinaria - Análisis Supervisado y No Supervisado

Este repositorio contiene 4 ejercicios de análisis de datos usando Python, VSCode con extensión de Jupyter Notebook y bibliotecas como `pandas`, `scikit-learn`, `matplotlib` y `seaborn`.  
Cada ejercicio corresponde a un conjunto de datos diferente y aplica un tipo de análisis distinto:
1. **Regresión Lineal y Ridge** sobre artículos para predecir el número de shares.
2. **Clasificación con Regresión Logística** para usuarios de Win/Mac/Linux.
3. **Agrupamiento con K-Means** sobre dataset de viviendas (`housing.csv`).
4. **Reducción de dimensionalidad con PCA** sobre dataset de vinos (`load_wine.csv`).

---

## **Herramientas y Dependencias utilizadas**

- **Lenguaje:** Python 3.x
- **Entorno:** VSCode con extensión de Jupyter Notebook
- **Librerías principales:**
  - `pandas` → manejo y limpieza de datos
  - `numpy` → cálculos numéricos
  - `matplotlib` y `seaborn` → visualización de datos
  - `scikit-learn` → modelos de regresión, clasificación, clustering, PCA, escalado y métricas
  - `pickle` → serialización de modelos
- **Gestión de entornos:** `venv` o `conda` recomendado

---

## **Estructura del repositorio**

extraordinario/
├─ datasets/
│ ├─ articulos_ml.csv
│ ├─ housing.csv
│ ├─ load_wine.csv
│ └─ usuarios_win_mac_lin.csv
├─ notebooks/
│ ├─ p1.ipynb
│ ├─ p2.ipynb
│ ├─ p3.ipynb
│ └─ p4.ipynb
├─ scripts/
│ ├─ p1.py
│ ├─ p2.py
│ ├─ p3.py
│ └─ p4.py
├─ .gitignore
└─ README.md

---

## **Ejercicio 1 – `articulos_ml.csv`**

- **Objetivo:** Predecir el número de compartidos (**# Shares**) de artículos utilizando características como: 
    - Word count
    - Número de enlaces
    - Número de comentarios
    - Imágenes/video
    - Días transcurridos desde su publicación
- **Algoritmo elegido:** **Regresión Ridge** (con comparación frente a Regresión Lineal).
- **Justificación:**
  - La variable objetivo es continua, por lo que se trata de un problema de **regresión supervisada**.
  - El dataset es pequeño y puede presentar colinealidad entre variables, lo que favorece el uso de un modelo con regularización.
  - Ridge incorpora penalización L2, reduce sobreajuste y mejora la estabilidad de los coeficientes.
  - Permite optimizar el hiperparámetro `alpha` mediante validación cruzada.
- **Diseño del modelo:**
  - **Carga y limpieza de datos:**
    - Relleno de valores faltantes.
    - Selección de las variables numéricas relevantes.
  - **Exploración de datos:**
    - Gráfica de dispersión Word count vs Shares.
    - Mapa de calor de correlaciones entre características.
  - **Preparación del dataset:** División en entrenamiento y prueba (70% / 30%).
  - **Entrenamiento inicial:** Modelo base con Regresión Lineal para comparación.
  - **Optimización y modelo principal:**
    - GridSearchCV para buscar el mejor `alpha` dentro del conjunto: `[0.01, 0.1, 1, 10, 50, 100]`.
    - Entrenamiento del modelo Ridge con los mejores parámetros.
  - **Evaluación final:**
    - Métricas utilizadas: MAE, RMSE y R².
    - Gráfica comparativa entre valores reales y predichos.
- **Resultados y métricas:**
  - El modelo Ridge optimizado obtiene mejor RMSE y R² que la Regresión Lineal.
  - La regularización mejora la generalización y reduce el error, manteniendo interpretabilidad.
- **Gráficas:**
  - **Dispersión Word count vs Shares:** muestra la distribución general del comportamiento de los artículos.
  - **Mapa de calor de correlación:** permite identificar relaciones entre las variables predictoras.
  - **Comparativa valores reales vs predichos:** evalúa visualmente qué tan bien se ajusta el modelo.

---

## **Ejercicio 2 – `usuarios_win_mac_lin.csv`**

- **Objetivo:** Clasificar usuarios en una de tres categorías (Windows, Mac o Linux) con base en su comportamiento medido por duración, páginas visitadas, acciones realizadas y valor total.
- **Algoritmo elegido:** **Regresión Logística Multiclase** (One-vs-Rest).  
  **Nota:** *(En este dataset también puede usarse Árbol de Decisión, pero se eligió Regresión Logística por su interpretabilidad y desempeño en datasets pequeños.)*
- **Justificación:**
  - La variable objetivo es categórica → problema de **clasificación supervisada**.
  - La regresión logística permite:
    - Modelar probabilidades por clase,
    - Obtener coeficientes interpretables,
    - Manejar clasificación multiclase con buena estabilidad.
  - Es menos propensa al sobreajuste que un árbol cuando los datos son muy pocos, como en este caso.
- **Diseño del modelo:**
  - **Carga y limpieza de datos:**
    - Lectura del CSV.
    - Verificación y conversión de tipos.
  - **Exploración de datos:**
    - Gráfica de dispersión a color por clase.
    - Mapa de calor de correlaciones.
  - **Preparación de datos:**
    - Divisón Train/Test (80% / 20% por ser dataset pequeño).
    - Normalización con StandardScaler.
  - **Entrenamiento inicial:**
    - Regresión logística con parámetros base.
  - **Optimización del modelo:**
    - GridSearchCV para explorar hiperparámetros:
      - C = [0.01, 0.1, 1, 10, 50]
      - penalty = ["l2"]
    - Selección del mejor modelo por accuracy.
  - **Evaluación final:**
    - Accuracy del modelo.
    - Matriz de confusión.
    - Reporte de clasificación (precision, recall, f1-score).
- **Gráficas:**
  - **Dispersión duración vs valor por clase:** muestra cómo los usuarios se agrupan según su comportamiento.
  - **Mapa de calor:** evidencia correlaciones entre características.
  - **Matriz de confusión:** permite visualizar aciertos por clase.
- **Interpretación:**
  - El modelo logra diferenciar usuarios con base en patrones simples (duración y valor son los indicadores más relevantes).
  - La regresión logística asigna probabilidades a cada clase, permitiendo interpretar qué variables influyen más.

---

## **Ejercicio 3 – `housing.csv`**

- **Objetivo:** Agrupar viviendas según características como edad de la vivienda, número de habitaciones, población, ingresos y valor medio de la casa, utilizando K-Means.
- **Algoritmo elegido:** **K-Means**
- **Justificación:**
  - K-Means es eficiente para encontrar grupos en datos sin etiquetas.
  - Permite segmentar viviendas según similitud en múltiples características continuas.
  - Facilita la interpretación de patrones geográficos y económicos dentro del conjunto de datos.
- **Diseño del modelo:**
  - **Carga y limpieza de datos:**
    - Eliminación de filas con valores faltantes.
  - **Selección de variables:** se eligieron variables numéricas relevantes (housing_median_age, total_rooms, total_bedrooms, population, households, median_income, median_house_value).
  - Escalado de variables con *StandardScaler* para igualar la influencia de cada característica.
  - **Determinación del número óptimo de clusters:**
    - Método del codo: analiza la inercia para distintos valores de k.
    - Silhouette Score: evalúa la separación entre clusters.
  - Entrenamiento del modelo K-Means con el valor óptimo de k.
  - Asignación de clusters a cada vivienda en el dataset.
  - **Optimización del modelo:**
    - Selección de k óptimo combinando método del codo y Silhouette Score.
    - Ajuste de n_init y random_state para estabilidad del modelo.
- **Gráficas e interpretación de resultados:**
  - **Scatterplot de *median_income* vs *median_house_value* coloreado por cluster:** permite identificar agrupamientos de viviendas según ingresos y valor.
  - Resumen estadístico de clusters (mean por cluster) para interpretar diferencias en características como población, número de habitaciones y edad de las casas.

---

## **Ejercicio 4 – `load_wine.csv`**

- **Objetivo:** Reducir la dimensionalidad del conjunto de datos de vinos manteniendo la mayor varianza posible y facilitar la visualización de patrones entre las muestras.
- **Algoritmo elegido:** **PCA (Análisis de Componentes Principales)**
- **Justificación:**
  - PCA permite reducir el número de variables manteniendo la mayor parte de la información (varianza) del dataset.
  - Facilita la visualización en 2D o 3D para identificar patrones o agrupamientos entre los vinos.
  - Ayuda a eliminar redundancias en variables altamente correlacionadas y a preparar datos para otros modelos.
- **Diseño del modelo:**
  - **Carga y limpieza de datos:** lectura del CSV y verificación de valores faltantes.
  - **Selección de variables:** se seleccionaron únicamente las variables numéricas del dataset.
  - **Escalado de datos:** uso de *StandardScaler* para normalizar los rangos de cada variable.
  - **Aplicación de PCA:**
    - PCA sin reducción para calcular la varianza explicada por cada componente.
    - Visualización de varianza individual y acumulada para decidir cuántos componentes retener.
    - Reducción final a 2 componentes principales para visualización 2D, manteniendo la mayor varianza posible.
- **Optimización y justificación de la reducción:**
  - Elección de 2 componentes principales porque explican la mayor parte de la varianza y permiten una visualización clara.
  - Se verifica la proporción de varianza acumulada para asegurar que la información relevante se conserva.
- **Gráficas e interpretación de resultados:**
  - **Gráfica de varianza explicada individual y acumulada:** muestra qué porcentaje de la varianza total captura cada componente.
  - **Scatterplot de las dos primeras componentes principales:** permite identificar patrones, posibles agrupamientos o separaciones entre vinos.

---

## **Notas finales**

- Todos los notebooks incluyen celdas Markdown con justificación de cada paso.
- Se incluyen scripts `.py` para ejecución directa de cada ejercicio.
- Los notebooks están en la carpeta `notebooks/`.
- Cada ejercicio contiene gráficas, métricas y explicaciones detalladas para interpretar los resultados.
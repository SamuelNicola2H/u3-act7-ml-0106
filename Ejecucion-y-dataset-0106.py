
# =====================================================
# EJEMPLO 44: Predicción de TIEMPO DE EJECUCIÓN y TAMAÑO DEL DATASET
# Aprendizaje Supervisado - Regresión Lineal
# Samuel Xavier Nicola NC 0106
# =====================================================

# 1. IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2. CREAR LOS DATOS (simulamos 20 datasets)

np.random.seed(42)

# Tamaño del dataset en MB
tamanos = np.random.uniform(10, 500, 20)

# Tiempo de ejecución en segundos
tiempos = 2 + 0.08 * tamanos + np.random.normal(0, 3, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Tamaño_dataset_MB': tamanos,
    'Tiempo_ejecucion_seg': tiempos
})

print("Primeros 5 datos:")
print(datos.head())

# 3. SEPARAR EN ENTRENAMIENTO Y PRUEBA

X = datos[['Tamaño_dataset_MB']]
y = datos['Tiempo_ejecucion_seg']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. ENTRENAR EL MODELO

modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5. HACER PREDICCIONES

predicciones = modelo.predict(X_test)

# 6. EVALUAR EL MODELO

mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\nError cuadrático medio (MSE): {mse:.2f}")
print(f"R²: {r2:.3f}")

print(f"Fórmula aprendida: Tiempo = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Tamaño")

# 7. PREDECIR UN CASO NUEVO

nuevo_tamano = pd.DataFrame({
    'Tamaño_dataset_MB': [300]
})

tiempo_predicho = modelo.predict(nuevo_tamano)

print(f"\nPara un dataset de 300 MB,")
print(f"el tiempo de ejecución predicho es: {tiempo_predicho[0]:.2f} segundos")

# 8. VISUALIZAR RESULTADOS

plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento
sns.scatterplot(
    x=X_train['Tamaño_dataset_MB'],
    y=y_train,
    color='blue',
    s=80,
    label='Entrenamiento'
)

# Puntos de prueba
sns.scatterplot(
    x=X_test['Tamaño_dataset_MB'],
    y=y_test,
    color='red',
    s=80,
    marker='X',
    label='Prueba'
)

# Línea de regresión
x_linea = pd.DataFrame({
    'Tamaño_dataset_MB': np.linspace(10, 500, 100)
})

y_linea = modelo.predict(x_linea)

plt.plot(
    x_linea['Tamaño_dataset_MB'],
    y_linea,
    color='green',
    linewidth=2,
    label='Línea del modelo'
)

# Nueva predicción
plt.scatter(
    300,
    tiempo_predicho[0],
    color='orange',
    s=150,
    marker='*',
    label='Nueva predicción'
)

plt.title('Predicción del Tiempo de Ejecución según el Tamaño del Dataset 0106')
plt.xlabel('Tamaño del dataset (MB)')
plt.ylabel('Tiempo de ejecución (segundos)')
plt.legend()
plt.tight_layout()
plt.show()

print("Samuel Xavier Nicola NC 0106")
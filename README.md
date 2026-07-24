# Regresión desde cero

Implementación de regresión lineal y logística **usando solo NumPy** —sin
`scikit-learn` para el modelo— para mostrar qué hace el gradiente
descendente por dentro. Cada implementación se valida comparando sus
resultados contra `scikit-learn` sobre los mismos datos.

Este proyecto corresponde a los cursos **Programación 101** y **Matemática
para Machine Learning** (Ciclo 1, Maestría en Data Science e IA).

## Por qué este proyecto

Cualquiera puede escribir `LinearRegression().fit(X, y)`. Este proyecto
demuestra el paso siguiente: entender qué optimiza esa línea, cómo se
deriva el gradiente, y por qué converge. Es la base matemática sobre la
que se apoya todo lo demás en la maestría (deep learning incluido).

## Estructura del proyectp

```
regresion-desde-cero/
├── src/
│   ├── linear_regression.py     # regresión lineal + gradiente descendente
│   ├── logistic_regression.py   # regresión logística + entropía cruzada
│   └── compare.py               # compara ambas contra scikit-learn
├── plots/                       # gráficos generados por compare.py
└── requirements.txt
```

## La matemática

**Regresión lineal.** El modelo predice `y = Xw + b` minimizando el error
cuadrático medio:

```
J(w, b) = (1/n) Σ (ŷᵢ − yᵢ)²
∂J/∂w  = (2/n) Xᵀ(ŷ − y)
∂J/∂b  = (2/n) Σ(ŷ − y)
```

**Regresión logística.** El modelo predice una probabilidad
`p = sigmoid(Xw + b)` minimizando la entropía cruzada:

```
J(w, b) = −(1/n) Σ [ yᵢ log(pᵢ) + (1−yᵢ) log(1−pᵢ) ]
```

Lo interesante: el gradiente tiene **la misma forma** que en regresión
lineal (`Xᵀ(p − y)`); lo único que cambia es la función de activación
(identidad vs. sigmoide). Verlo escrito así, y no solo en una diapositiva,
es el objetivo del proyecto.

## Resultados

Entrenado y evaluado sobre datos sintéticos (`sklearn.datasets`), con
`train_test_split` 75/25 y features estandarizadas.

**Regresión lineal** (400 muestras, 1 feature, ruido gaussiano):

| Modelo        | MSE    | R²     |
|---------------|--------|--------|
| Desde cero    | 197.24 | 0.8693 |
| scikit-learn  | 197.24 | 0.8693 |

**Regresión logística** (500 muestras, 2 features, clases separables):

| Modelo        | Accuracy | Log loss |
|---------------|----------|----------|
| Desde cero    | 0.9120   | 0.1886   |
| scikit-learn  | 0.9120   | 0.1870   |

La diferencia mínima en log loss se debe a que scikit-learn usa
regularización L2 por defecto; sin ella, ambas implementaciones
convergen al mismo óptimo.

![Ajuste de regresión](plots/regresion_ajuste.png)
![Frontera de decisión](plots/clasificacion_frontera.png)

## Cómo correrlo

```bash
pip install -r requirements.txt
cd src
python compare.py
```

Esto imprime las métricas en consola y regenera los 4 gráficos en `plots/`.

## Próximos pasos

- Agregar regularización L2/L1 a ambas implementaciones y comparar el
  efecto sobre el overfitting.
- Extender a regresión polinomial y multiclase (softmax).
- Perfilar el tiempo de entrenamiento vs. `scikit-learn` a distintas
  escalas de `n_samples`.

---
Parte de mi [portfolio de proyectos](../portfolio.html) — Maestría en
Data Science e IA, Ciclo 1.

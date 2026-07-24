"""
Compara las implementaciones "desde cero" contra scikit-learn,
en un problema de regresión y uno de clasificación.

Genera:
    plots/regresion_convergencia.png
    plots/regresion_ajuste.png
    plots/clasificacion_convergencia.png
    plots/clasificacion_frontera.png

Y un resumen en consola con las métricas de ambos lados.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, log_loss

from linear_regression import LinearRegressionScratch
from logistic_regression import LogisticRegressionScratch

RANDOM_STATE = 42
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white"})


def run_regression():
    X, y = make_regression(n_samples=400, n_features=1, noise=15, random_state=RANDOM_STATE)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE)

    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    scratch = LinearRegressionScratch(learning_rate=0.1, n_iterations=500).fit(X_train_s, y_train)
    sk = LinearRegression().fit(X_train_s, y_train)

    y_pred_scratch = scratch.predict(X_test_s)
    y_pred_sk = sk.predict(X_test_s)

    print("\n=== Regresión Lineal ===")
    print(f"{'Modelo':<20}{'MSE':>12}{'R2':>12}")
    print(f"{'Desde cero':<20}{mean_squared_error(y_test, y_pred_scratch):>12.2f}{r2_score(y_test, y_pred_scratch):>12.4f}")
    print(f"{'scikit-learn':<20}{mean_squared_error(y_test, y_pred_sk):>12.2f}{r2_score(y_test, y_pred_sk):>12.4f}")

    # Gráfico 1: convergencia del costo
    plt.figure(figsize=(6, 4))
    plt.plot(scratch.cost_history, color="#2A9D8F")
    plt.xlabel("Iteración")
    plt.ylabel("MSE")
    plt.title("Convergencia del gradiente descendente (regresión)")
    plt.tight_layout()
    plt.savefig("../plots/regresion_convergencia.png", dpi=140)
    plt.close()

    # Gráfico 2: ajuste del modelo vs datos reales
    order = np.argsort(X_test_s[:, 0])
    plt.figure(figsize=(6, 4))
    plt.scatter(X_test_s, y_test, alpha=0.5, label="datos reales", color="#8A96A3")
    plt.plot(X_test_s[order], y_pred_scratch[order], label="desde cero", color="#2A9D8F", linewidth=2)
    plt.plot(X_test_s[order], y_pred_sk[order], label="scikit-learn", color="#E76F51", linestyle="--", linewidth=2)
    plt.legend()
    plt.title("Ajuste del modelo: desde cero vs scikit-learn")
    plt.tight_layout()
    plt.savefig("../plots/regresion_ajuste.png", dpi=140)
    plt.close()


def run_classification():
    X, y = make_classification(
        n_samples=500, n_features=2, n_redundant=0, n_informative=2,
        n_clusters_per_class=1, class_sep=1.4, random_state=RANDOM_STATE
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE)

    scaler = StandardScaler().fit(X_train)
    X_train_s, X_test_s = scaler.transform(X_train), scaler.transform(X_test)

    scratch = LogisticRegressionScratch(learning_rate=0.5, n_iterations=1000).fit(X_train_s, y_train)
    sk = LogisticRegression().fit(X_train_s, y_train)

    proba_scratch = scratch.predict_proba(X_test_s)
    proba_sk = sk.predict_proba(X_test_s)[:, 1]

    print("\n=== Regresión Logística ===")
    print(f"{'Modelo':<20}{'Accuracy':>12}{'LogLoss':>12}")
    print(f"{'Desde cero':<20}{accuracy_score(y_test, scratch.predict(X_test_s)):>12.4f}{log_loss(y_test, proba_scratch):>12.4f}")
    print(f"{'scikit-learn':<20}{accuracy_score(y_test, sk.predict(X_test_s)):>12.4f}{log_loss(y_test, proba_sk):>12.4f}")

    # Gráfico 3: convergencia del log loss
    plt.figure(figsize=(6, 4))
    plt.plot(scratch.cost_history, color="#2A9D8F")
    plt.xlabel("Iteración")
    plt.ylabel("Log loss")
    plt.title("Convergencia del gradiente descendente (clasificación)")
    plt.tight_layout()
    plt.savefig("../plots/clasificacion_convergencia.png", dpi=140)
    plt.close()

    # Gráfico 4: frontera de decisión (implementación propia)
    xx, yy = np.meshgrid(
        np.linspace(X_train_s[:, 0].min() - 1, X_train_s[:, 0].max() + 1, 300),
        np.linspace(X_train_s[:, 1].min() - 1, X_train_s[:, 1].max() + 1, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    zz = scratch.predict(grid).reshape(xx.shape)

    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, zz, alpha=0.25, cmap="PiYG")
    plt.scatter(X_train_s[:, 0], X_train_s[:, 1], c=y_train, cmap="PiYG", edgecolor="k", s=30)
    plt.title("Frontera de decisión — implementación desde cero")
    plt.xlabel("feature 1 (escalada)")
    plt.ylabel("feature 2 (escalada)")
    plt.tight_layout()
    plt.savefig("../plots/clasificacion_frontera.png", dpi=140)
    plt.close()


if __name__ == "__main__":
    run_regression()
    run_classification()
    print("\nGráficos guardados en /plots")

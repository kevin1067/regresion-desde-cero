"""
Regresión Logística desde cero (solo NumPy).

Modelo: p = sigmoid(Xw + b), clasifica binario con umbral 0.5.
Función de costo: entropía cruzada (log loss)

    J(w, b) = -(1/n) * sum( y*log(p) + (1-y)*log(1-p) )

Gradientes (misma forma que en regresión lineal, cambia solo la
función de activación):
    dJ/dw = (1/n) * X^T (p - y)
    dJ/db = (1/n) * sum(p - y)
"""

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    # clip evita overflow en exp() para valores muy negativos/positivos
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


class LogisticRegressionScratch:
    def __init__(self, learning_rate: float = 0.1, n_iterations: int = 3000, verbose: bool = False):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.verbose = verbose
        self.weights = None
        self.bias = 0.0
        self.cost_history = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionScratch":
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        eps = 1e-12  # evita log(0)

        for i in range(self.n_iterations):
            z = X @ self.weights + self.bias
            p = sigmoid(z)

            cost = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))
            self.cost_history.append(cost)

            error = p - y
            dw = (1 / n_samples) * (X.T @ error)
            db = (1 / n_samples) * np.sum(error)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            if self.verbose and i % (self.n_iterations // 10 or 1) == 0:
                print(f"iter {i:5d} | log loss = {cost:.4f}")

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(X @ self.weights + self.bias)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

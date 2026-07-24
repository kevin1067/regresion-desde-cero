"""
Regresión Lineal desde cero (solo NumPy).

Implementa el modelo y = Xw + b entrenado por gradiente descendente,
minimizando el error cuadrático medio (MSE):

    J(w, b) = (1/n) * sum((y_pred_i - y_i)^2)

Gradientes:
    dJ/dw = (2/n) * X^T (y_pred - y)
    dJ/db = (2/n) * sum(y_pred - y)
"""

import numpy as np


class LinearRegressionScratch:
    def __init__(self, learning_rate: float = 0.05, n_iterations: int = 2000, verbose: bool = False):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.verbose = verbose
        self.weights = None
        self.bias = 0.0
        self.cost_history = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionScratch":
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        for i in range(self.n_iterations):
            y_pred = X @ self.weights + self.bias

            error = y_pred - y
            cost = np.mean(error ** 2)
            self.cost_history.append(cost)

            dw = (2 / n_samples) * (X.T @ error)
            db = (2 / n_samples) * np.sum(error)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            if self.verbose and i % (self.n_iterations // 10 or 1) == 0:
                print(f"iter {i:5d} | MSE = {cost:.4f}")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.weights + self.bias

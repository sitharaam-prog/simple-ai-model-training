import numpy as np

class LinearRegressionModel:
    def __init__(self, learning_rate=0.01, epochs=1000):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.m = 0
        self.b = 0

    def predict(self, X):
        return self.m * X + self.b

    def compute_loss(self, y, y_pred):
        return np.mean((y - y_pred) ** 2)

    def train(self, X, y):
        n = len(X)

        for _ in range(self.epochs):
            y_pred = self.predict(X)

            dm = (-2/n) * np.sum(X * (y - y_pred))
            db = (-2/n) * np.sum(y - y_pred)

            self.m = self.m - self.learning_rate * dm
            self.b = self.b - self.learning_rate * db

    def fit(self, X, y):
        self.train(X, y)
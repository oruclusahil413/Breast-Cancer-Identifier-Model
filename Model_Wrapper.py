import numpy as np
from Cost import sigmoid


class CustomScaler:
    """Wrapper for NumPy Z-score standardization to match scikit-learn API."""
    def __init__(self, mean, std, feature_names):
        self.mean = mean
        self.std = std
        self.feature_names_in_ = np.array(feature_names)

    def transform(self, X):
        X_arr = np.asarray(X)
        return (X_arr - self.mean) / self.std


class CustomLogisticRegression:
    """Wrapper for NumPy Logistic Regression to match scikit-learn API."""
    def __init__(self, weights, bias, threshold=0.5):
        self.weights = weights
        self.bias = bias
        self.threshold = threshold
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        X_arr = np.asarray(X)
        z = np.clip(np.dot(X_arr, self.weights) + self.bias, -500, 500)
        p1 = np.clip(sigmoid(z), 1e-15, 1 - 1e-15)
        p0 = 1.0 - p1
        return np.column_stack((p0, p1))

    def predict(self, X):
        proba = self.predict_proba(X)[:, 1]
        return (proba >= self.threshold).astype(int)

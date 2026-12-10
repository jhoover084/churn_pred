"""Baseline model: predict churn if one feature is above a threshold."""

import numpy as np

FEATURE = "Support Calls"
THRESHOLD = 5


class BaselineModel:
    """Predict 1 (churn) if FEATURE > THRESHOLD, otherwise 0."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return (X[FEATURE] > THRESHOLD).astype(int).to_numpy()

    def predict_proba(self, X):
        p = self.predict(X)
        return np.column_stack([1 - p, p])


def train_baseline_model(X_train, y_train):
    return BaselineModel().fit(X_train, y_train)
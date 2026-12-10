"""Gradient boosting model (best Kaggle submission)."""

from sklearn.ensemble import HistGradientBoostingClassifier


def train_kag_model(X_train, y_train):
    """Train a histogram gradient boosting classifier."""
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    return model.fit(X_train, y_train)
"""Plot ROC curves for all models on one chart."""

import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay


def plot_roc(models, X_val, y_val):
    """Plot all ROC curves (with AUC) on one chart and save it."""
    ax = plt.gca()
    for name, model in models.items():
        RocCurveDisplay.from_predictions(y_val, model.predict_proba(X_val)[:, 1], name=name, ax=ax)
    plt.savefig("results/roc_curve.png")
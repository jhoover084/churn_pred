"""Print the confusion matrix and metrics for a model."""

from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score)


def evaluate(name, model, X_val, y_val):
    """Print the confusion matrix and five metrics for one model."""
    pred = model.predict(X_val)
    print(f"\n{name}")
    print(confusion_matrix(y_val, pred))
    print("Accuracy:", accuracy_score(y_val, pred))
    print("Precision:", precision_score(y_val, pred))
    print("Recall:", recall_score(y_val, pred))
    print("Specificity:", recall_score(y_val, pred, pos_label=0))
    print("F1:", f1_score(y_val, pred))
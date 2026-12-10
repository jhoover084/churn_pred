"""k-NN model: scale the features, then classify by nearest neighbors."""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def train_knn_model(X_train, y_train, k):
    """Train a k-NN model with k neighbors."""
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    return model.fit(X_train, y_train)


def find_best_k(X_train, y_train, X_val, y_val, k_values):
    """Try each k, print its validation accuracy, and return the best k."""
    best_k, best_acc = None, 0
    for k in k_values:
        model = train_knn_model(X_train, y_train, k)
        acc = (model.predict(X_val) == y_val).mean()
        print(f"k={k}: accuracy={acc:.4f}")
        if acc > best_acc:
            best_k, best_acc = k, acc
    return best_k
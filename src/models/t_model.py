"""Decision tree model."""

from sklearn.tree import DecisionTreeClassifier


def train_tree_model(X_train, y_train, max_depth=10):
    """Train a decision tree. max_depth limits how many questions it can ask."""
    model = DecisionTreeClassifier(max_depth=max_depth, random_state=123)
    return model.fit(X_train, y_train)
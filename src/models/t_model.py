"""Decision tree model."""

from sklearn.tree import DecisionTreeClassifier


def train_tree_model(X_train, y_train, max_depth=10):
    """trains the dt model"""
    model = DecisionTreeClassifier(max_depth=max_depth, random_state=123) #creates tree, and just limit the depth
    return model.fit(X_train, y_train) #just train the model
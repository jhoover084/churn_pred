"""Made a dummy model so we can compare the real ones"""

import numpy as np

FEATURE = "Age" #feature compared
THRESHOLD = 50 #threshold we will be looking at


class BaselineModel:
    """predict 1 if feature > threshold if not 0"""

    def fit(self, X, y):
        return self #just returning the model

    def predict(self, X):
        return (X[FEATURE] > THRESHOLD).astype(int).to_numpy() #basically just 1/0

    def predict_proba(self, X):
        p = self.predict(X) #0/1 used as the churn prob
        return np.column_stack([1 - p, p]) #values get put in column 1/0


def train_baseline_model(X_train, y_train):
    return BaselineModel().fit(X_train, y_train) #make the model fit
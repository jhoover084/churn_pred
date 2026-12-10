from sklearn.ensemble import HistGradientBoostingClassifier


def train_kag_model(X_train, y_train):
    #create a gb model, with 300 interations, and a lr of .05
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    return model.fit(X_train, y_train) #trains the model and returns it
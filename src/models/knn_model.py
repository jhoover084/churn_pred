"""KNN model"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer


def train_knn_model(X_train, y_train, k):
    """makes the knn model"""
    #creates pipeline that helps with missing values, scales data, and trains the model.
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    return model.fit(X_train, y_train) #returns the fitted model


def find_best_k(X_train, y_train, X_val, y_val, k_values):
    """finds best k for model"""
    best_k, best_acc = None, 0 #int vars
    #test each K value we put in main
    for k in k_values:
        model = train_knn_model(X_train, y_train, k) #train model using current k
        acc = (model.predict(X_val) == y_val).mean() #make prediction on accuracy
        print(f"k={k}: accuracy={acc:.4f}") #print for current k
        #simple keep best k statement
        if acc > best_acc:
            best_k, best_acc = k, acc
    return best_k #returns best k
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score)


def evaluate(name, model, X_val, y_val):
    """gives eval of all models"""
    pred = model.predict(X_val) #use train model to make predictions on val data
    print(f"\n{name}") #name of the model
    print(confusion_matrix(y_val, pred)) #prints conf matrix
    print("Accuracy:", accuracy_score(y_val, pred)) #prints accuracy
    print("Precision:", precision_score(y_val, pred)) #prints precision score
    print("Recall:", recall_score(y_val, pred)) #prints recall score
    print("Specificity:", recall_score(y_val, pred, pos_label=0)) #prints specificity
    print("F1:", f1_score(y_val, pred)) #prints f1
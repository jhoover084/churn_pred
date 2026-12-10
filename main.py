#importing just funcs and libraries
import random
import pandas as pd
from src.data.load_data import load_dataset
from src.data.preprocess import clean_dataset
from src.data.split_data import split_data
from src.features.build_features import build_features
from src.models.base_model import train_baseline_model
from src.models.knn_model import train_knn_model, find_best_k
from src.models.t_model import train_tree_model
from src.models.eval_model import evaluate
from src.visualization.plot_roc import plot_roc
from src.models.kag_model import train_kag_model

#fixed seed so results are same 
random.seed(123)


def main() -> None:
    print("Loads Dataset")
    train_df = load_dataset("src/data/raw/train.csv") #loading training data
    test_df = load_dataset("src/data/raw/test.csv") #loading test data
    
    print("Cleans Data")
    train_df = clean_dataset(train_df) #cleans data
    test_df = clean_dataset(test_df) #cleans data

    print("Building Features")
    X = build_features(train_df) #basically turns training into models features
    y = train_df["Churn"] #makes the target column
    X_test = build_features(test_df, columns=X.columns) #builds test features with same columns
    
    X.to_csv("src/data/processed/train.csv", index=False) #saves training features
    X_test.to_csv("src/data/processed/test.csv", index=False) #saves test features
    
    #just making sure everything looks fine before we continue
    print("X shape:", X.shape)
    print("X_test shape:", X_test.shape)
    print(X.columns.tolist())

    print("Splitting")
    X_train, X_val, y_train, y_val = split_data(X, y) #70 train, 30 val
    print("Train:", X_train.shape, "Validation:", X_val.shape) #looking at the size of each

    print("Training Baseline")
    baseline = train_baseline_model(X_train, y_train) #creates the baseline model
    baseline_pred = baseline.predict(X_val) #predicts the churn
    print("Baseline validation accuracy:", (baseline_pred == y_val).mean()) #est accuracy
    
    print("Training K-NN")
    best_k = find_best_k(X_train, y_train, X_val, y_val, [1, 5, 11, 21, 51]) #this model is going to try all of these k values
    knn = train_knn_model(X_train, y_train, best_k) #train with the best k we found statement above
    knn_pred = knn.predict(X_val) #predicts churn
    #prints findings
    print("Best k:", best_k)
    print("k-NN validation accuracy:", (knn_pred == y_val).mean())
    
    print("Training Decision Tree")
    tree = train_tree_model(X_train, y_train) #trains models
    tree_pred = tree.predict(X_val) #predicts churn
    #print findings
    print("Tree validation accuracy:", (tree_pred == y_val).mean())
    
    print("Training Kag Model")
    kag = train_kag_model(X_train, y_train) #trains models

    print("Eval Models")
    models = {"Baseline": baseline, "k-NN": knn, "Decision Tree": tree, "gb": kag} #gets all the models by name
    for name, model in models.items(): # goes through each individual model
        evaluate(name, model, X_val, y_val) #prints conf matrix and other metrics
    plot_roc(models, X_val, y_val) #graphs each model on ROC curve

    print("Creating Kag Sub")
    final_model = train_kag_model(X, y) #retrains model
    submission = pd.DataFrame({"CustomerID": test_df["CustomerID"], #gets customer IDS
                               "Churn": final_model.predict_proba(X_test)[:, 1]}) #predict the customer who churn
    submission.to_csv("results/BESTsubmission.csv", index=False) #saves the kag sub as a .csv file



if __name__ == "__main__":
    main()
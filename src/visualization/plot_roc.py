import matplotlib.pyplot as plt
from sklearn.metrics import RocCurveDisplay


def plot_roc(models, X_val, y_val):
    """make the ROC curve for all models"""
    
    #get plot so all models are on same
    ax = plt.gca()
    #loop through each model
    for name, model in models.items():
        RocCurveDisplay.from_predictions(y_val, model.predict_proba(X_val)[:, 1], name=name, ax=ax) #get predict prob for each model and plot
    plt.savefig("results/roc_curve.png")#saves the plot
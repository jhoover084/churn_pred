import pandas as pd
#categorical list to one hot encode, then droping a couple columns before we train
CATEGORICAL = ["Gender", "Subscription Type", "Contract Length"]
DROP = ["CustomerID", "Customer Status", "Payment Delay",
        "Last Due Date", "Last Payment Date", "Churn"]


def build_features(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    """Create date features, drop unused columns, one-hot encode categoricals."""
    df = df.copy() #makes copy
    due = pd.to_datetime("2024-" + df["Last Due Date"]) #months only have a month and day, add year and turning to real dates
    paid = pd.to_datetime("2024-" + df["Last Payment Date"]) #same thing
    df["GapDays"] = (paid - due).dt.days #days between due date and payment
    df["PayDay"] = paid.dt.dayofyear #day of the year last payment was made
    df = df.drop(columns=[c for c in DROP if c in df.columns]) #drops cols above
    df = pd.get_dummies(df, columns=CATEGORICAL, dtype=int) #hot encode, 0/1 column per cat
    if columns is not None: #used only when building the test set
        df = df.reindex(columns=columns, fill_value=0) #match training columns, fill missing with 0
    return df #returns the finished df
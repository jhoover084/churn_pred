"""Turn cleaned data into model-ready features."""
import pandas as pd

CATEGORICAL = ["Gender", "Subscription Type", "Contract Length"]
DROP = ["CustomerID", "Customer Status", "Payment Delay",
        "Last Due Date", "Last Payment Date", "Churn"]


def build_features(df: pd.DataFrame, columns=None) -> pd.DataFrame:
    """Create date features, drop unused columns, one-hot encode categoricals.

    When building test features, pass columns=X.columns (from the training
    features) so both sets end up with identical columns.
    """
    df = df.copy()
    due = pd.to_datetime("2024-" + df["Last Due Date"])
    paid = pd.to_datetime("2024-" + df["Last Payment Date"])
    df["GapDays"] = (paid - due).dt.days
    df["PayDay"] = paid.dt.dayofyear
    df = df.drop(columns=[c for c in DROP if c in df.columns])
    df = pd.get_dummies(df, columns=CATEGORICAL, dtype=int)
    if columns is not None:
        df = df.reindex(columns=columns, fill_value=0)
    return df
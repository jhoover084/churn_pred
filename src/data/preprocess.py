"""Basic cleaning for the churn data."""
import pandas as pd


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Flag 'none' support calls, then convert the column to numbers."""
    df = df.copy()
    df["SupportNone"] = (df["Support Calls"] == "none").astype(int)
    df["Support Calls"] = pd.to_numeric(df["Support Calls"], errors="coerce")
    return df
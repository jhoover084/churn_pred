import pandas as pd


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """cleaning dataset, make it easier to work with"""
    df = df.copy() #makes a copy
    df["SupportNone"] = (df["Support Calls"] == "none").astype(int) #new col just make support calls if none 1, else 0
    df["Support Calls"] = pd.to_numeric(df["Support Calls"], errors="coerce") #turn the column into numbers
    return df #then we just returned the clean df

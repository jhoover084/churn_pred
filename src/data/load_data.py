import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    """Load a CSV file into a pandas DataFrame."""
    return pd.read_csv(file_path)


if __name__ == "__main__":
    df = load_dataset("data/raw/train.csv")
    print(df.shape)
    print(df.head())
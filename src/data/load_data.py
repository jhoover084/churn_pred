import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    """Load the .csv"""
    return pd.read_csv(file_path) #reads the file and returns it as a df


if __name__ == "__main__":
    df = load_dataset("src/data/raw/train.csv") #loads the training data as a test
    #prints metrics to make sure it looks right
    print(df.shape)  
    print(df.head())
"""Split data into training and validation sets."""
from sklearn.model_selection import train_test_split


def split_data(X, y, seed=123):
    """Return a stratified 70/30 train/validation split.

    Returns X_train, X_val, y_train, y_val.
    """
    return train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )
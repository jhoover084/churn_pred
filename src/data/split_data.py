from sklearn.model_selection import train_test_split


def split_data(X, y, seed=123):
    """returns a 70/30 split"""
    return train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y #just saying 70/30 split, same seed every time, and keeping the same churn rate in both sets.
    )
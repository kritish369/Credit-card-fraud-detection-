from sklearn.model_selection import train_test_split
# File for custom data utilities functions
# Splits the data into 3 parts training, validation and testing data
def data_split(X , y ):
    # First split: 85% train + validation, 15% test
    train_val_X, test_X, train_val_y, test_y = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=42,
        stratify=y
    )

    # Second split: 70% train, 15% validation
    train_X, val_X, train_y, val_y = train_test_split(
        train_val_X,
        train_val_y,
        test_size=0.15 / 0.85,
        random_state=42,
        stratify=train_val_y
    )

    return train_X, val_X, test_X, train_y, val_y, test_y
    
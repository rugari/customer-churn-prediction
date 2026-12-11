import pandas as pd

def build_features(train: pd.DataFrame, test: pd.DataFrame):
    # separate labels and test ids from model inputs
    y = train["Churn"]
    ids_test = test["CustomerID"]

    X = train.drop(columns=["CustomerID", "Churn"])
    X_test = test.drop(columns=["CustomerID"])

    # encode train and test together so dummy columns match
    X["__split"] = "train"
    X_test["__split"] = "test"
    both = pd.concat([X, X_test], axis=0)

    cat_cols = (
        both.select_dtypes(exclude="number")
        .columns.difference(["__split"])
        .tolist()
    )
    both = pd.get_dummies(both, columns=cat_cols, drop_first=True, dtype=int)

    X = both[both["__split"] == "train"].drop(columns="__split")
    X_test = both[both["__split"] == "test"].drop(columns="__split")

    return X, y, X_test, ids_test

def impute_median(X_train, X_other):
    # learn medians from train; apply to train and val/test
    medians = X_train.median(numeric_only=True)
    return X_train.fillna(medians), X_other.fillna(medians)

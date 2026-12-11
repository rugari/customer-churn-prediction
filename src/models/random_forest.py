from sklearn.ensemble import RandomForestClassifier

def train_random_forest(X, y, n_estimators=200, random_state=123):
    # fit a forest of decision trees
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X, y)
    return model

def predict_proba(model, X):
    # probability of churn
    return model.predict_proba(X)[:, 1]

from sklearn.dummy import DummyClassifier

def train_dummy(X, y, random_state=123, strategy="most_frequent"):
    # always predict the most common training label
    model = DummyClassifier(strategy=strategy, random_state=random_state)
    model.fit(X, y)
    return model

def predict_proba(model, X):
    # probability of churn
    return model.predict_proba(X)[:, 1]

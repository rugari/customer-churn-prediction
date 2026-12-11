from sklearn.tree import DecisionTreeClassifier

def train_decision_tree(X, y, random_state=123):
    model = DecisionTreeClassifier(random_state=random_state)
    model.fit(X, y)
    return model

def predict_proba(model, X):
    return model.predict_proba(X)[:, 1]
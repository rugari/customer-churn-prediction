from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

def _make_knn(k):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=k, n_jobs=-1)),
    ])

def find_best_k(
    X, y,
    X_val=None,
    y_val=None,
    k_start=1,
    k_step=2,
    k_max=49,
    min_delta=0.0005,
    patience=3,
    test_size=0.2,
    random_state=123,
):
    # try increasing k until ROC AUC stops improving enough (elbow)
    if X_val is None or y_val is None:
        X_tr, X_va, y_tr, y_va = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )
    else:
        X_tr, y_tr, X_va, y_va = X, y, X_val, y_val

    best_k, best_auc = None, -1.0
    stall = 0
    k = k_start

    while k <= k_max:
        model = _make_knn(k)
        model.fit(X_tr, y_tr)
        auc = roc_auc_score(y_va, model.predict_proba(X_va)[:, 1])
        print(f"k={k:2d}  Val ROC AUC={auc:.5f}")

        if auc - best_auc > min_delta:
            best_k, best_auc = k, auc
            stall = 0
        else:
            stall += 1
            if stall >= patience:
                print(f"Plateau reached. Best k={best_k} (AUC={best_auc:.5f})")
                return best_k

        k += k_step

    print(f"Hit k_max={k_max}. Best k={best_k} (AUC={best_auc:.5f})")
    return best_k

def train_knn(X, y, n_neighbors=None, X_val=None, y_val=None):
    # choose k with elbow if needed, then fit on training data
    if n_neighbors is None:
        n_neighbors = find_best_k(X, y, X_val=X_val, y_val=y_val)
    model = _make_knn(n_neighbors)
    model.fit(X, y)
    return model

def predict_proba(model, X):
    # probability of churn
    return model.predict_proba(X)[:, 1]

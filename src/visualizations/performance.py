import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

def evaluate_model(name, y_true, y_proba, threshold=0.5, plot_cm=True):
    y_pred = (y_proba >= threshold).astype(int)

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
    }

    print(f"\n=== {name} ===")
    print("Confusion matrix [ [TN FP] , [FN TP] ]:")
    print(cm)
    for k, v in metrics.items():
        if k != "model":
            print(f"{k:12s}: {v:.5f}")

    if plot_cm:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix — {name}")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.show()

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return metrics, fpr, tpr

def plot_roc_curves(curves, title="ROC Curves (validation)"):
    # curves: list of (name, fpr, tpr, auc)
    plt.figure(figsize=(7, 6))
    for name, fpr, tpr, auc in curves:
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Chance")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend()
    plt.show()

def metrics_summary(metrics_list):
    return pd.DataFrame(metrics_list).set_index("model")
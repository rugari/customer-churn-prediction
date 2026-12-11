import sys
from pathlib import Path

import pandas as pd

from src.data.load_data import load_train_test
from src.data.preprocess import clean
from src.data.split_data import split_train_val
from src.data.impute import impute_median
from src.features.build_features import build_features
from src.models.dummy_model import train_dummy, predict_proba as predict_dummy
from src.models.knn import train_knn, predict_proba as predict_knn
from src.models.decision_tree import train_decision_tree, predict_proba as predict_tree
from src.models.random_forest import train_random_forest, predict_proba as predict_rf
from src.visualizations.performance import (
    evaluate_model,
    plot_roc_curves,
    metrics_summary,
)

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

# k picked by the elbow sweep in the notebook / validate run
KNN_K = 41


def write_submission(ids, proba, path):
    # write CustomerID and churn probabilities to a CSV under outputs/
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"CustomerID": ids, "Churn": proba})
    sub.to_csv(path, index=False)
    print(sub.head())
    print(sub.shape)
    print("Wrote", path)


def run_submit(name, train_fn, predict_fn, out_path):
    # load data, clean, encode, impute, train on all labeled rows, predict test
    print(f"\n=== {name} ===")
    train, test = load_train_test()
    train, test = clean(train), clean(test)
    X, y, X_test, ids_test = build_features(train, test)
    X, X_test = impute_median(X, X_test)
    model = train_fn(X, y)
    proba = predict_fn(model, X_test)
    write_submission(ids_test, proba, out_path)


def validate():
    # train each model on the same split and compare validation metrics / ROC
    train, test = load_train_test()
    train, test = clean(train), clean(test)
    X, y, X_test, ids_test = build_features(train, test)
    X_train, X_val, y_train, y_val = split_train_val(X, y)
    X_train, X_val = impute_median(X_train, X_val)

    model_specs = [
        ("Baseline", train_dummy, predict_dummy),
        ("k-NN", train_knn, predict_knn),
        ("Decision Tree", train_decision_tree, predict_tree),
        ("Random Forest", train_random_forest, predict_rf),
    ]

    metrics_list = []
    curves = []

    for name, train_fn, predict_fn in model_specs:
        print(f"\nTraining {name}...")
        # k-NN elbow should score on the same validation set as the notebook
        if name == "k-NN":
            model = train_fn(X_train, y_train, X_val=X_val, y_val=y_val)
        else:
            model = train_fn(X_train, y_train)
        proba = predict_fn(model, X_val)
        metrics, fpr, tpr = evaluate_model(name, y_val, proba, plot_cm=False)
        metrics_list.append(metrics)
        curves.append((name, fpr, tpr, metrics["roc_auc"]))

    # print a table of scores and draw all ROC curves together
    print("\n=== Summary ===")
    print(metrics_summary(metrics_list))
    plot_roc_curves(curves)


def submit():
    # run every model and write one submission file each
    models = [
        {
            "name": "baseline_dummy",
            "train": train_dummy,
            "predict": predict_dummy,
            "out": OUTPUT_DIR / "submission_baseline_dummy.csv",
        },
        {
            "name": "random_forest",
            "train": train_random_forest,
            "predict": predict_rf,
            "out": OUTPUT_DIR / "submission_random_forest.csv",
        },
        {
            "name": "knn",
            "train": lambda X, y: train_knn(X, y, n_neighbors=KNN_K),
            "predict": predict_knn,
            "out": OUTPUT_DIR / "submission_knn.csv",
        },
        {
            "name": "decision_tree",
            "train": train_decision_tree,
            "predict": predict_tree,
            "out": OUTPUT_DIR / "submission_decision_tree.csv",
        },
    ]

    for m in models:
        run_submit(m["name"], m["train"], m["predict"], m["out"])


def main():
    # validate compares models; default writes submission CSVs
    if len(sys.argv) > 1 and sys.argv[1] == "validate":
        validate()
    else:
        submit()


if __name__ == "__main__":
    main()

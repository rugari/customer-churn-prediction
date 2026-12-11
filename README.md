# Customer Churn Prediction

MAT 311 project: predict churn probabilities from customer data. Models are scored with ROC AUC. Kaggle submission format is `CustomerID,Churn`.

**Python 3.12**.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Put `train.csv` and `test.csv` in `data/` (already included in this repo).

## Run

Compare models on a stratified 70/30 validation split (metrics table + ROC plot):

```bash
.venv/bin/python main.py validate
```

Train on all labeled data and write submission CSVs to `outputs/`:

```bash
.venv/bin/python main.py
```

Writes:

- `outputs/submission_baseline_dummy.csv`
- `outputs/submission_knn.csv`
- `outputs/submission_decision_tree.csv`
- `outputs/submission_random_forest.csv`

`validate` can take ~10–15 minutes (k-NN k search). Plain `main.py` uses the chosen k (`KNN_K = 41` in `main.py`) and finishes in a couple of minutes.

## Notebook

EDA and the original modeling walkthrough is in `notebooks/churn_prediction.ipynb`. Use the project venv as the kernel so package versions match `requirements.txt`.

## Layout

```
data/          train.csv, test.csv
notebooks/     EDA + modeling notebook
src/           load, clean, features, models, metrics/plots
main.py        validate or write submissions
outputs/       generated submission CSVs (gitignored)
```

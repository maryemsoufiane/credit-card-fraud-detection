"""Train the credit card fraud detection model.

Usage:
    python train_model.py --data path/to/creditcard.csv

The dataset is the public "Credit Card Fraud Detection" dataset (ULB / Kaggle):
284,807 European card transactions from September 2013, 492 of them fraudulent.
Columns: Time, V1..V28 (PCA components), Amount, Class (1 = fraud).

Outputs (in ./model):
    fraud_model.joblib  - scikit-learn Pipeline (StandardScaler + LogisticRegression)
    metadata.json       - feature names, decision threshold, test metrics, sample rows
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TARGET = "Class"
MODEL_DIR = Path(__file__).parent / "model"


def pick_threshold(y_true, proba, min_recall=0.85):
    """Highest-precision threshold that still keeps recall >= min_recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    best_t, best_p = 0.5, 0.0
    for p, r, t in zip(precision[:-1], recall[:-1], thresholds):
        if r >= min_recall and p > best_p:
            best_p, best_t = p, t
    return float(best_t)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="creditcard.csv", help="path to creditcard.csv")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise SystemExit(f"Dataset is missing columns: {sorted(missing)}")

    df = df.drop_duplicates().dropna(subset=FEATURES + [TARGET])
    x, y = df[FEATURES], df[TARGET].astype(int)
    print(f"Rows: {len(df):,}  |  frauds: {y.sum():,} ({y.mean():.3%})")

    # Stratify so the rare fraud class is represented in both splits.
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
    ])
    model.fit(x_train, y_train)

    proba = model.predict_proba(x_test)[:, 1]
    threshold = pick_threshold(y_test, proba)
    y_pred = (proba >= threshold).astype(int)

    metrics = {
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
        "threshold": round(threshold, 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }
    print(f"ROC-AUC: {metrics['roc_auc']}  PR-AUC: {metrics['pr_auc']}  threshold: {metrics['threshold']}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:", metrics["confusion_matrix"])
    print(classification_report(y_test, y_pred, digits=4, zero_division=0))

    # Keep one correctly classified test row of each class as one-click examples for the web UI.
    correct = y_pred == y_test.values
    samples = {
        "legitimate": x_test[(y_test.values == 0) & correct].head(1).values.round(6).tolist()[0],
        "fraud": x_test[(y_test.values == 1) & correct].head(1).values.round(6).tolist()[0],
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "fraud_model.joblib")
    (MODEL_DIR / "metadata.json").write_text(json.dumps(
        {"features": FEATURES, "threshold": threshold, "metrics": metrics, "samples": samples}, indent=2
    ))
    print(f"Saved model to {MODEL_DIR}")


if __name__ == "__main__":
    main()

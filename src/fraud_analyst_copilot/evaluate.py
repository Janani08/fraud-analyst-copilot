"""Evaluate fraud models under limited analyst review capacity."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud_analyst_copilot.features import (
    TRAIN_END,
    VALIDATION_END,
    build_features,
)

REVIEW_CAPACITY = 0.01


def select_threshold(scores, capacity=REVIEW_CAPACITY):
    scores = np.asarray(scores, dtype=float)

    if not len(scores) or not 0 < capacity < 1:
        raise ValueError("Invalid scores or review capacity")

    budget = int(len(scores) * capacity)
    ranked = np.sort(scores)[::-1]

    # Exclude tied scores at the capacity boundary.
    return float(np.nextafter(ranked[budget], np.inf))


def calculate_metrics(y, scores, threshold):
    y = np.asarray(y)
    scores = np.asarray(scores, dtype=float)
    alerts = scores >= threshold

    tp = int(((y == 1) & alerts).sum())
    fp = int(((y == 0) & alerts).sum())
    fn = int(((y == 1) & ~alerts).sum())

    return {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "alerts": int(alerts.sum()),
        "review_rate": float(alerts.mean()),
        "threshold": threshold,
    }


def evaluate(path: str, models_dir: str) -> None:
    df = pd.read_csv(
        path,
        usecols=["step", "type", "amount", "isFraud"],
    )

    validation = df.loc[
        (df["step"] > TRAIN_END)
        & (df["step"] <= VALIDATION_END)
    ]

    X = build_features(validation)
    y = validation["isFraud"]

    print(f"Validation transactions: {len(X):,}")
    print(f"Fraudulent transactions: {y.sum():,}")
    print(f"Fraud rate: {y.mean():.4%}")

    results = {}

    for name in ["logistic_regression", "xgboost"]:
        model = joblib.load(Path(models_dir) / f"{name}.joblib")
        scores = model.predict_proba(X)[:, 1]
        threshold = select_threshold(scores)

        results[name] = calculate_metrics(y, scores, threshold)

    selected = max(
        results,
        key=lambda name: (
            results[name]["recall"],
            results[name]["average_precision"],
        ),
    )

    report = {
        "partition": "validation",
        "review_capacity": REVIEW_CAPACITY,
        "transactions": len(X),
        "fraud_count": int(y.sum()),
        "models": results,
        "selected_model": selected,
    }

    print(json.dumps(report, indent=2))

    output = Path(models_dir).parent / "validation.json"
    output.write_text(json.dumps(report, indent=2))

def evaluate_test(path: str, models_dir: str) -> None:
    output_dir = Path(models_dir).parent
    validation = json.loads(
        (output_dir / "validation.json").read_text()
    )

    selected = validation["selected_model"]
    threshold = validation["models"][selected]["threshold"]
    capacity = validation["review_capacity"]

    df = pd.read_csv(
        path,
        usecols=["step", "type", "amount", "isFraud"],
    )

    test = df.loc[df["step"] > VALIDATION_END]

    X = build_features(test)
    y = test["isFraud"]

    model = joblib.load(
        Path(models_dir) / f"{selected}.joblib"
    )
    scores = model.predict_proba(X)[:, 1]

    report = {
        "partition": "test",
        "model": selected,
        "transactions": len(test),
        "fraud_count": int(y.sum()),
        "fraud_rate": float(y.mean()),
        "review_capacity": capacity,
        "fixed_threshold": calculate_metrics(
            y, scores, threshold
        ),
        "capacity_limited": calculate_metrics(
            y, scores, select_threshold(scores, capacity)
        ),
    }

    print(json.dumps(report, indent=2))

    (output_dir / "test.json").write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--models-dir", default="artifacts/models")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if args.test:
        evaluate_test(args.path, args.models_dir)
    else:
        evaluate(args.path, args.models_dir)
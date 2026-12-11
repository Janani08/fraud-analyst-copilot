"""Train fraud detection models."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud_analyst_copilot.features import TRAIN_END, build_features


def fit_models(X, y):
    if set(y.unique()) != {0, 1}:
        raise ValueError("Training requires both classes")

    class_ratio = (y == 0).sum() / (y == 1).sum()

    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                class_weight="balanced",
                max_iter=300,
                random_state=42,
            ),
        ),
        "xgboost": XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            scale_pos_weight=class_ratio,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=2,
            random_state=42,
        ),
    }

    for name, model in models.items():
        print(f"Training {name}...", flush=True)
        model.fit(X, y)

    return models


def train(path: str, output_dir: str) -> None:
    df = pd.read_csv(
        path,
        usecols=["step", "type", "amount", "isFraud"],
    )

    training = df.loc[df["step"] <= TRAIN_END]

    X = build_features(training)
    y = training["isFraud"]

    print(f"Training transactions: {len(X):,}")
    print(f"Fraudulent transactions: {y.sum():,}")

    models = fit_models(X, y)

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        path = destination / f"{name}.joblib"
        joblib.dump(model, path)
        print(f"Saved: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--output-dir", default="artifacts/models")
    args = parser.parse_args()
    train(args.path, args.output_dir)
"""Local and global SHAP explanations for fraud risk predictions."""

import argparse

import joblib
import pandas as pd
from xgboost import DMatrix

from fraud_analyst_copilot.features import (
    VALIDATION_END,
    build_features,
)


def explain_predictions(model, features):
    booster = model.get_booster()

    values = booster.predict(
        DMatrix(features),
        pred_contribs=True,
    )

    contributions = pd.DataFrame(
        values[:, :-1],
        columns=features.columns,
        index=features.index,
    )

    baseline = pd.Series(
        values[:, -1],
        index=features.index,
        name="baseline",
    )

    return contributions, baseline


def global_importance(contributions):
    return contributions.abs().mean().sort_values(
        ascending=False
    )


def demonstrate(path):
    model = joblib.load("artifacts/models/xgboost.joblib")

    df = pd.read_csv(
        path, usecols=["step", "type", "amount"]
    )

    test = df.loc[df["step"] > VALIDATION_END]
    sample = test.sample(n=min(1000, len(test)), random_state=42)

    features = build_features(sample)
    scores = model.predict_proba(features)[:, 1]
    contributions, _ = explain_predictions(model, features)

    print("\n--- GLOBAL FEATURE IMPORTANCE ---")
    print(global_importance(contributions))

    position = scores.argmax()

    print("\n--- INDIVIDUAL TRANSACTION ---")
    print(sample.iloc[position])
    print(f"\nRisk score: {scores[position]:.4f}")

    print("\n--- SHAP CONTRIBUTIONS ---")
    print(contributions.iloc[position].sort_values(
        key=abs, ascending=False
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    args = parser.parse_args()
    demonstrate(args.path)
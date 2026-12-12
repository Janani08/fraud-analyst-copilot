import json
from pathlib import Path

import duckdb
import joblib
import pandas as pd
from xgboost import XGBClassifier

from fraud_analyst_copilot.evaluate import (
    calculate_metrics,
    select_threshold,
)
from fraud_analyst_copilot.features import (
    TRAIN_END,
    VALIDATION_END,
    build_features,
)

SENDER_FEATURES = [
    "sender_count",
    "sender_avg_amount",
    "sender_count_24h",
]

RECIPIENT_FEATURES = [
    "recipient_count",
    "recipient_avg_amount",
    "recipient_max_amount",
    "recipient_count_24h",
]

EXPERIMENTS = {
    "recipient_history": RECIPIENT_FEATURES,
    "full_behavioral": SENDER_FEATURES + RECIPIENT_FEATURES,
}

OUTPUT_DIR = Path("artifacts/experiments")


def load_partition(start, end):
    return duckdb.execute(
        """
        SELECT *
        FROM read_parquet(
            'artifacts/development_features.parquet'
        )
        WHERE step > ? AND step <= ?
        """,
        [start, end],
    ).df()


def make_features(df, extra_features):
    return pd.concat(
        [
            build_features(df).astype("float32"),
            df[extra_features].astype("float32"),
        ],
        axis=1,
    )


def evaluate_model(model, features, labels):
    scores = model.predict_proba(features)[:, 1]
    scores = scores.astype("float64")

    threshold = select_threshold(scores, 0.01)

    return calculate_metrics(labels, scores, threshold)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train = load_partition(0, TRAIN_END)
    val = load_partition(TRAIN_END, VALIDATION_END)

    y_train = train["isFraud"]
    y_val = val["isFraud"]

    class_weight = (y_train == 0).sum() / (y_train == 1).sum()

    results = {}

    baseline = joblib.load("artifacts/models/xgboost.joblib")

    results["baseline"] = evaluate_model(
        baseline,
        build_features(val),
        y_val,
    )

    for name, extra_features in EXPERIMENTS.items():
        print(f"\nTraining {name}...", flush=True)

        X_train = make_features(train, extra_features)
        X_val = make_features(val, extra_features)

        model = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            scale_pos_weight=class_weight,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=2,
            random_state=42,
        )

        model.fit(X_train, y_train)

        results[name] = evaluate_model(
            model,
            X_val,
            y_val,
        )

        joblib.dump(
            model,
            OUTPUT_DIR / f"{name}.joblib",
        )

        del X_train, X_val, model

    print("\nEXPERIMENT RESULTS")
    print(pd.DataFrame(results).T.round(4).to_string())

    with (OUTPUT_DIR / "feature_comparison.json").open("w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
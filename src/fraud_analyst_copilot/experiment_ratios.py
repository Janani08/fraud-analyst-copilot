import json

import joblib
import pandas as pd
from sklearn.base import clone

from fraud_analyst_copilot.features import (
    TRAIN_END,
    VALIDATION_END,
)
from fraud_analyst_copilot.train_experiments import (
    OUTPUT_DIR,
    RECIPIENT_FEATURES,
    evaluate_model,
    load_partition,
    make_features,
)


def add_ratio(df):
    average = df["recipient_avg_amount"]
    df["recipient_amount_ratio"] = (
        df["amount"] / average.where(average > 0)
    )
    return df


def main():
    train = add_ratio(load_partition(0, TRAIN_END))
    val = add_ratio(
        load_partition(TRAIN_END, VALIDATION_END)
    )

    reference = joblib.load(
        OUTPUT_DIR / "deeper_trees.joblib"
    )

    features = RECIPIENT_FEATURES + [
        "recipient_amount_ratio"
    ]

    model = clone(reference)

    model.fit(
        make_features(train, features),
        train["isFraud"],
    )

    results = {
        "reference": evaluate_model(
            reference,
            make_features(val, RECIPIENT_FEATURES),
            val["isFraud"],
        ),
        "amount_ratio": evaluate_model(
            model,
            make_features(val, features),
            val["isFraud"],
        ),
    }

    print(pd.DataFrame(results).T.round(4).to_string())

    joblib.dump(
        model, OUTPUT_DIR / "amount_ratio.joblib"
    )

    with (OUTPUT_DIR / "ratio_results.json").open("w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
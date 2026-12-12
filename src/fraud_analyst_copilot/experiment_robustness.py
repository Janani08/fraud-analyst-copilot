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


def main():
    train = load_partition(0, TRAIN_END)
    val = load_partition(TRAIN_END, VALIDATION_END)

    X_train = make_features(train, RECIPIENT_FEATURES)
    X_val = make_features(val, RECIPIENT_FEATURES)

    reference = joblib.load(
        OUTPUT_DIR / "deeper_trees.joblib"
    )

    time_features = ["hour_sin", "hour_cos"]

    model = clone(reference)

    model.fit(
        X_train.drop(columns=time_features),
        train["isFraud"],
    )

    results = {
        "reference": evaluate_model(
            reference, X_val, val["isFraud"]
        ),
        "without_time": evaluate_model(
            model,
            X_val.drop(columns=time_features),
            val["isFraud"],
        ),
    }

    print(pd.DataFrame(results).T.round(4).to_string())

    with (OUTPUT_DIR / "robustness_results.json").open("w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
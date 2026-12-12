import json

import joblib
import pandas as pd
from xgboost import XGBClassifier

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

    y_train = train["isFraud"]
    y_val = val["isFraud"]

    class_weight = (y_train == 0).sum() / (y_train == 1).sum()

    base_params = {
        "n_estimators": 100,
        "max_depth": 5,
        "learning_rate": 0.1,
        "scale_pos_weight": class_weight,
        "tree_method": "hist",
        "eval_metric": "logloss",
        "n_jobs": 2,
        "random_state": 42,
    }

    experiments = {
        "deeper_trees": {"max_depth": 7},
        "lower_class_weight": {
            "scale_pos_weight": class_weight * 0.25
        },
        "more_trees": {"n_estimators": 200},
    }

    reference = joblib.load(
        OUTPUT_DIR / "recipient_history.joblib"
    )

    results = {
        "reference": evaluate_model(reference, X_val, y_val)
    }

    for name, changes in experiments.items():
        print(f"\nTraining {name}...", flush=True)

        params = {**base_params, **changes}
        model = XGBClassifier(**params)
        model.fit(X_train, y_train)

        results[name] = evaluate_model(model, X_val, y_val)

        joblib.dump(model, OUTPUT_DIR / f"{name}.joblib")

        del model

    print("\nHYPERPARAMETER TUNING RESULTS")
    print(pd.DataFrame(results).T.round(4).to_string())

    best = max(
        results,
        key=lambda name: (
            results[name]["recall"],
            results[name]["average_precision"],
        ),
    )

    print(f"\nBest configuration: {best}")

    with (OUTPUT_DIR / "tuning_results.json").open("w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
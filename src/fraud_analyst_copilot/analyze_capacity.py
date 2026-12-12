import joblib
import numpy as np
import pandas as pd

from fraud_analyst_copilot.evaluate import select_threshold
from fraud_analyst_copilot.features import (
    TRAIN_END,
    VALIDATION_END,
    build_features,
)
from fraud_analyst_copilot.train_experiments import (
    OUTPUT_DIR,
    RECIPIENT_FEATURES,
    load_partition,
    make_features,
)

CAPACITIES = [0.005, 0.01, 0.02, 0.05]


def main():
    val = load_partition(TRAIN_END, VALIDATION_END)

    fraud = val["isFraud"].to_numpy() == 1
    amounts = val["amount"].to_numpy()
    days = ((val["step"] - 1) // 24).to_numpy()

    baseline = joblib.load("artifacts/models/xgboost.joblib")
    optimized = joblib.load(OUTPUT_DIR / "deeper_trees.joblib")

    models = {
        "baseline": baseline.predict_proba(
            build_features(val)
        )[:, 1],
        "optimized": optimized.predict_proba(
            make_features(val, RECIPIENT_FEATURES)
        )[:, 1],
    }

    models["amount_rule"] = np.where(
        val["type"].isin(["CASH_OUT", "TRANSFER"]),
        amounts,
        -1.0,
    )
    results = []

    for name, scores in models.items():
        scores = scores.astype("float64")

        for capacity in CAPACITIES:
            for scope in ["global", "daily"]:
                flagged = np.zeros(len(val), dtype=bool)

                if scope == "global":
                    threshold = select_threshold(scores, capacity)
                    flagged = scores >= threshold

                else:
                    for day in np.unique(days):
                        mask = days == day

                        if int(mask.sum() * capacity) == 0:
                            continue

                        threshold = select_threshold(
                            scores[mask], capacity
                        )
                        flagged[mask] = scores[mask] >= threshold

                tp = flagged & fraud
                fp = flagged & ~fraud

                results.append({
                    "model": name,
                    "scope": scope,
                    "capacity_pct": capacity * 100,
                    "review_pct": flagged.mean() * 100,
                    "alerts": int(flagged.sum()),
                    "precision_pct": (
                        100 * tp.sum() / flagged.sum()
                        if flagged.any() else 0
                    ),
                    "recall_pct": 100 * tp.sum() / fraud.sum(),
                    "value_recall_pct": (
                        100 * amounts[tp].sum()
                        / amounts[fraud].sum()
                    ),
                    "true_positives": int(tp.sum()),
                    "false_positives": int(fp.sum()),
                    "false_negatives": int((~flagged & fraud).sum()),
                })

    summary = pd.DataFrame(results)

    print(summary.round(2).to_string(index=False))

    summary.to_csv(
        OUTPUT_DIR / "capacity_comparison.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
from pathlib import Path

import duckdb
import joblib
import pandas as pd

from experiments.train_experiments import (
    OUTPUT_DIR,
    RECIPIENT_FEATURES,
    load_partition,
    make_features,
)
from fraud_analyst_copilot.behavioral_features import HISTORY_SQL
from fraud_analyst_copilot.evaluate import (
    calculate_metrics,
    select_threshold,
)
from fraud_analyst_copilot.features import (
    TRAIN_END,
    VALIDATION_END,
    build_features,
)


def load_test():
    with duckdb.connect() as con:
        con.execute("SET threads = 2")
        con.execute("SET memory_limit = '1GB'")

        con.execute("""
            CREATE VIEW transactions AS
            SELECT *
            FROM read_parquet('artifacts/transactions.parquet')
        """)

        return con.execute(f"""
            SELECT *
            FROM ({HISTORY_SQL}) AS features
            WHERE step > {VALIDATION_END}
        """).df()


def main():
    val = load_partition(TRAIN_END, VALIDATION_END)
    test = load_test()

    optimized = joblib.load(OUTPUT_DIR / "deeper_trees.joblib")

    models = {
    "optimized": (
        optimized,
        make_features(val, RECIPIENT_FEATURES),
        make_features(test, RECIPIENT_FEATURES),
    ),
    }

    baseline_path = Path("artifacts/models/xgboost.joblib")

    if baseline_path.exists():
        baseline = joblib.load(baseline_path)

        models["baseline"] = (
            baseline,
            build_features(val),
            build_features(test),
        )

    results = []
    fraud = test["isFraud"].eq(1).to_numpy()
    amounts = test["amount"].to_numpy()

    for name, (model, X_val, X_test) in models.items():
        val_scores = model.predict_proba(X_val)[:, 1].astype("float64")
        test_scores = model.predict_proba(X_test)[:, 1].astype("float64")

        thresholds = {
            "fixed_threshold": select_threshold(val_scores, 0.01),
            "capacity_based": select_threshold(test_scores, 0.01),
        }

        for strategy, threshold in thresholds.items():
            metrics = calculate_metrics(
                test["isFraud"], test_scores, threshold
            )

            detected = (test_scores >= threshold) & fraud

            results.append({
                "model": name,
                "strategy": strategy,
                **metrics,
                "value_recall": (
                    amounts[detected].sum() / amounts[fraud].sum()
                ),
            })

    summary = pd.DataFrame(results)

    print(summary.round(4).to_string(index=False))

    summary.to_csv(
        OUTPUT_DIR / "final_evaluation.csv",
        index=False,
    )


if __name__ == "__main__":
    main()
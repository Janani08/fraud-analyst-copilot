import joblib
import pandas as pd

from experiments.evaluate_final import load_test
from experiments.train_experiments import OUTPUT_DIR
from fraud_analyst_copilot.explainability import explain_predictions
from fraud_analyst_copilot.features import (
    RECIPIENT_FEATURES,
    make_features,
)


def main():
    test = load_test()

    model = joblib.load(
        OUTPUT_DIR / "deeper_trees.joblib"
    )

    X = make_features(test, RECIPIENT_FEATURES)

    sample = X.sample(
        n=min(2000, len(X)),
        random_state=42,
    )

    contributions, _ = explain_predictions(model, sample)

    importance = (
        contributions.abs().mean()
        .sort_values(ascending=False)
    )

    print("\nGLOBAL FEATURE IMPORTANCE")
    print(importance.round(4).to_string())

    importance.to_csv(
        OUTPUT_DIR / "global_shap.csv",
        header=["mean_absolute_shap"],
    )

    scores = model.predict_proba(X)[:, 1]
    position = scores.argmax()

    transaction = test.iloc[position]
    features = X.iloc[[position]]

    contributions, _ = explain_predictions(model, features)

    explanation = pd.DataFrame({
        "feature_value": features.iloc[0],
        "shap_value": contributions.iloc[0],
    })

    explanation = explanation.sort_values(
        "shap_value",
        key=lambda values: values.abs(),
        ascending=False,
    )

    print("\nINDIVIDUAL TRANSACTION EXPLANATION")
    print("Transaction ID:", transaction["transaction_id"])
    print("Transaction type:", transaction["type"])
    print("Amount:", transaction["amount"])
    print("Risk score:", scores[position])
    print(explanation.round(4).to_string())

    explanation.to_csv(OUTPUT_DIR / "local_shap.csv")


if __name__ == "__main__":
    main()
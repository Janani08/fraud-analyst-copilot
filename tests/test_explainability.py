import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from fraud_analyst_copilot.explainability import (
    explain_predictions,
    global_importance,
)


def test_shap_additivity():
    X = pd.DataFrame({
        "amount": [100.0, 9000.0] * 40,
        "type_TRANSFER": [0, 1] * 40,
    })
    y = np.array([0, 1] * 40)

    model = XGBClassifier(
        n_estimators=10,
        max_depth=2,
        n_jobs=2,
        random_state=42,
    )
    model.fit(X, y)

    contributions, baseline = explain_predictions(model, X)

    assert contributions.shape == X.shape
    assert contributions.columns.equals(X.columns)

    reconstructed = contributions.sum(axis=1) + baseline
    margins = model.predict(X, output_margin=True)

    np.testing.assert_allclose(
        reconstructed, margins, atol=1e-5
    )


def test_global_importance():
    contributions = pd.DataFrame({
        "amount": [-2.0, 2.0],
        "hour": [0.5, -0.5],
    })

    importance = global_importance(contributions)

    assert importance.index.tolist() == ["amount", "hour"]
    assert importance["amount"] == 2.0
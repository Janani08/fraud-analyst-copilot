import numpy as np
import pandas as pd
import pytest

from fraud_analyst_copilot.features import build_features
from fraud_analyst_copilot.train import fit_models


def test_model_training():
    df = pd.DataFrame({
        "step": [1, 2, 3, 4],
        "type": ["PAYMENT", "DEBIT", "TRANSFER", "CASH_OUT"],
        "amount": [100.0, 200.0, 5000.0, 9000.0],
    })

    X = build_features(df)
    y = pd.Series([0, 0, 1, 1])

    models = fit_models(X, y)

    assert len(models) == 2

    for model in models.values():
        probabilities = model.predict_proba(X)
        assert probabilities.shape == (4, 2)
        assert np.isfinite(probabilities).all()
        assert np.allclose(probabilities.sum(axis=1), 1)


def test_single_class_rejected():
    with pytest.raises(ValueError, match="both classes"):
        fit_models(pd.DataFrame({"amount": [100]}), pd.Series([0]))
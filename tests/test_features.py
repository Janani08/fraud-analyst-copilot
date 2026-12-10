import pandas as pd

from fraud_analyst_copilot.features import (
    build_features,
    split_transactions,
)


def test_features_exclude_leakage():
    df = pd.DataFrame({
        "amount": [500.0],
        "step": [1],
        "type": ["TRANSFER"],
        "isFraud": [1],
        "isFlaggedFraud": [1],
        "oldbalanceOrg": [500.0],
        "newbalanceOrig": [0.0],
        "oldbalanceDest": [0.0],
        "newbalanceDest": [500.0],
    })

    features = build_features(df)

    assert len(features.columns) == 8
    assert features["type_TRANSFER"].iloc[0] == 1

    modified = df.assign(isFraud=0, newbalanceOrig=500.0)
    pd.testing.assert_frame_equal(
        features, build_features(modified)
    )


def test_temporal_split():
    df = pd.DataFrame({
        "step": [1, 445, 446, 594, 595, 743]
    })

    splits = split_transactions(df)

    assert splits["train"]["step"].tolist() == [1, 445]
    assert splits["validation"]["step"].tolist() == [446, 594]
    assert splits["test"]["step"].tolist() == [595, 743]
    assert sum(len(part) for part in splits.values()) == len(df)
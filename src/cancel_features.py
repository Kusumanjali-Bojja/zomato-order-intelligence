"""Leakage-safe feature selection for cancellation classification."""

import pandas as pd


TARGET = "cancelled"

NUMERIC_FEATURES = [
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
]

CATEGORICAL_FEATURES = [
    "city",
    "items",
    "weather",
    "payment_mode",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

EXCLUDED_FEATURES = [
    "cancelled",
    "refund_issued",
    "delivery_time_min",
    "is_value_outlier",
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
]


def build_cancel_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select approved prediction-time features without fitting."""

    missing = [
        column for column in FEATURES
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing cancellation features: {missing}"
        )

    result = df[FEATURES].copy()

    assert not set(result.columns).intersection(
        EXCLUDED_FEATURES
    )

    return result

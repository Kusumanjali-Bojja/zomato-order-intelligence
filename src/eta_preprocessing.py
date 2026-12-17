
"""Shared preprocessing for ETA regression experiments."""

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.eta_features import ETAFeatureTransformer


NUMERIC_COLUMNS = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "distance_rain_interaction",
]

CATEGORICAL_COLUMNS = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]


def make_eta_preprocessor(linear_family=True):

    numeric_columns = NUMERIC_COLUMNS.copy()

    if not linear_family:
        numeric_columns.append("is_rain")

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if linear_family:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                drop="first" if linear_family else None,
                handle_unknown="ignore"
            )
        )
    ])

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                numeric_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_COLUMNS.copy()
            )
        ],
        remainder="drop"
    )


def make_eta_pipeline(model, linear_family=True):

    return Pipeline([
        ("features", ETAFeatureTransformer()),
        (
            "preprocessor",
            make_eta_preprocessor(linear_family)
        ),
        ("model", model)
    ])

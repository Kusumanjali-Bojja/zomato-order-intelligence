"""Shared fold-safe preprocessing for cancellation models."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    FunctionTransformer,
)

from src.cancel_features import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    build_cancel_features,
)


def make_cancel_preprocessor(linear=True):
    """Return an unfitted preprocessing transformer."""

    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if linear:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent"),
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first" if linear else None,
                sparse_output=False,
            ),
        ),
    ])

    return ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES,
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES,
        ),
    ])


def make_cancel_pipeline(classifier, linear=True):
    """Create an unfitted end-to-end cancellation pipeline."""

    return Pipeline([
        (
            "build_features",
            FunctionTransformer(
                build_cancel_features,
                validate=False,
            ),
        ),
        (
            "preprocessor",
            make_cancel_preprocessor(linear=linear),
        ),
        ("model", classifier),
    ])

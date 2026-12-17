
"""Fold-safe feature engineering for ETA model experiments."""

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.features import build_features


class ETAFeatureTransformer(TransformerMixin, BaseEstimator):
    """Learn restaurant frequencies using only the fit subset."""

    def fit(self, X, y=None):

        if "restaurant_id" not in X.columns:
            raise ValueError("restaurant_id is required")

        self.freq_counts_ = (
            X["restaurant_id"]
            .value_counts()
            .to_dict()
        )

        self.n_fit_rows_ = len(X)

        return self

    def transform(self, X):

        check_is_fitted(
            self,
            attributes=["freq_counts_", "n_fit_rows_"]
        )

        return build_features(
            X,
            self.freq_counts_
        )

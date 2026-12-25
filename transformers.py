import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class MedianImputer(BaseEstimator, TransformerMixin):
    """Fill NaN in `column` with the train median of the row's `kind_column` group.

    Types unseen in fit fall back to the overall train median.
    """

    def __init__(self, column: str, kind_column: str):
        self.column = column
        self.kind_column = kind_column

    def fit(self, X, y=None):
        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        self.global_median_ = X[self.column].median()
        self.medians_ = X.groupby(self.kind_column)[self.column].median()
        return self

    def transform(self, X):
        X = X.copy()
        fill = X[self.kind_column].map(self.medians_).fillna(self.global_median_)
        X[self.column] = X[self.column].fillna(fill)
        return X

    def get_feature_names_out(self, input_features=None):
        features = self.feature_names_in_ if input_features is None else input_features
        return np.asarray(features, dtype=object)

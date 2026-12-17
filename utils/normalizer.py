import numpy as np


class Normalizer():
    """Min-max scaling of 1-D prediction scores to [0, 1]."""

    def __init__(self, params=None):
        self.params = params

    def fit(self, input):
        x = np.asarray(input, dtype=float)
        self.params = {'min': float(np.min(x)), 'max': float(np.max(x))}
        return self

    def transform(self, y):
        y = np.asarray(y, dtype=float)
        _range = self.params['max'] - self.params['min']
        if _range == 0:
            return np.zeros_like(y)
        return (y - self.params['min']) / _range

    def fit_transform(self, input):
        return self.fit(input).transform(input)

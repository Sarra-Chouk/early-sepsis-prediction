"""Train-only wrapper around a caller-chosen sklearn transformation."""
from sklearn.base import clone


class TrainOnlyTransformer:
    def __init__(self, transformer, split):
        self.transformer = clone(transformer)
        self.split = split
        self.fitted = False

    def fit(self, X, patient_ids, y=None):
        if self.fitted:
            raise RuntimeError("Create a new transformer rather than refitting a frozen pipeline")
        if len(X) != len(patient_ids) or not len(X) or set(patient_ids) != set(self.split.train):
            raise ValueError("Fit requires exactly the training patient universe")
        self.transformer.fit(X, y)
        self.fitted = True
        self.split_id = self.split.split_id
        return self

    def transform(self, X, patient_ids):
        if not self.fitted:
            raise RuntimeError("Fit on training data first")
        known = set(self.split.train + self.split.validation + self.split.test)
        if len(X) != len(patient_ids) or not set(patient_ids) <= known:
            raise ValueError("Unknown patients or inconsistent row count")
        return self.transformer.transform(X)

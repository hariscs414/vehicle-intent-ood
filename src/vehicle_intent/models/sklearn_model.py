"""CPU baseline: word+char TF-IDF -> multinomial logistic regression.

Serves three purposes: (1) a strong, ~1 ms reference point for the latency/accuracy trade-off
discussion, (2) a dependency-light fallback, (3) lets the entire pipeline (augmentation, OOD
layers, calibration, evaluation) be unit-tested without a GPU or model downloads.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion


class SklearnIntentModel:
    backend = "sklearn"

    def __init__(self, C: float = 20.0, svd_dim: int = 64, seed: int = 0):
        self.C, self.svd_dim, self.seed = C, svd_dim, seed

    def fit(self, texts: list[str], y: np.ndarray) -> "SklearnIntentModel":
        self.vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
        ])
        X = self.vec.fit_transform(texts)
        self.clf = LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced", random_state=self.seed)
        self.clf.fit(X, y)
        self.svd = TruncatedSVD(self.svd_dim, random_state=self.seed).fit(X)
        return self

    def forward_batch(self, texts: list[str]):
        X = self.vec.transform(texts)
        return self.clf.decision_function(X), self.svd.transform(X)

    def save(self, path) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        joblib.dump(self, Path(path) / "model.joblib")

    @classmethod
    def load(cls, path) -> "SklearnIntentModel":
        return joblib.load(Path(path) / "model.joblib")

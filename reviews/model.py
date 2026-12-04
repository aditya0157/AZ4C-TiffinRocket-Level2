"""Machine learning model definitions, training, and persistence helpers.

Provides:
- Approach B: TF-IDF + Multinomial Naive Bayes
- Approach C: Word + Character N-gram TF-IDF + Logistic Regression
- Optional Hybrid experiment: TF-IDF features augmented with rule indicators
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from reviews.classifier import SENTIMENTS, THEMES
from reviews.preprocessing import preprocess_text
from reviews.rules import predict_sentiment_rule, predict_theme_rule

RANDOM_STATE = 42


class RuleSignalExtractor(BaseEstimator, TransformerMixin):
    """Extract one-hot rule-based theme/sentiment signals as sparse features."""

    def fit(self, X: list[str], y: Any = None) -> "RuleSignalExtractor":
        return self

    def transform(self, X: list[str]) -> csr_matrix:
        rows = []
        theme_index = {t: i for i, t in enumerate(THEMES)}
        sent_index = {s: len(THEMES) + i for i, s in enumerate(SENTIMENTS)}
        n_cols = len(THEMES) + len(SENTIMENTS)
        for text in X:
            vec = np.zeros(n_cols, dtype=float)
            th = predict_theme_rule(text)
            se = predict_sentiment_rule(text, predicted_theme=th)
            vec[theme_index[th]] = 1.0
            vec[sent_index[se]] = 1.0
            rows.append(vec)
        return csr_matrix(np.vstack(rows) if rows else np.empty((0, n_cols)))


def build_nb_pipeline(
    alpha: float = 0.5,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 1,
) -> Pipeline:
    """Build Approach B: preprocessed word TF-IDF + Multinomial Naive Bayes."""
    vectorizer = TfidfVectorizer(
        preprocessor=preprocess_text,
        token_pattern=r"(?u)\b\w+\b|[^\x00-\x7F]|[!?]+",
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True,
    )
    return Pipeline([
        ("tfidf", vectorizer),
        ("clf", MultinomialNB(alpha=alpha)),
    ])


def build_logreg_pipeline(
    c_value: float = 2.0,
    class_weight: str | None = "balanced",
    word_min_df: int = 1,
    char_min_df: int = 2,
) -> Pipeline:
    """Build Approach C: Word + Char_wb TF-IDF FeatureUnion + Logistic Regression."""
    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                preprocessor=preprocess_text,
                token_pattern=r"(?u)\b\w+\b|[^\x00-\x7F]|[!?]+",
                ngram_range=(1, 2),
                min_df=word_min_df,
                sublinear_tf=True,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                preprocessor=preprocess_text,
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=char_min_df,
                sublinear_tf=True,
            ),
        ),
    ])
    clf = LogisticRegression(
        C=c_value,
        class_weight=class_weight,
        max_iter=2000,
        random_state=RANDOM_STATE,
    )
    return Pipeline([
        ("features", features),
        ("clf", clf),
    ])


def build_hybrid_logreg_pipeline(
    c_value: float = 2.0,
    class_weight: str | None = "balanced",
    word_min_df: int = 1,
    char_min_df: int = 2,
) -> Pipeline:
    """Build Hybrid candidate: Word+Char TF-IDF + Rule signals + Logistic Regression."""
    features = FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                preprocessor=preprocess_text,
                token_pattern=r"(?u)\b\w+\b|[^\x00-\x7F]|[!?]+",
                ngram_range=(1, 2),
                min_df=word_min_df,
                sublinear_tf=True,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                preprocessor=preprocess_text,
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=char_min_df,
                sublinear_tf=True,
            ),
        ),
        ("rule_signals", RuleSignalExtractor()),
    ])
    clf = LogisticRegression(
        C=c_value,
        class_weight=class_weight,
        max_iter=2000,
        random_state=RANDOM_STATE,
    )
    return Pipeline([
        ("features", features),
        ("clf", clf),
    ])


def save_model(model: Any, path: str | Path) -> Path:
    """Persist a trained scikit-learn pipeline using joblib."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)
    return out_path


def load_model(path: str | Path) -> Any:
    """Load a persisted scikit-learn pipeline from disk."""
    return joblib.load(Path(path))

"""Train the final Approach C models (Word+Char TF-IDF + Logistic Regression)
on all labelled reviews and persist artifacts for inference.

Usage:
    python scripts/train_models.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reviews.classifier import DATA, SENTIMENTS, THEMES, load_reviews
from reviews.model import RANDOM_STATE, build_logreg_pipeline, save_model

MODELS_DIR = PROJECT_ROOT / "models"
THEME_MODEL_PATH = MODELS_DIR / "theme_model.joblib"
SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

THEME_C = 2.0
SENTIMENT_C = 0.5
CLASS_WEIGHT = "balanced"


def load_labelled_samples(csv_path: Path = DATA) -> tuple[list[str], list[str], list[str]]:
    """Load texts, themes, and sentiments for all valid labelled rows."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Generate it first with "
            "`python data/generate.py --me YOUR_EMAIL`."
        )
    rows = load_reviews(csv_path)
    labelled = [
        r for r in rows
        if r.get("theme", "").strip() in THEMES and r.get("sentiment", "").strip() in SENTIMENTS
    ]
    if not labelled:
        raise ValueError(f"No valid labelled rows found in {csv_path}.")
    return (
        [r["text"] for r in labelled],
        [r["theme"] for r in labelled],
        [r["sentiment"] for r in labelled],
    )


def train_and_save(csv_path: Path = DATA) -> dict:
    """Train final theme and sentiment pipelines and write joblib + metadata."""
    texts, themes, sentiments = load_labelled_samples(csv_path)

    theme_model = build_logreg_pipeline(c_value=THEME_C, class_weight=CLASS_WEIGHT)
    sentiment_model = build_logreg_pipeline(c_value=SENTIMENT_C, class_weight=CLASS_WEIGHT)

    t0 = time.perf_counter()
    theme_model.fit(texts, themes)
    theme_train_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    sentiment_model.fit(texts, sentiments)
    sentiment_train_sec = time.perf_counter() - t1

    save_model(theme_model, THEME_MODEL_PATH)
    save_model(sentiment_model, SENTIMENT_MODEL_PATH)

    word_vocab_size = len(theme_model.named_steps["features"].transformer_list[0][1].vocabulary_)
    char_vocab_size = len(theme_model.named_steps["features"].transformer_list[1][1].vocabulary_)

    metadata = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "approach": "Approach C: Word (1-2) + Char_wb (3-5) TF-IDF + Logistic Regression",
        "training_samples": len(texts),
        "theme_distribution": {k: Counter(themes).get(k, 0) for k in THEMES},
        "sentiment_distribution": {k: Counter(sentiments).get(k, 0) for k in SENTIMENTS},
        "supported_themes": list(THEMES),
        "supported_sentiments": list(SENTIMENTS),
        "models": {
            "theme": {
                "artifact": THEME_MODEL_PATH.name,
                "algorithm": "LogisticRegression",
                "hyperparameters": {
                    "C": THEME_C,
                    "class_weight": CLASS_WEIGHT,
                    "max_iter": 2000,
                    "random_state": RANDOM_STATE,
                    "word_ngram_range": [1, 2],
                    "char_analyzer": "char_wb",
                    "char_ngram_range": [3, 5],
                    "sublinear_tf": True,
                },
                "train_time_sec": round(theme_train_sec, 4),
                "word_vocab_size": word_vocab_size,
                "char_vocab_size": char_vocab_size,
            },
            "sentiment": {
                "artifact": SENTIMENT_MODEL_PATH.name,
                "algorithm": "LogisticRegression",
                "hyperparameters": {
                    "C": SENTIMENT_C,
                    "class_weight": CLASS_WEIGHT,
                    "max_iter": 2000,
                    "random_state": RANDOM_STATE,
                    "word_ngram_range": [1, 2],
                    "char_analyzer": "char_wb",
                    "char_ngram_range": [3, 5],
                    "sublinear_tf": True,
                },
                "train_time_sec": round(sentiment_train_sec, 4),
                "word_vocab_size": len(sentiment_model.named_steps["features"].transformer_list[0][1].vocabulary_),
                "char_vocab_size": len(sentiment_model.named_steps["features"].transformer_list[1][1].vocabulary_),
            },
        },
        "dependencies": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "numpy": np.__version__,
        },
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def main() -> None:
    meta = train_and_save()
    print("=" * 68)
    print("FINAL MODEL TRAINING COMPLETE")
    print("=" * 68)
    print(f"Training samples        : {meta['training_samples']}")
    print(f"Theme model (C={THEME_C})     : {THEME_MODEL_PATH} ({THEME_MODEL_PATH.stat().st_size:,} bytes)")
    print(f"  Train time            : {meta['models']['theme']['train_time_sec']} s")
    print(f"  Vocab (word / char)   : {meta['models']['theme']['word_vocab_size']} / {meta['models']['theme']['char_vocab_size']}")
    print(f"Sentiment model (C={SENTIMENT_C}) : {SENTIMENT_MODEL_PATH} ({SENTIMENT_MODEL_PATH.stat().st_size:,} bytes)")
    print(f"  Train time            : {meta['models']['sentiment']['train_time_sec']} s")
    print(f"Metadata saved          : {METADATA_PATH} ({METADATA_PATH.stat().st_size:,} bytes)")
    print(f"Dependencies            : {meta['dependencies']}")


if __name__ == "__main__":
    main()

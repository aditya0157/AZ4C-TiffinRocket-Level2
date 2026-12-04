"""Theme and sentiment for TiffinRocket reviews, and the weekly report.

Write `classify` and `weekly_report` so they do exactly what their docstrings say. `load_reviews` is done for you.
Use any approach you like (rules, a trained model, an AI model through llm.py, or a mix): RESEARCH.md says why.
You may add files, modules and packages (list them in requirements.txt), but keep these two functions importable
as `from reviews import classify, weekly_report`.
"""
from __future__ import annotations

import csv
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import joblib

THEMES = ("late_delivery", "cold_food", "wrong_item", "rude_staff", "price", "app_issue", "other")
SENTIMENTS = ("positive", "negative", "neutral")
DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
THEME_MODEL_PATH = MODELS_DIR / "theme_model.joblib"
SENTIMENT_MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"

_MODEL_CACHE: dict[str, tuple[Any, Any]] = {}
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _parse_iso_date(value: str) -> date:
    """Parse a strict YYYY-MM-DD string into a datetime.date."""
    if not isinstance(value, str) or not _DATE_RE.fullmatch(value):
        raise ValueError(f"Expected date in YYYY-MM-DD format, got {value!r}")
    return date.fromisoformat(value)


def _load_models() -> tuple[Any, Any]:
    """Lazily load and cache the serialized theme and sentiment pipelines."""
    cached = _MODEL_CACHE.get("models")
    if cached is not None:
        return cached

    missing = [p for p in (THEME_MODEL_PATH, SENTIMENT_MODEL_PATH) if not p.is_file()]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Missing required model artifact(s): {missing_str}. "
            "Run `python scripts/train_models.py` first to generate them."
        )

    theme_model = joblib.load(THEME_MODEL_PATH)
    sentiment_model = joblib.load(SENTIMENT_MODEL_PATH)
    _MODEL_CACHE["models"] = (theme_model, sentiment_model)
    return theme_model, sentiment_model


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Every row of reviews.csv as a dict of strings: review_id, date, text, theme, sentiment
    (theme and sentiment are "" when the review is not labelled). Done for you."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def classify(texts: list[str]) -> list[dict]:
    """One {"theme": str, "sentiment": str} per text, in the same order (an empty list gives []).

    theme is one of THEMES: the main problem the review is about. When a review mentions two problems, it is the
    one the customer complains about first and most. A review with no problem (praise, "it was ok", or a complaint
    that is none of the six, such as the taste) is "other".
    sentiment is one of SENTIMENTS: how the customer feels. Sarcasm counts as what they mean:
    "great, only 90 minutes late" is negative.

    We call it on a few hundred reviews you have never seen, written the same way as yours.
    """
    if not texts:
        return []

    cleaned_inputs = ["" if text is None else str(text) for text in texts]
    non_blank_indices = [idx for idx, text in enumerate(cleaned_inputs) if text.strip()]
    results = [{"theme": "other", "sentiment": "neutral"} for _ in cleaned_inputs]
    if not non_blank_indices:
        return results

    theme_model, sentiment_model = _load_models()
    non_blank_texts = [cleaned_inputs[idx] for idx in non_blank_indices]
    predicted_themes = theme_model.predict(non_blank_texts)
    predicted_sentiments = sentiment_model.predict(non_blank_texts)

    valid_themes = set(THEMES)
    valid_sentiments = set(SENTIMENTS)
    for idx, th, se in zip(non_blank_indices, predicted_themes, predicted_sentiments):
        th_str = str(th)
        se_str = str(se)
        results[idx] = {
            "theme": th_str if th_str in valid_themes else "other",
            "sentiment": se_str if se_str in valid_sentiments else "neutral",
        }
    return results


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """The top 3 problems in one week, as [{"theme": str, "count": int, "example": str}, ...].

    reviews: dicts with at least "date" ("YYYY-MM-DD") and "text". If a review already has "theme" and "sentiment"
    (both non-empty), use them as they are; otherwise classify it.
    week_start: "YYYY-MM-DD"; the week is that day and the 6 days after it. Ignore reviews outside the week.

    Count only negative reviews, and never the theme "other". Return the 3 themes with the most such reviews,
    most first (a tie goes in alphabetical order of theme); fewer if fewer themes have any. count is the number of
    those reviews; example is the text of the earliest one (by date, then by its place in the list).
    """
    start_date = _parse_iso_date(week_start)
    end_date = start_date + timedelta(days=6)
    if not reviews:
        return []

    in_week_items: list[dict[str, Any]] = []
    missing_indices: list[int] = []
    missing_texts: list[str] = []

    for orig_idx, review in enumerate(reviews):
        review_date = _parse_iso_date(review["date"])
        if not (start_date <= review_date <= end_date):
            continue

        theme = (review.get("theme") or "").strip()
        sentiment = (review.get("sentiment") or "").strip()
        raw_text = review.get("text")
        text = "" if raw_text is None else str(raw_text)

        item_pos = len(in_week_items)
        in_week_items.append({
            "orig_idx": orig_idx,
            "date": review_date,
            "text": text,
            "theme": theme,
            "sentiment": sentiment,
        })
        if not (theme and sentiment):
            missing_indices.append(item_pos)
            missing_texts.append(text)

    if missing_texts:
        predictions = classify(missing_texts)
        for item_pos, pred in zip(missing_indices, predictions):
            in_week_items[item_pos]["theme"] = pred["theme"]
            in_week_items[item_pos]["sentiment"] = pred["sentiment"]

    counts: dict[str, int] = {}
    earliest_examples: dict[str, tuple[date, int, str]] = {}

    for item in in_week_items:
        theme = item["theme"]
        sentiment = item["sentiment"]
        if sentiment != "negative" or theme == "other" or not theme:
            continue

        counts[theme] = counts.get(theme, 0) + 1
        candidate = (item["date"], item["orig_idx"], item["text"])
        if theme not in earliest_examples or candidate[:2] < earliest_examples[theme][:2]:
            earliest_examples[theme] = candidate

    if not counts:
        return []

    ranked_themes = sorted(counts.keys(), key=lambda th: (-counts[th], th))[:3]
    return [
        {
            "theme": theme,
            "count": counts[theme],
            "example": earliest_examples[theme][2],
        }
        for theme in ranked_themes
    ]

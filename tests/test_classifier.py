"""Independent unit and integration tests for reviews.classify()."""
from __future__ import annotations

import pytest

import reviews.classifier as clf_module
from reviews import SENTIMENTS, THEMES, classify


def test_empty_input_returns_empty_list():
    assert classify([]) == []


def test_output_schema_valid_labels_and_ordering():
    texts = [
        "Loved the masala dosa, fresh and tasty!",
        "Order arrived 80 minutes late",
        "The biryani was ice cold",
        "App crashed right after UPI payment",
    ]
    results = classify(texts)
    assert len(results) == len(texts)
    for item in results:
        assert set(item.keys()) == {"theme", "sentiment"}
        assert type(item["theme"]) is str and type(item["sentiment"]) is str
        assert item["theme"] in THEMES
        assert item["sentiment"] in SENTIMENTS

    assert [r["theme"] for r in results] == ["other", "late_delivery", "cold_food", "app_issue"]
    assert [r["sentiment"] for r in results] == ["positive", "negative", "negative", "negative"]


@pytest.mark.parametrize(
    "text,expected_theme,expected_sentiment",
    [
        ("Waited 75 minutes for my order to arrive", "late_delivery", "negative"),
        ("The paneer tikka arrived stone cold", "cold_food", "negative"),
        ("Ordered masala dosa but got plain fries instead", "wrong_item", "negative"),
        ("The delivery rider shouted at me at the gate", "rude_staff", "negative"),
        ("Delivery charge and platform fee are ridiculously expensive", "price", "negative"),
        ("App crashed during payment and refund still pending", "app_issue", "negative"),
    ],
)
def test_complaint_themes(text: str, expected_theme: str, expected_sentiment: str):
    got = classify([text])[0]
    assert got["theme"] == expected_theme
    assert got["sentiment"] == expected_sentiment


def test_positive_and_neutral_reviews():
    got = classify([
        "Amazing butter chicken and super fast delivery!",
        "It was okay, nothing extraordinary",
    ])
    assert got[0] == {"theme": "other", "sentiment": "positive"}
    assert got[1] == {"theme": "other", "sentiment": "neutral"}


def test_hinglish_reviews():
    got = classify([
        "khana bilkul thanda tha aur maza nahi aaya",
        "rider bahut rude tha yaar, bakwas service",
    ])
    assert got[0] == {"theme": "cold_food", "sentiment": "negative"}
    assert got[1] == {"theme": "rude_staff", "sentiment": "negative"}


def test_spelling_mistakes():
    got = classify([
        "delivry was verry latee today",
        "the momos were coldd and soggy",
    ])
    assert got[0]["theme"] == "late_delivery"
    assert got[0]["sentiment"] == "negative"
    assert got[1]["theme"] == "cold_food"
    assert got[1]["sentiment"] == "negative"


def test_emojis_carry_sentiment_signal():
    got = classify([
        "Best veg thali 😋🔥",
        "Terrible packaging and worst experience 😡🤬",
    ])
    assert got[0] == {"theme": "other", "sentiment": "positive"}
    assert got[1]["sentiment"] == "negative"


def test_sarcasm_is_classified_as_negative():
    got = classify([
        "Great job, only 90 minutes late 👏🙄",
        "Thanks for delivering freezing cold pizza 🙄",
    ])
    assert got[0]["theme"] == "late_delivery"
    assert got[0]["sentiment"] == "negative"
    assert got[1]["theme"] == "cold_food"
    assert got[1]["sentiment"] == "negative"


def test_negation_handling():
    got = classify([
        "Food was not hot at all and reached cold",
        "Update ke baad app khul hi nahi raha",
    ])
    assert got[0] == {"theme": "cold_food", "sentiment": "negative"}
    assert got[1] == {"theme": "app_issue", "sentiment": "negative"}


def test_multiple_complaints_prioritizes_complaint_and_negative_sentiment():
    got = classify([
        "The biryani was ice cold and delivery also took 70 minutes",
    ])[0]
    assert got["theme"] in {"cold_food", "late_delivery"}
    assert got["sentiment"] == "negative"


def test_batch_prediction_caches_models(monkeypatch):
    clf_module._MODEL_CACHE.clear()
    load_calls = 0
    original_load = clf_module.joblib.load

    def counting_load(path):
        nonlocal load_calls
        load_calls += 1
        return original_load(path)

    monkeypatch.setattr(clf_module.joblib, "load", counting_load)

    first = classify(["waited 60 minutes"])
    second = classify(["food was cold"])
    assert len(first) == 1 and len(second) == 1
    assert load_calls == 2  # Loaded theme + sentiment once, then reused from cache.


def test_missing_model_artifact_raises_clear_error(monkeypatch, tmp_path):
    clf_module._MODEL_CACHE.clear()
    monkeypatch.setattr(clf_module, "THEME_MODEL_PATH", tmp_path / "missing_theme.joblib")
    with pytest.raises(FileNotFoundError, match="train_models.py"):
        classify(["food was cold"])
    clf_module._MODEL_CACHE.clear()


def test_inference_works_without_reviews_csv(monkeypatch, tmp_path):
    monkeypatch.setattr(clf_module, "DATA", tmp_path / "nonexistent_reviews.csv")
    got = classify(["Loved the biryani 😋", "App crashed during payment"])
    assert got == [
        {"theme": "other", "sentiment": "positive"},
        {"theme": "app_issue", "sentiment": "negative"},
    ]


def test_uppercase_lowercase_short_long_duplicates_and_whitespace():
    assert classify(["", "   "]) == [
        {"theme": "other", "sentiment": "neutral"},
        {"theme": "other", "sentiment": "neutral"},
    ]

    texts = [
        "",
        "   ",
        "THE BIRYANI WAS ICE COLD",
        "the biryani was ice cold",
        "cold",
        "delivery took forever " * 25,
        "food was cold",
        "food was cold",
    ]
    got = classify(texts)
    assert len(got) == len(texts)
    assert got[0] == {"theme": "other", "sentiment": "neutral"}
    assert got[1] == {"theme": "other", "sentiment": "neutral"}
    assert got[2] == got[3] == {"theme": "cold_food", "sentiment": "negative"}
    assert got[4]["theme"] == "cold_food"
    assert got[5] == {"theme": "late_delivery", "sentiment": "negative"}
    assert got[6] == got[7]


def test_other_negative_taste_complaint_and_repeated_calls_deterministic():
    sample = [
        "Too much oil in the food",
        "App crashed during checkout",
        "Loved the dosa 😋",
    ]
    first = classify(sample)
    second = classify(sample)
    assert first == second
    assert all(r["theme"] in THEMES and r["sentiment"] in SENTIMENTS for r in first)
    assert first[0]["sentiment"] == "negative"


def test_large_batch_classification_consistency():
    base = [
        "Waited 90 minutes for delivery",
        "Biryani was ice cold",
        "Received wrong item in the bag",
        "Rider was rude at the door",
        "Overpriced delivery fee",
        "App crashed during payment",
        "Loved the paneer tikka 😋",
    ]
    batch = base * 75  # 525 reviews
    got = classify(batch)
    assert len(got) == 525
    assert all(item["theme"] in THEMES and item["sentiment"] in SENTIMENTS for item in got)
    assert got[:7] == got[7:14]


def test_preprocessing_and_model_helpers(tmp_path):
    from reviews.model import build_logreg_pipeline, build_nb_pipeline, load_model, save_model
    from reviews.preprocessing import normalize_for_grouping, preprocess_batch, preprocess_text
    from reviews.rules import RuleBasedClassifier

    assert normalize_for_grouping("  Good!!  ") == normalize_for_grouping("good")
    assert normalize_for_grouping("😡😡") == "😡😡"
    assert preprocess_text("") == ""
    assert "not" in preprocess_text("Rider wasn't polite")
    assert "coold" in preprocess_text("Food was coooold😡😡!!")
    assert len(preprocess_batch(["a", "b"])) == 2

    rule_preds = RuleBasedClassifier().fit(["x"]).predict([
        "waited 60 mins",
        "great, only 90 mins late 👏",
        "loved the dosa 😋",
        "ok ok",
    ])
    assert rule_preds[0] == {"theme": "late_delivery", "sentiment": "negative"}
    assert rule_preds[1]["sentiment"] == "negative"
    assert rule_preds[2] == {"theme": "other", "sentiment": "positive"}
    assert rule_preds[3]["sentiment"] == "neutral"

    train_x = ["cold food", "late delivery", "loved the food", "app crashed", "good pizza", "ok"] * 3
    train_y = ["cold_food", "late_delivery", "other", "app_issue", "other", "other"] * 3
    nb = build_nb_pipeline().fit(train_x, train_y)
    lr = build_logreg_pipeline(word_min_df=1, char_min_df=1).fit(train_x, train_y)
    from reviews.model import build_hybrid_logreg_pipeline
    hyb = build_hybrid_logreg_pipeline(word_min_df=1, char_min_df=1).fit(train_x, train_y)
    assert len(nb.predict(["cold food"])) == 1
    assert len(hyb.predict(["cold food"])) == 1
    saved = save_model(lr, tmp_path / "mini.joblib")
    reloaded = load_model(saved)
    assert list(reloaded.predict(["app crashed"])) == ["app_issue"]


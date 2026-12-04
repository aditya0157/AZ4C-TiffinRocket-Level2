"""Comprehensive deterministic tests for reviews.weekly_report()."""
from __future__ import annotations

import copy

import reviews.classifier as clf_module
from reviews import weekly_report


def _rev(day: str, text: str, theme: str = "", sentiment: str = "") -> dict:
    row = {"date": day, "text": text}
    if theme != "":
        row["theme"] = theme
    if sentiment != "":
        row["sentiment"] = sentiment
    return row


def test_empty_review_list():
    assert weekly_report([], "2026-10-05") == []


def test_empty_weekly_report_when_no_qualifying_complaints():
    reviews = [
        _rev("2026-10-05", "Loved the biryani", "other", "positive"),
        _rev("2026-10-06", "Ok ok", "other", "neutral"),
        _rev("2026-10-07", "Too salty", "other", "negative"),
        _rev("2026-10-08", "Slightly delayed", "late_delivery", "neutral"),
    ]
    assert weekly_report(reviews, "2026-10-05") == []


def test_first_day_and_seventh_day_inclusion():
    reviews = [
        _rev("2026-10-05", "day 1 cold", "cold_food", "negative"),
        _rev("2026-10-11", "day 7 cold", "cold_food", "negative"),
    ]
    got = weekly_report(reviews, "2026-10-05")
    assert got == [{"theme": "cold_food", "count": 2, "example": "day 1 cold"}]


def test_eighth_day_and_before_week_start_exclusion():
    reviews = [
        _rev("2026-10-04", "before week", "price", "negative"),
        _rev("2026-10-06", "in week", "cold_food", "negative"),
        _rev("2026-10-12", "day 8 after week", "price", "negative"),
    ]
    got = weekly_report(reviews, "2026-10-05")
    assert got == [{"theme": "cold_food", "count": 1, "example": "in week"}]


def test_positive_neutral_and_other_exclusions():
    reviews = [
        _rev("2026-10-05", "nice app", "app_issue", "positive"),
        _rev("2026-10-06", "bit pricey", "price", "neutral"),
        _rev("2026-10-07", "too spicy", "other", "negative"),
        _rev("2026-10-08", "rude rider", "rude_staff", "negative"),
    ]
    got = weekly_report(reviews, "2026-10-05")
    assert got == [{"theme": "rude_staff", "count": 1, "example": "rude rider"}]


def test_existing_labels_preserved_without_reclassifying(monkeypatch):
    def fail_if_called(texts):
        raise AssertionError("classify() should not be called when labels already exist")

    monkeypatch.setattr(clf_module, "classify", fail_if_called)

    # Deliberately give text mentioning cold food while labelled wrong_item/negative
    reviews = [
        {"date": "2026-10-05", "text": "food was cold", "theme": "wrong_item", "sentiment": "negative"},
    ]
    got = weekly_report(reviews, "2026-10-05")
    assert got == [{"theme": "wrong_item", "count": 1, "example": "food was cold"}]


def test_missing_and_partially_missing_labels_classified_in_single_batch(monkeypatch):
    calls: list[list[str]] = []

    def fake_classify(texts: list[str]) -> list[dict]:
        calls.append(list(texts))
        mapping = {
            "missing both": {"theme": "cold_food", "sentiment": "negative"},
            "missing sentiment": {"theme": "cold_food", "sentiment": "negative"},
            "missing theme": {"theme": "price", "sentiment": "negative"},
            "out of week unlabelled": {"theme": "app_issue", "sentiment": "negative"},
        }
        return [mapping[t] for t in texts]

    monkeypatch.setattr(clf_module, "classify", fake_classify)

    reviews = [
        {"date": "2026-10-04", "text": "out of week unlabelled"},
        {"date": "2026-10-06", "text": "missing both", "theme": "", "sentiment": ""},
        {"date": "2026-10-05", "text": "missing sentiment", "theme": "late_delivery", "sentiment": ""},
        {"date": "2026-10-07", "text": "missing theme", "theme": "", "sentiment": "negative"},
        {"date": "2026-10-08", "text": "already labelled", "theme": "app_issue", "sentiment": "negative"},
    ]

    got = weekly_report(reviews, "2026-10-05")
    assert len(calls) == 1  # Single batch call only
    assert calls[0] == ["missing both", "missing sentiment", "missing theme"]
    assert got == [
        {"theme": "cold_food", "count": 2, "example": "missing sentiment"},
        {"theme": "app_issue", "count": 1, "example": "already labelled"},
        {"theme": "price", "count": 1, "example": "missing theme"},
    ]


def test_descending_count_sorting_and_more_than_three_themes():
    reviews = [
        _rev("2026-10-05", "late 1", "late_delivery", "negative"),
        _rev("2026-10-06", "late 2", "late_delivery", "negative"),
        _rev("2026-10-07", "late 3", "late_delivery", "negative"),
        _rev("2026-10-08", "late 4", "late_delivery", "negative"),
        _rev("2026-10-05", "cold 1", "cold_food", "negative"),
        _rev("2026-10-06", "cold 2", "cold_food", "negative"),
        _rev("2026-10-07", "cold 3", "cold_food", "negative"),
        _rev("2026-10-05", "wrong 1", "wrong_item", "negative"),
        _rev("2026-10-06", "wrong 2", "wrong_item", "negative"),
        _rev("2026-10-05", "price 1", "price", "negative"),
    ]
    got = weekly_report(reviews, "2026-10-05")
    assert len(got) == 3
    assert [g["theme"] for g in got] == ["late_delivery", "cold_food", "wrong_item"]
    assert [g["count"] for g in got] == [4, 3, 2]


def test_alphabetical_tie_breaking():
    reviews = [
        _rev("2026-10-05", "wrong", "wrong_item", "negative"),
        _rev("2026-10-05", "rude", "rude_staff", "negative"),
        _rev("2026-10-05", "cold", "cold_food", "negative"),
        _rev("2026-10-05", "app", "app_issue", "negative"),
    ]
    got = weekly_report(reviews, "2026-10-05")
    assert [g["theme"] for g in got] == ["app_issue", "cold_food", "rude_staff"]


def test_fewer_than_three_themes():
    reviews = [
        _rev("2026-10-05", "p1", "price", "negative"),
        _rev("2026-10-06", "p2", "price", "negative"),
    ]
    got = weekly_report(reviews, "2026-10-05")
    assert got == [{"theme": "price", "count": 2, "example": "p1"}]


def test_earliest_date_and_same_date_input_order_for_example():
    reviews = [
        _rev("2026-10-07", "later date", "late_delivery", "negative"),
        _rev("2026-10-05", "earliest first in list", "late_delivery", "negative"),
        _rev("2026-10-05", "earliest second in list", "late_delivery", "negative"),
    ]
    got = weekly_report(reviews, "2026-10-05")
    assert got == [{"theme": "late_delivery", "count": 3, "example": "earliest first in list"}]


def test_input_reviews_are_not_mutated(monkeypatch):
    monkeypatch.setattr(
        clf_module,
        "classify",
        lambda texts: [{"theme": "price", "sentiment": "negative"} for _ in texts],
    )
    reviews = [
        {"date": "2026-10-05", "text": "overpriced"},
        {"date": "2026-10-06", "text": "cold", "theme": "cold_food", "sentiment": "negative"},
    ]
    snapshot = copy.deepcopy(reviews)
    _ = weekly_report(reviews, "2026-10-05")
    assert reviews == snapshot


def test_unsorted_input_reviews_selects_earliest_date_then_first_input_order():
    reviews = [
        _rev("2026-10-09", "day 5", "cold_food", "negative"),
        _rev("2026-10-06", "day 2 second in list", "cold_food", "negative"),
        _rev("2026-10-05", "day 1 first", "cold_food", "negative"),
        _rev("2026-10-05", "day 1 second", "cold_food", "negative"),
    ]
    got = weekly_report(reviews, "2026-10-05")
    assert got == [{"theme": "cold_food", "count": 4, "example": "day 1 first"}]


def test_invalid_week_start_raises_value_error():
    import pytest

    for bad in ("2026/10/05", "2026-02-30", "not-a-date", "20261005"):
        with pytest.raises(ValueError):
            weekly_report([], bad)


def test_none_text_in_review_is_handled_safely(monkeypatch):
    monkeypatch.setattr(
        clf_module,
        "classify",
        lambda texts: [{"theme": "other", "sentiment": "neutral"} for _ in texts],
    )
    reviews = [
        {"date": "2026-10-05", "text": None},
        {"date": "2026-10-06", "text": "cold biryani", "theme": "cold_food", "sentiment": "negative"},
    ]
    got = weekly_report(reviews, "2026-10-05")
    assert got == [{"theme": "cold_food", "count": 1, "example": "cold biryani"}]

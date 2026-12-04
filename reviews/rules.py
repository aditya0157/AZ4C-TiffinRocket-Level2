"""Approach A: Keyword and rule-based theme & sentiment classifier.

Handles English and Hinglish cues, negation, common spelling mistakes,
emojis, sarcasm (positive framing around an active complaint), and
multi-complaint prioritization (first and most prominent complaint).
"""
from __future__ import annotations

import re

from reviews.preprocessing import preprocess_text

# Phrases indicating positive satisfaction about delivery/temp/price/app rather than complaints.
_PRAISE_GUARDS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(super\s+fast|fast\s+delivery|quick\s+delivery|on\s+time|before\s+time|not\s+late|no\s+delay)\b"),
    re.compile(r"\b(piping\s+hot|hot\s+food|fresh\s+and\s+hot|still\s+hot|not\s+cold|was\s+hot)\b"),
    re.compile(r"\b(polite\s+rider|friendly\s+rider|helpful\s+support|kind\s+staff|not\s+rude)\b"),
    re.compile(r"\b(worth\s+every\s+penny|great\s+value|value\s+for\s+money|affordable|reasonable\s+price)\b"),
    re.compile(r"\b(smooth\s+app|app\s+works\s+great|easy\s+to\s+order|no\s+app\s+issue)\b"),
)

# Theme keyword patterns covering English, Hinglish, and common spelling variants.
THEME_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "late_delivery": (
        re.compile(r"\b(late|delay|delayed|delayd|delivry\s+took|forever|slow\s+delivery|super\s+slow)\b"),
        re.compile(r"\b(wait|waited|waiting|still\s+waiting|kitna\s+late|bahut\s+late|der\s+se|time\s+laga)\b"),
        re.compile(r"\b(took\s+\d+\s*(min|mins|minute|minutes|hr|hrs|hour|hours)|after\s+\d+\s*(min|mins|minute|minutes))\b"),
        re.compile(r"\b(\d+\s*(mins?|minutes?|hrs?|hours?)\s*(late|delay|delayed|today))\b"),
        re.compile(r"\b(roaming\s+around|tracking\s+showed|never\s+arrived|reached\s+after|dinner\s+time)\b"),
    ),
    "cold_food": (
        re.compile(r"\b(cold|coold|ice\s+cold|stone\s+cold|freezing|lukewarm|not\s+hot|not\s+warm|reheat)\b"),
        re.compile(r"\b(thanda|thandi|bilkul\s+thanda|garam\s+nahi|garam\s+nhi|limp|soggy\s+and\s+cold)\b"),
    ),
    "wrong_item": (
        re.compile(r"\b(wrong|wrng|missing|missng|incomplete|forgot|left\s+out|someone\s+else|somenoe\s+else)\b"),
        re.compile(r"\b(ordered\s+.+?\s+got|instead\s+of|sent\s+something\s+else|half\s+the\s+order|no\s+cutlery)\b"),
        re.compile(r"\b(galat|kuch\s+aur\s+bhej|item\s+kam|nahi\s+bheja|nhi\s+bheja|spilled|leaked)\b"),
    ),
    "rude_staff": (
        re.compile(r"\b(rude|rudely|shouted|yelled|screamed|arrogant|impolite|disrespectful|attitude)\b"),
        re.compile(r"\b(misbehav\w*|abusive|argued|hung\s+up|refused\s+to\s+deliver|come\s+down\s+\d+\s+floors)\b"),
        re.compile(r"\b(batameez|badtameez|tameez|rider\s+was\s+bad|support\s+didn\s*t\s+help|useless\s+support)\b"),
    ),
    "price": (
        re.compile(r"\b(price|prices|pricey|overpriced|expensive|expnsive|costly|overcharged|hidden\s+charges?)\b"),
        re.compile(r"\b(delivery\s+fee|delivery\s+charge|packaging\s+charge|platform\s+fee|surge\s+fee|gst)\b"),
        re.compile(r"\b(not\s+worth|waste\s+of\s+money|loot|paisa\s+barbaad|paise\s+barbaad|mehenga|mahanga|zyada\s+charge)\b"),
        re.compile(r"\b(rs\.?\s*\d+|₹\s*\d+)\s*(fee|charge|delivery|extra)?\b"),
    ),
    "app_issue": (
        re.compile(r"\b(app|crash|crashed|crashing|crasht|bug|glitch|hang|hung|freeze|froze)\b"),
        re.compile(r"\b(payment|deducted|debited|failed|otp|login|logout|checkout|cart|track\w*\s+broken)\b"),
        re.compile(r"\b(coupon|promo\s*code|discount\s+not\s+applied|refund|refunded|khul\s+hi\s+nahi|nahi\s+khul)\b"),
    ),
}

_STRONG_NEGATIVE_RE = re.compile(
    r"\b(worst|pathetic|terrible|horrible|awful|disappointed|disgusting|useless|unacceptable|"
    r"never\s+ordering|1\s*star|one\s*star|trash|garbage|bakwas|bekar|ghatiya|wahiyat|barbaad|cheat)\b"
)
_MILD_NEGATIVE_RE = re.compile(
    r"\b(bad|poor|slow|cold|thanda|late|delay|delayed|rude|shouted|yelled|wrong|missing|galat|"
    r"expensive|overpriced|pricey|crash|crashed|deducted|failed|hang|bug|oily|stale|salty|spicy|tasteless)\b"
)
_STRONG_POSITIVE_RE = re.compile(
    r"\b(love|loved|loving|amazing|awesome|excellent|fantastic|brilliant|delicious|yummy|tasty|"
    r"best|super|wonderful|recommended|10/10|5\s*star|five\s*star|badiya|badhiya|mast|shandaar|go-to)\b"
)
_MILD_POSITIVE_RE = re.compile(
    r"\b(good|nice|great|happy|fresh|hot|fast|quick|polite|worth|thanks|thank|well\s+done)\b"
)
_NEUTRAL_RE = re.compile(
    r"\b(ok|okay|fine|average|decent|alright|so-so|so\s+so|nothing\s+special|theek|thik|manageable)\b"
)
_MITIGATOR_RE = re.compile(
    r"\b(bit|a\s+bit|little|a\s+little|slightly|somewhat|but\s+ok|but\s+okay|but\s+fine|but\s+refunded|otherwise\s+ok)\b"
)
_NEGATED_POSITIVE_RE = re.compile(
    r"\b(not|no|never|nahi|nhi)\s+(good|great|nice|hot|warm|fresh|tasty|worth|happy|fast|polite|working)\b"
)
_NEGATED_NEGATIVE_RE = re.compile(r"\b(not\s+bad|no\s+issue|no\s+problem|no\s+complaints?)\b")

_POS_EMOJIS = set("😋😍🔥❤️👍🥳🤩😊💯👌🙌")
_NEG_EMOJIS = set("😡🤬😞😤😒👎🤮💔😭😫😠")
_SARCASM_EMOJIS = set("🙄👏😒")


def _remove_praise_guards(cleaned: str) -> str:
    """Mask positive theme-word phrases so they do not trigger complaint themes."""
    masked = cleaned
    for pat in _PRAISE_GUARDS:
        masked = pat.sub(" ", masked)
    return masked


def predict_theme_rule(text: str) -> str:
    """Predict a single theme using keyword counts and earliest-mention tie-breaking."""
    cleaned = preprocess_text(text)
    if not cleaned:
        return "other"

    searchable = _remove_praise_guards(cleaned)
    best_theme = "other"
    best_score: tuple[int, int] = (0, 0)

    for theme, patterns in THEME_PATTERNS.items():
        match_count = 0
        earliest_pos = len(searchable) + 1
        for pat in patterns:
            for m in pat.finditer(searchable):
                match_count += 1
                if m.start() < earliest_pos:
                    earliest_pos = m.start()
        if match_count > 0:
            # Prefer higher count, then earlier occurrence in the review text.
            candidate = (match_count, -earliest_pos)
            if candidate > best_score:
                best_score = candidate
                best_theme = theme

    return best_theme


def predict_sentiment_rule(text: str, predicted_theme: str | None = None) -> str:
    """Predict sentiment with handling for negations, emojis, mitigators, and sarcasm."""
    cleaned = preprocess_text(text)
    if not cleaned:
        return "neutral"

    theme = predicted_theme if predicted_theme is not None else predict_theme_rule(text)
    raw_chars = set(text)
    pos_emoji_hits = sum(text.count(e) for e in _POS_EMOJIS)
    neg_emoji_hits = sum(text.count(e) for e in _NEG_EMOJIS)
    has_sarcasm_emoji = bool(raw_chars & _SARCASM_EMOJIS)

    negated_pos = len(_NEGATED_POSITIVE_RE.findall(cleaned))
    negated_neg = len(_NEGATED_NEGATIVE_RE.findall(cleaned))

    strong_neg = len(_STRONG_NEGATIVE_RE.findall(cleaned))
    mild_neg = len(_MILD_NEGATIVE_RE.findall(cleaned))
    strong_pos = len(_STRONG_POSITIVE_RE.findall(cleaned))
    mild_pos = len(_MILD_POSITIVE_RE.findall(cleaned))
    neutral_hits = len(_NEUTRAL_RE.findall(cleaned))
    mitigator_hits = len(_MITIGATOR_RE.findall(cleaned))

    # Sarcasm check: positive praise alongside an active problem theme or sarcasm emoji.
    has_problem_theme = theme != "other"
    if has_problem_theme and (strong_pos > 0 or mild_pos > 0 or has_sarcasm_emoji):
        if strong_neg == 0 and neg_emoji_hits == 0 and mitigator_hits > 0 and neutral_hits > 0:
            return "neutral"
        if strong_neg == 0 and neg_emoji_hits == 0 and "but" in cleaned and neutral_hits > 0:
            return "neutral"
        return "negative"

    if has_sarcasm_emoji and (has_problem_theme or mild_neg > 0 or strong_neg > 0):
        return "negative"

    # Borderline mitigated complaints (e.g. "bit pricey", "one item missing but they refunded").
    if (mitigator_hits > 0 or neutral_hits > 0) and strong_neg == 0 and neg_emoji_hits == 0:
        if has_problem_theme or mild_neg > 0:
            return "neutral"

    neg_score = strong_neg * 2.5 + mild_neg * 1.2 + neg_emoji_hits * 2.0 + negated_pos * 1.8
    pos_score = strong_pos * 2.0 + mild_pos * 1.0 + pos_emoji_hits * 1.8 + negated_neg * 1.0

    # Reduce positive score when positive words were negated.
    pos_score = max(0.0, pos_score - negated_pos * 1.2)

    if has_problem_theme and pos_score == 0 and neutral_hits == 0 and mitigator_hits == 0:
        return "negative"

    if neg_score > pos_score and neg_score >= 1.0:
        return "negative"
    if pos_score > neg_score and pos_score >= 1.0 and not has_problem_theme:
        return "positive"
    if neutral_hits > 0 or (pos_score == 0 and neg_score == 0):
        return "neutral"
    return "negative" if neg_score >= pos_score else "positive"


class RuleBasedClassifier:
    """Scikit-learn-like wrapper around keyword theme and rule sentiment logic."""

    def fit(self, texts: list[str], y: list[str] | None = None) -> "RuleBasedClassifier":
        """No-op fit for interface symmetry with statistical classifiers."""
        return self

    def predict(self, texts: list[str]) -> list[dict[str, str]]:
        """Return [{"theme": ..., "sentiment": ...}, ...] for input texts."""
        results: list[dict[str, str]] = []
        for text in texts:
            theme = predict_theme_rule(text)
            sentiment = predict_sentiment_rule(text, predicted_theme=theme)
            results.append({"theme": theme, "sentiment": sentiment})
        return results

"""Exploratory Data Analysis (EDA) for the TiffinRocket customer reviews dataset.

Inspects dataset dimensions, missing values, label coverage, duplicates,
class distributions, weekly volumes, text lengths, difficult review patterns,
and saves summary visualizations under outputs/eda/.
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tiffinrocket_mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reviews.classifier import DATA, SENTIMENTS, THEMES

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda"

HINGLISH_MARKERS = {
    "hai", "tha", "thi", "nahi", "nhi", "bahut", "bohot", "bilkul",
    "thanda", "garam", "khana", "yaar", "bhai", "paisa", "paise", "bekar",
    "bakwas", "badiya", "badhiya", "mast", "kya", "kitna", "mein", "kar",
    "kiya", "diya", "gaya", "aaya", "raha", "hua", "acha", "achha", "thik",
    "theek", "zyada", "jyada", "kam", "galat", "sahi", "sab", "kuch",
    "lagta", "laga", "liye", "lekin", "aur", "bhi", "mat", "karde", "krdo",
}

THEME_CUES = {
    "late_delivery": re.compile(r"\b(late|delay|delayed|wait|waited|mins?|minutes|hours?|slow|forever|tracking)\b", re.I),
    "cold_food": re.compile(r"\b(cold|thanda|freezing|ice|lukewarm|reheat|warm)\b", re.I),
    "wrong_item": re.compile(r"\b(wrong|missing|galat|instead|forgot|incomplete|item|spill|spilled)\b", re.I),
    "rude_staff": re.compile(r"\b(rude|shouted|yelled|arrogant|misbehav|attitude|impolite|behavior|behaviour)\b", re.I),
    "price": re.compile(r"\b(price|expensive|overpriced|charge|charges|fee|fees|costly|paisa|paise|money|worth|loot)\b", re.I),
    "app_issue": re.compile(r"\b(app|crash|crashed|bug|payment|deducted|coupon|refund|otp|login|glitch|hang)\b", re.I),
}

POSITIVE_CUE_RE = re.compile(r"\b(great|awesome|amazing|love|loved|best|nice|wow|fantastic|brilliant|thanks|thank)\b", re.I)


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for duplicate detection."""
    return re.sub(r"\s+", " ", text.strip().lower())


def load_dataframe(csv_path: Path = DATA) -> pd.DataFrame:
    """Load the dataset without converting empty strings to NaN."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Run `python data/generate.py --me YOUR_EMAIL` first."
        )
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    return df


def analyze_basic_structure(df: pd.DataFrame) -> dict:
    """Compute shape, column names, missingness, and label coverage."""
    has_theme = df["theme"].str.strip() != ""
    has_sentiment = df["sentiment"].str.strip() != ""
    fully_labelled = has_theme & has_sentiment
    partially_labelled = has_theme ^ has_sentiment
    unlabelled = (~has_theme) & (~has_sentiment)

    invalid_themes = sorted(set(df.loc[has_theme, "theme"]) - set(THEMES))
    invalid_sentiments = sorted(set(df.loc[has_sentiment, "sentiment"]) - set(SENTIMENTS))

    blank_counts = {col: int((df[col].str.strip() == "").sum()) for col in df.columns}
    duplicate_ids = int(df["review_id"].duplicated().sum())

    return {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "columns": list(df.columns),
        "fully_labelled": int(fully_labelled.sum()),
        "partially_labelled": int(partially_labelled.sum()),
        "unlabelled": int(unlabelled.sum()),
        "invalid_themes": invalid_themes,
        "invalid_sentiments": invalid_sentiments,
        "blank_counts": blank_counts,
        "duplicate_ids": duplicate_ids,
    }


def analyze_duplicates(df: pd.DataFrame) -> dict:
    """Analyze exact and normalized duplicate review texts and label consistency."""
    exact_dups = int(df["text"].duplicated().sum())
    norm_series = df["text"].map(normalize_text)
    norm_dups = int(norm_series.duplicated().sum())

    labelled = df[(df["theme"].str.strip() != "") & (df["sentiment"].str.strip() != "")].copy()
    labelled["norm_text"] = labelled["text"].map(normalize_text)
    labelled_exact_dups = int(labelled["text"].duplicated().sum())
    labelled_norm_dups = int(labelled["norm_text"].duplicated().sum())

    grouped = labelled.groupby("norm_text").agg(
        count=("review_id", "count"),
        unique_themes=("theme", "nunique"),
        unique_sentiments=("sentiment", "nunique"),
    )
    repeated_groups = grouped[grouped["count"] > 1]
    conflicting_labels = repeated_groups[
        (repeated_groups["unique_themes"] > 1) | (repeated_groups["unique_sentiments"] > 1)
    ]

    return {
        "exact_duplicate_texts_all": exact_dups,
        "normalized_duplicate_texts_all": norm_dups,
        "unique_normalized_texts_all": int(norm_series.nunique()),
        "exact_duplicate_texts_labelled": labelled_exact_dups,
        "normalized_duplicate_texts_labelled": labelled_norm_dups,
        "repeated_labelled_text_groups": int(len(repeated_groups)),
        "conflicting_labelled_text_groups": int(len(conflicting_labels)),
    }


def analyze_weekly_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Group dates into 7-day windows starting from the earliest review date."""
    dates = pd.to_datetime(df["date"], format="%Y-%m-%d")
    min_date = dates.min()
    week_idx = ((dates - min_date).dt.days // 7)
    week_start = (min_date + pd.to_timedelta(week_idx * 7, unit="D")).dt.strftime("%Y-%m-%d")
    week_end = (min_date + pd.to_timedelta(week_idx * 7 + 6, unit="D")).dt.strftime("%Y-%m-%d")

    is_labelled = (df["theme"].str.strip() != "") & (df["sentiment"].str.strip() != "")
    temp = pd.DataFrame({
        "week_idx": week_idx,
        "week_start": week_start,
        "week_end": week_end,
        "is_labelled": is_labelled,
    })
    summary = (
        temp.groupby(["week_idx", "week_start", "week_end"], as_index=False)
        .agg(total=("is_labelled", "count"), labelled=("is_labelled", "sum"))
    )
    summary["unlabelled"] = summary["total"] - summary["labelled"]
    return summary


def analyze_text_lengths(df: pd.DataFrame) -> dict:
    """Compute character and word length summary statistics."""
    char_len = df["text"].str.len()
    word_len = df["text"].str.split().str.len()

    def stats(series: pd.Series) -> dict:
        return {
            "min": int(series.min()),
            "p25": float(series.quantile(0.25)),
            "median": float(series.median()),
            "mean": round(float(series.mean()), 2),
            "p95": float(series.quantile(0.95)),
            "max": int(series.max()),
        }

    return {
        "char_length": stats(char_len),
        "word_count": stats(word_len),
        "short_reviews_le_3_words": int((word_len <= 3).sum()),
        "short_reviews_le_15_chars": int((char_len <= 15).sum()),
    }


def detect_difficult_patterns(df: pd.DataFrame) -> dict:
    """Count and sample challenging linguistic patterns across the dataset."""
    texts = df["text"]
    word_lists = texts.str.lower().str.findall(r"[a-z]+")

    has_hinglish = word_lists.map(lambda words: any(w in HINGLISH_MARKERS for w in words))
    has_non_ascii = texts.map(lambda t: any(ord(ch) > 127 for ch in t))
    has_digits = texts.str.contains(r"\d", regex=True)

    matched_themes = texts.map(
        lambda t: [theme for theme, pattern in THEME_CUES.items() if pattern.search(t)]
    )
    multi_cue = matched_themes.map(lambda hits: len(hits) >= 2)
    potential_sarcasm = texts.map(
        lambda t: bool(POSITIVE_CUE_RE.search(t))
        and (
            any(pat.search(t) for pat in THEME_CUES.values())
            or any(em in t for em in ("🙄", "👏", "😒", "😤", "💀"))
        )
    )

    labelled = df[(df["theme"].str.strip() != "") & (df["sentiment"].str.strip() != "")].copy()
    suspect_rows = []
    for _, row in labelled.iterrows():
        text = row["text"]
        theme = row["theme"]
        sentiment = row["sentiment"]
        cues = [t for t, pat in THEME_CUES.items() if pat.search(text)]
        if theme == "other" and len(cues) == 1 and sentiment == "negative":
            suspect_rows.append((row["review_id"], theme, sentiment, f"cue={cues[0]}", text))
        elif theme in THEME_CUES and sentiment == "positive" and not POSITIVE_CUE_RE.search(text):
            suspect_rows.append((row["review_id"], theme, sentiment, "problem_theme_positive", text))

    def sample_rows(mask: pd.Series, limit: int = 4) -> list[dict]:
        subset = df[mask].head(limit)
        return [
            {
                "review_id": r["review_id"],
                "theme": r["theme"] or "<unlabelled>",
                "sentiment": r["sentiment"] or "<unlabelled>",
                "text": r["text"],
            }
            for _, r in subset.iterrows()
        ]

    return {
        "counts": {
            "hinglish_marker_reviews": int(has_hinglish.sum()),
            "non_ascii_or_emoji_reviews": int(has_non_ascii.sum()),
            "contains_numbers": int(has_digits.sum()),
            "multi_theme_cue_reviews": int(multi_cue.sum()),
            "potential_sarcasm_reviews": int(potential_sarcasm.sum()),
            "suspect_label_candidates": int(len(suspect_rows)),
        },
        "examples": {
            "short": sample_rows(texts.str.split().str.len() <= 3),
            "hinglish": sample_rows(has_hinglish),
            "emoji_or_non_ascii": sample_rows(has_non_ascii),
            "multi_cue": sample_rows(multi_cue),
            "potential_sarcasm": sample_rows(potential_sarcasm),
            "suspect_labels": [
                {"review_id": rid, "theme": th, "sentiment": se, "reason": rs, "text": tx}
                for rid, th, se, rs, tx in suspect_rows[:5]
            ],
        },
    }


def save_visualizations(
    df: pd.DataFrame,
    weekly_df: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> list[Path]:
    """Generate and save clean summary plots for EDA."""
    output_dir.mkdir(parents=True, exist_ok=True)
    labelled = df[(df["theme"].str.strip() != "") & (df["sentiment"].str.strip() != "")]
    saved_paths: list[Path] = []

    # 1. Theme distribution
    theme_counts = labelled["theme"].value_counts().reindex(THEMES, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(theme_counts.index, theme_counts.values, color="#2563eb", edgecolor="#1e3a8a")
    ax.set_title("Labelled Theme Distribution (n = {})".format(len(labelled)))
    ax.set_xlabel("Theme")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=25)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    p1 = output_dir / "theme_distribution.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Sentiment distribution
    sent_counts = labelled["sentiment"].value_counts().reindex(SENTIMENTS, fill_value=0)
    colors = ["#16a34a", "#dc2626", "#64748b"]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(sent_counts.index, sent_counts.values, color=colors)
    ax.set_title("Labelled Sentiment Distribution (n = {})".format(len(labelled)))
    ax.set_xlabel("Sentiment")
    ax.set_ylabel("Count")
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{int(h)}", (bar.get_x() + bar.get_width() / 2, h),
                    ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    p2 = output_dir / "sentiment_distribution.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Weekly review volume (labelled vs unlabelled)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x_labels = [f"W{int(r.week_idx) + 1}\n({r.week_start})" for r in weekly_df.itertuples()]
    ax.bar(x_labels, weekly_df["labelled"], label="Labelled", color="#2563eb")
    ax.bar(x_labels, weekly_df["unlabelled"], bottom=weekly_df["labelled"], label="Unlabelled", color="#cbd5e1")
    ax.set_title("Weekly Review Volume (Labelled vs Unlabelled)")
    ax.set_ylabel("Review Count")
    ax.legend()
    for idx, r in enumerate(weekly_df.itertuples()):
        ax.annotate(f"{int(r.total)}", (idx, r.total), ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    p3 = output_dir / "weekly_volume.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Text length distribution (characters & words)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(df["text"].str.len(), bins=25, color="#0ea5e9", edgecolor="white")
    axes[0].set_title("Review Length (Characters)")
    axes[0].set_xlabel("Characters")
    axes[0].set_ylabel("Frequency")

    axes[1].hist(df["text"].str.split().str.len(), bins=20, color="#8b5cf6", edgecolor="white")
    axes[1].set_title("Review Length (Words)")
    axes[1].set_xlabel("Words")
    axes[1].set_ylabel("Frequency")
    fig.tight_layout()
    p4 = output_dir / "text_length_distribution.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved_paths.append(p4)

    return saved_paths


def print_report(df: pd.DataFrame, saved_plots: list[Path]) -> None:
    """Print a clean, structured EDA report to stdout."""
    struct = analyze_basic_structure(df)
    dups = analyze_duplicates(df)
    weekly = analyze_weekly_counts(df)
    lengths = analyze_text_lengths(df)
    patterns = detect_difficult_patterns(df)

    labelled = df[(df["theme"].str.strip() != "") & (df["sentiment"].str.strip() != "")]

    print("=" * 72)
    print("TIFFINROCKET DATASET - EXPLORATORY DATA ANALYSIS")
    print("=" * 72)

    print("\n1. DATASET STRUCTURE & MISSING VALUES")
    print(f"  Shape               : {struct['rows']} rows x {struct['cols']} columns")
    print(f"  Columns             : {struct['columns']}")
    print(f"  Fully labelled      : {struct['fully_labelled']} ({struct['fully_labelled'] / struct['rows']:.1%})")
    print(f"  Partially labelled  : {struct['partially_labelled']}")
    print(f"  Unlabelled          : {struct['unlabelled']} ({struct['unlabelled'] / struct['rows']:.1%})")
    print(f"  Blank counts        : {struct['blank_counts']}")
    print(f"  Duplicate review_id : {struct['duplicate_ids']}")
    print(f"  Invalid themes      : {struct['invalid_themes']}")
    print(f"  Invalid sentiments  : {struct['invalid_sentiments']}")

    print("\n2. DUPLICATE TEXT ANALYSIS")
    for k, v in dups.items():
        print(f"  {k:<36}: {v}")

    print("\n3. THEME DISTRIBUTION (LABELLED)")
    t_counts = labelled["theme"].value_counts().reindex(THEMES, fill_value=0)
    for theme, cnt in t_counts.items():
        print(f"  {theme:<16}: {cnt:>4} ({cnt / len(labelled):>5.1%})")
    print(f"  Imbalance ratio (max/min): {t_counts.max() / max(1, t_counts.min()):.2f}x")

    print("\n4. SENTIMENT DISTRIBUTION (LABELLED)")
    s_counts = labelled["sentiment"].value_counts().reindex(SENTIMENTS, fill_value=0)
    for sent, cnt in s_counts.items():
        print(f"  {sent:<16}: {cnt:>4} ({cnt / len(labelled):>5.1%})")
    print(f"  Imbalance ratio (max/min): {s_counts.max() / max(1, s_counts.min()):.2f}x")

    print("\n5. THEME x SENTIMENT CROSS-TABULATION (LABELLED)")
    ct = pd.crosstab(labelled["theme"], labelled["sentiment"]).reindex(index=THEMES, columns=SENTIMENTS, fill_value=0)
    print(ct.to_string())

    print("\n6. WEEKLY REVIEW COUNTS")
    print(f"  Date range: {df['date'].min()} to {df['date'].max()}")
    for row in weekly.itertuples():
        print(
            f"  Week {int(row.week_idx) + 1} ({row.week_start} to {row.week_end}): "
            f"total={row.total:>4}, labelled={row.labelled:>3}, unlabelled={row.unlabelled:>3}"
        )

    print("\n7. TEXT LENGTH DISTRIBUTION")
    print(f"  Char length : {lengths['char_length']}")
    print(f"  Word count  : {lengths['word_count']}")
    print(f"  <= 3 words  : {lengths['short_reviews_le_3_words']}")
    print(f"  <= 15 chars : {lengths['short_reviews_le_15_chars']}")

    print("\n8. DIFFICULT PATTERNS & POTENTIAL DATA QUALITY ISSUES")
    for k, v in patterns["counts"].items():
        print(f"  {k:<32}: {v}")

    for category, items in patterns["examples"].items():
        print(f"\n  Examples - {category}:")
        for item in items:
            extra = f" [{item['reason']}]" if "reason" in item else ""
            print(f"    {item['review_id']} ({item['theme']} / {item['sentiment']}){extra}: {item['text']}")

    print("\n9. VISUALIZATIONS SAVED")
    for p in saved_plots:
        print(f"  - {p.relative_to(PROJECT_ROOT)}")


def main() -> None:
    df = load_dataframe()
    weekly_df = analyze_weekly_counts(df)
    saved_plots = save_visualizations(df, weekly_df)
    print_report(df, saved_plots)


if __name__ == "__main__":
    main()

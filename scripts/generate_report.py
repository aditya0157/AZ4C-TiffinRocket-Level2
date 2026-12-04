"""Generate weekly top-3 customer complaint reports across all weeks in the dataset.

Usage:
    python scripts/generate_report.py
"""
from __future__ import annotations

import json
import sys
from datetime import date, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reviews import load_reviews, weekly_report

OUTPUT_JSON = PROJECT_ROOT / "outputs" / "weekly_reports.json"


def compute_week_ranges(rows: list[dict]) -> list[tuple[date, date]]:
    """Determine contiguous 7-day periods spanning from earliest to latest review date."""
    if not rows:
        return []
    dates = [date.fromisoformat(r["date"]) for r in rows]
    min_d = min(dates)
    max_d = max(dates)

    weeks: list[tuple[date, date]] = []
    cur = min_d
    while cur <= max_d:
        weeks.append((cur, cur + timedelta(days=6)))
        cur += timedelta(days=7)
    return weeks


def generate_all_reports(export_json: bool = True) -> list[dict]:
    """Run weekly_report() for every 7-day window in data/reviews.csv."""
    rows = load_reviews()
    weeks = compute_week_ranges(rows)
    reports: list[dict] = []

    for idx, (start_d, end_d) in enumerate(weeks, start=1):
        start_str = start_d.isoformat()
        end_str = end_d.isoformat()
        top_complaints = weekly_report(rows, start_str)
        reports.append({
            "week": idx,
            "week_start": start_str,
            "week_end": end_str,
            "top_complaints": top_complaints,
        })

    if export_json:
        OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2, ensure_ascii=False)

    return reports


def print_reports(reports: list[dict]) -> None:
    """Display formatted weekly complaint summaries in the terminal."""
    print("=" * 72)
    print("TIFFINROCKET - WEEKLY TOP COMPLAINT REPORTS")
    print("=" * 72)
    for entry in reports:
        print(f"\nWeek {entry['week']}: {entry['week_start']} to {entry['week_end']}")
        print("-" * 72)
        items = entry["top_complaints"]
        if not items:
            print("  No qualifying negative complaints found.")
            continue
        for rank, item in enumerate(items, start=1):
            print(f"  {rank}. {item['theme']:<15} (count={item['count']:>3}) | Example: {item['example']}")
    print(f"\nExported JSON report (gitignored): {OUTPUT_JSON.relative_to(PROJECT_ROOT)}")


def main() -> None:
    reports = generate_all_reports(export_json=True)
    print_reports(reports)


if __name__ == "__main__":
    main()

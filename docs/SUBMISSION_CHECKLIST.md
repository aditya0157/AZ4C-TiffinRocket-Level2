# Pre-Submission Verification Checklist (AZ4C Level 2)

Leave unknown URLs and incomplete manual tasks marked as pending until you complete them.

---

### 1. Assessment Level & Repository Metadata
- **Assessment Level:** Level 2 — Customer Complaints (`reviews/` package only)
- **Recommended Repository Name:** `tiffinrocket-review-intelligence`
- **Default Branch:** `main`
- **GitHub Repository URL:** `[PENDING — create public repository and paste https://github.com/<username>/tiffinrocket-review-intelligence]`
- **Public Repository Accessibility:** `[PENDING — verify accessible in an incognito browser after pushing]`

### 2. Mandatory Code & Public API
- [x] `reviews/__init__.py` exports `SENTIMENTS`, `THEMES`, `classify`, `load_reviews`, `weekly_report`.
- [x] `classify(texts: list[str]) -> list[dict]` signature and docstring preserved.
- [x] `weekly_report(reviews: list[dict], week_start: str) -> list[dict]` signature and docstring preserved.
- [x] `data/generate.py` unmodified.
- [x] `tests/test_sample.py` unmodified.
- [x] Only Level 2 project files exist (no nested duplicate folder or other levels).

### 3. Automated Testing & Clean-Environment Verification
- [x] `python -m pytest tests/test_sample.py -v` passes (`4/4`).
- [x] `python -m pytest -v` passes (`41/41`).
- [x] `python -m pytest --cov=reviews --cov-report=term-missing` passes (`97.0%` on implemented modules, `100%` on `reviews/classifier.py`).
- [x] Clean-environment verification passes offline and without `data/reviews.csv`.

### 4. Dependencies & Model Artifacts
- [x] `requirements.txt` declares all runtime & research dependencies (`pandas`, `numpy`, `scikit-learn`, `joblib`, `pytest`, `matplotlib`).
- [x] `models/theme_model.joblib`, `models/sentiment_model.joblib`, and `models/model_metadata.json` verified free of raw dataset rows and secrets.

### 5. Documentation & Honest AI Disclosure
- [x] `README.md` verified against implementation, commands, and `outputs/testing_report.json`.
- [x] `RESEARCH.md` verified against `outputs/research_metrics.json` with anonymized error descriptions.
- [ ] **Personal Review Required:** Review and personalize the **Honest AI Usage Disclosure** in `README.md` to confirm your personal contributions.

### 6. Security & GitHub Hygiene
- [x] `.gitignore` excludes `data/reviews.csv`, `outputs/weekly_reports.json`, `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, `.coverage`, IDE files, and logs.
- [x] Zero personal emails, API keys, secrets, or confidential candidate brief files in the repository.
- [ ] **GitHub Push:** `[PENDING — stage, commit, and push to origin/main after your approval]`

### 7. Demonstration Video & Final Submission Form
- [x] `docs/DEMO_SCRIPT.md` prepared (`4:40`, under the 5-minute limit).
- [ ] **Video Recording:** `[PENDING — record 4:30–4:50 screen + voice demo with no personal email or confidential brief visible]`
- [ ] **Video Link Accessibility:** `[PENDING — upload unlisted to YouTube/Loom/Google Drive and verify in incognito mode]`
- [ ] **Final Submission Form:** `[PENDING — submit public GitHub repo root URL and video link before 8 December 2026, 4:51 PM IST]`

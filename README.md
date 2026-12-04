# AZ4C Campus Assignment, Level 2: What are customers complaining about?

This is a Level 2 assignment for AZ4C's campus drive. It should take **about 8 to 10 hours**, and you have
**3 days** to submit it. You only need free tools: Python 3.10 or newer, Git and a GitHub account. An AI model is
optional.

> **Keep the `reviews` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

TiffinRocket (a made-up company) delivers food from local restaurants. Customers leave about 2,000 reviews a
week. Nobody has time to read them, so the same problems come back week after week: late riders, cold food,
missing items.

The operations manager wants two things:

1. Every review tagged with a **theme** (what it is about) and a **sentiment** (how the customer feels).
2. A **weekly report**: the top 3 problems this week, how many reviews complained about each, and one example
   review for each, so she knows what to fix first.

## The labels

| Theme | What it means | Example |
| --- | --- | --- |
| `late_delivery` | The order came late | "waited 90 mins for my food" |
| `cold_food` | The food arrived cold | "biryani was ice cold" |
| `wrong_item` | Wrong or missing items | "ordered momos, got fries" |
| `rude_staff` | Rude rider, restaurant or support staff | "rider shouted at me" |
| `price` | Prices, fees, value for money | "delivery charge is more than the food" |
| `app_issue` | The app, payments, coupons, refunds | "payment deducted but order not placed" |
| `other` | No problem from the list: praise, "it was ok", or a different complaint (such as the taste) | "loved the dosa 😋" |

Sentiment is `positive`, `negative` or `neutral`. Sarcasm counts as what the customer means:
"great, only 90 minutes late 👏" is `late_delivery`, `negative`. When a review has two problems, the theme is the
one the customer complains about first and most.

Real reviews are messy, and yours are too: typos, Hinglish ("khana bilkul thanda tha"), emojis, sarcasm, very short
reviews and reviews with two problems. Some reviews are honestly borderline (is "a little late but ok" neutral or
negative?), so nobody gets 100%.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** `data/reviews.csv`: about 1,500 reviews over four weeks (a sample of the real volume). Only **600 are labelled**
(theme and sentiment filled in); the rest are blank. The labels were made by a busy intern, so a few may be wrong.
Please don't edit the file: we regenerate the same file from your email. If you label more reviews yourself, keep
them in a file of your own and say so in RESEARCH.md.

## Step 1: Research first (RESEARCH.md)

Before you build, compare at least two of these on your labelled data, and fill in `RESEARCH.md` (one page):

- **Keywords and rules**: lists of words per theme ("late", "thanda", "rude"...) and simple rules.
- **A small trained model**: for example Naive Bayes or logistic regression on word counts (scikit-learn is fine,
  or write it yourself).
- **An AI model** (optional): `reviews/llm.py` is ready to call any OpenAI-compatible model, such as Ollama on
  your laptop (free) or Azure for Students.

For each one, report **theme accuracy**, **sentiment accuracy** and the **cost per 1,000 reviews** (time and money).
Measure accuracy on labelled reviews the method did **not** learn from (keep some aside). Also say how you used the
900 unlabelled reviews, if you did: that is part of the research.

## Step 2: Build it

Write the two functions in `reviews/classifier.py`. Each docstring says exactly what it must do.

| Function | What it does |
| --- | --- |
| `classify(texts)` | One `{"theme": ..., "sentiment": ...}` per text, same order |
| `weekly_report(reviews, week_start)` | The top 3 negative themes in that week: `[{"theme", "count", "example"}, ...]` |

`from reviews import classify, weekly_report` must keep working: we call these on reviews you have never seen.
Your code may train when it starts (from `data/reviews.csv`) or load a model file you commit. If you use an AI model,
read the settings from the environment (`llm.py` does): we run it with our own model, so every student is scored
the same way. Write **your own tests** in `tests/` for the cases you found tricky. We read them.

Then add a small script or notebook that prints the weekly report for each week of your data.

## Deliverables

1. A **public GitHub repository** with your code, `RESEARCH.md` and this README.
2. Replace "Your notes" below with: how to run your code; what was hard and how you solved it; what you would
   improve with more time; and an honest note on **how you used AI tools** (ChatGPT, Copilot or others). Using them
   is allowed. Be honest: it counts.
3. A **video of at most 5 minutes** (screen and voice): run your code, show this week's report, and explain one design
   choice in your own words (for example why you picked your method, or how you handle sarcasm). Upload it unlisted to
   YouTube, Loom or Google Drive.

Send the repository link and the video link with the submit link in your invitation email, before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 300 reviews you have not seen: theme accuracy (20), sentiment accuracy (15), the weekly report (15) | 50 |
| RESEARCH.md: a fair comparison, a clear choice, honest numbers | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |

Accuracy points come in steps, so a partial solution still earns points. Level 2 adds a bonus of 5.
Working code you understand beats clever code you can't explain. Good luck.

## Your notes

# TiffinRocket – Intelligent Customer Complaint Classification and Weekly Analytics

## 1. Project Overview & Problem Statement

TiffinRocket receives roughly 2,000 customer reviews every week across English and Hinglish, often containing typos, emojis, sarcasm, very short remarks, and multiple complaints in a single review. Manually reading every review is slow and error-prone, causing recurring operational problems (late riders, cold food, missing items, app crashes) to repeat week after week.

### Project Objectives
1. Classify every review into **exactly one theme** (`late_delivery`, `cold_food`, `wrong_item`, `rude_staff`, `price`, `app_issue`, `other`).
2. Classify every review into **exactly one sentiment** (`positive`, `negative`, `neutral`), interpreting sarcasm by intended meaning.
3. Generate **weekly top-3 negative complaint reports** (excluding `other`), preserving existing valid labels and batch-classifying unlabelled rows.
4. Compare multiple NLP approaches fairly without data leakage.
5. Package reproducible offline model artifacts, automated `pytest` verification, and clear documentation.

### Proposed Solution & Key Features
- **Approach C (Word + Character N-gram TF-IDF + Logistic Regression)** with independent, L2-regularized models for theme (`C=2.0`) and sentiment (`C=0.5`) and `class_weight="balanced"`.
- **Sentiment-preserving preprocessing** (`reviews/preprocessing.py`) that expands negations (`wasn't` → `was not`), normalizes elongated letters (`coooold` → `coold`), and tokenizes emojis separately.
- **Zero-API, offline batch inference** (`reviews/classifier.py`) with lazy loading, in-memory model caching, and `pathlib` relative paths (~`0.12 s` per 1,000 reviews).
- **Deterministic weekly aggregation** (`weekly_report()`) with strict 7-day windowing, single-batch classification of missing labels, alphabetical tie-breaking, and earliest-date / input-order example selection.

### Technology Stack
- **Language:** Python 3.10+ (verified on Python 3.13.3)
- **ML & Data:** `scikit-learn`, `pandas`, `numpy`, `joblib`
- **Testing & Quality:** `pytest` (plus `pytest-cov` for optional coverage checks)
- **Research Visualizations:** `matplotlib`

---

## 2. System Architecture & Diagrams

### Overall System Architecture

```mermaid
flowchart LR
    CSV["Raw Dataset (data/reviews.csv)"] --> EDA["EDA Script (scripts/analyze_data.py)"]
    CSV --> COMP["Benchmark Script (scripts/compare_approaches.py)"]
    CSV --> TRAIN["Training Script (scripts/train_models.py)"]
    TRAIN --> PREP["Preprocessing (reviews/preprocessing.py)"]
    PREP --> MOD["Pipelines (reviews/model.py)"]
    MOD --> ART["Saved Models (models/*.joblib)"]
    ART --> CLF["Public API (reviews/classifier.py)"]
    CLF --> REP["Weekly Report Script (scripts/generate_report.py)"]
    CLF --> TST["Pytest Suite (tests/*.py)"]
```

### Model Training Pipeline

```mermaid
flowchart TD
    A["Load 600 Labelled Reviews"] --> B["Preprocess Text (Contractions, Emojis, Elongation)"]
    B --> C["FeatureUnion: Word TF-IDF (1-2) + Char_wb TF-IDF (3-5)"]
    C --> D["Theme LogisticRegression (C=2.0, balanced)"]
    C --> E["Sentiment LogisticRegression (C=0.5, balanced)"]
    D --> F["Save models/theme_model.joblib"]
    E --> G["Save models/sentiment_model.joblib"]
    F --> H["Write models/model_metadata.json"]
    G --> H
```

### Theme and Sentiment Prediction Pipeline

```mermaid
flowchart TD
    IN["Input List of Texts"] --> CHK{"Empty List?"}
    CHK -- Yes --> RET0["Return []"]
    CHK -- No --> WS{"All Blank / Whitespace?"}
    WS -- Yes --> RET1["Return other + neutral"]
    WS -- No --> LAZY["Lazy Load & Cache Joblib Models"]
    LAZY --> VEC["Vectorized Batch Prediction (Non-Blank Texts)"]
    VEC --> VAL["Validate Labels Against THEMES & SENTIMENTS"]
    VAL --> OUT["Return Ordered List of Dicts"]
```

### Weekly Report Generation Workflow

```mermaid
flowchart TD
    S["Input: reviews, week_start (YYYY-MM-DD)"] --> W["Filter Window: week_start to week_start + 6 days"]
    W --> L{"Both theme & sentiment non-empty?"}
    L -- Yes --> KEEP["Preserve Existing Labels"]
    L -- No --> BATCH["Collect In-Week Texts for Single Batch classify()"]
    KEEP --> FLT["Filter: sentiment == negative and theme != other"]
    BATCH --> FLT
    FLT --> GRP["Group Counts & Track Min (date, input_index) Example"]
    GRP --> SRT["Sort by (-count, theme) and Slice Top 3"]
```

---

## 3. Project Folder Structure

```text
AZ4C-Campus-Challenge/
├── data/
│   ├── generate.py                 # Original starter dataset generator (unmodified)
│   └── reviews.csv                 # Generated locally from your email (gitignored)
├── docs/
│   ├── DEMO_SCRIPT.md              # 5-minute live demonstration script
│   ├── INTERVIEW_PREPARATION.md    # 32 project-specific interview Q&As
│   └── SUBMISSION_CHECKLIST.md     # Pre-submission verification checklist
├── models/
│   ├── theme_model.joblib          # Trained Word+Char TF-IDF + LogReg theme pipeline
│   ├── sentiment_model.joblib      # Trained Word+Char TF-IDF + LogReg sentiment pipeline
│   └── model_metadata.json         # Training metadata, hyperparameters, and versions
├── outputs/
│   ├── eda/                        # Summary EDA charts (no raw review text)
│   ├── research/                   # Model comparison & confusion matrix plots
│   ├── research_metrics.json       # Held-out benchmark & 5-fold CV metrics
│   ├── testing_report.json         # Phase 6 test, coverage, and latency summary
│   └── weekly_reports.json         # Local weekly report output (gitignored)
├── reviews/
│   ├── __init__.py                 # Public exports: classify, weekly_report, etc.
│   ├── classifier.py               # Public classify() and weekly_report() API
│   ├── llm.py                      # Original optional OpenAI-compatible client
│   ├── model.py                    # NB, LogReg, and hybrid pipeline builders
│   ├── preprocessing.py            # Canonical grouping & sentiment-safe normalization
│   └── rules.py                    # Approach A keyword & rule classifier
├── scripts/
│   ├── analyze_data.py             # Phase 2 EDA and chart generator
│   ├── compare_approaches.py       # Phase 3 grouped CV & held-out benchmark
│   ├── train_models.py             # Final model trainer & joblib serializer
│   └── generate_report.py          # Weekly report printer & local JSON exporter
├── tests/
│   ├── test_sample.py              # Original starter sample tests (unmodified)
│   ├── test_classifier.py          # 22 classifier, robustness, and helper tests
│   └── test_weekly_report.py       # 15 deterministic weekly_report() logic tests
├── .gitignore
├── conftest.py
├── README.md
├── requirements.txt
└── RESEARCH.md
```

---

## 4. Dataset & Methodology Summary

- **Dataset (`data/reviews.csv`):** `1,404` reviews spanning 4 weeks (`351` rows/week), with `600` labelled rows and `804` unlabelled rows. Includes Hinglish (`391` reviews with Hinglish markers), emojis/non-ASCII (`602`), multi-complaint cues (`138`), potential sarcasm (`171`), and short texts (`169` with `<= 3` words).
- **Preprocessing (`reviews/preprocessing.py`):** Preserves negations (`not`, `nahi`) and emojis; expands English contractions (`n't` → ` not`); collapses 3+ letter elongations (`coooold` → `coold`) while preserving valid double letters (`good`, `food`, `fee`); space-pads emojis and `!?` punctuation.
- **Classification (`reviews/classifier.py`):** Loads `models/theme_model.joblib` and `models/sentiment_model.joblib` lazily on first non-blank call, caches them in `_MODEL_CACHE`, runs batch vectorized predictions, converts outputs to native `str`, and returns `{"theme": "other", "sentiment": "neutral"}` for blank/whitespace strings.
- **Weekly Report (`weekly_report()`):** Filters reviews to `[week_start, week_start + 6 days]`, preserves existing non-empty `(theme, sentiment)` pairs, batch-classifies only in-week rows missing either label, counts `sentiment == "negative"` with `theme != "other"`, sorts by `(-count, theme)`, returns at most 3 themes, and selects the example minimizing `(date, original_index)` without mutating input dictionaries.

---

## 5. Actual Experimental & Testing Results

### Research Comparison (Grouped 80:20 Split: 480 Train / 120 Held-Out Test, 0 Group Overlap)

| Approach | Theme Acc (Macro F1) | Sent Acc (Macro F1) | Train Time (s) | Test Inf (s, n=120) | Est / 1k (s) | API Cost / 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Approach A:** Keywords & Rules | `0.8000` (`0.7879`) | `0.8167` (`0.7802`) | `0.0000` | `0.009839` | `0.0820` | `$0.00` |
| **Approach B:** TF-IDF + Multinomial NB | `0.8750` (`0.8493`) | `0.8500` (`0.7992`) | `0.0342` | `0.007718` | `0.0643` | `$0.00` |
| **Approach C:** Word+Char TF-IDF + LogReg *(Selected)* | `0.8667` (`0.8389`) | `0.8500` (`0.7958`) | `0.2565` | `0.023589` | `0.1966` | `$0.00` |
| **Candidate Hybrid:** LogReg + Rule Signals *(Rejected)* | `0.8667` (`0.8440`) | `0.8250` (`0.7990`) | `0.4514` | `0.045354` | `0.3779` | `$0.00` |

**Why Approach C was selected:** On 5-fold grouped cross-validation across all 480 training reviews, Approach C outperformed Naive Bayes by **+5.30 percentage points in Theme Macro F1** (`0.7874` vs `0.7344`), achieved higher `neutral` sentiment F1 (`0.6818` vs `0.6500`), and adds subword typo/Hinglish robustness via `char_wb` 3–5 grams. Adding rule indicators (`Candidate Hybrid`) lowered 5-fold CV sentiment Macro F1 (`0.8528` → `0.8200`) and was rejected.

### Testing, Coverage & Batch Benchmarks (`outputs/testing_report.json`)
- **Tests:** **`41 passed, 0 failed, 0 skipped`** (`4/4` original sample tests, `22/22` classifier tests, `15/15` weekly report tests).
- **Coverage:** **`97.0%`** across implemented `reviews/` modules (`100%` on `__init__.py`, `classifier.py`, `model.py`, `preprocessing.py`; `91%` on `rules.py`; `88%` total including unused optional `llm.py`).
- **Warm Batch Throughput (`classify()`):**
  - `1` review: `0.002570 s` (`389.0 reviews/s`)
  - `100` reviews: `0.015116 s` (`6,615.3 reviews/s`)
  - `1,000` reviews: `0.119894 s` (`8,340.7 reviews/s`)
  - `10,000` reviews: `1.184271 s` (`8,444.0 reviews/s`)
- **Cold-start model load:** `0.642263 s` | **Weekly report (`1,404` rows):** `0.037376 s`
- **Model sizes:** `theme_model.joblib` (`529,668` bytes), `sentiment_model.joblib` (`307,220` bytes).

---

## 6. Installation and Execution Guide

> **Note for Evaluators:** Because `models/theme_model.joblib` and `models/sentiment_model.joblib` are committed in the repository, `classify()` and `weekly_report()` work **offline immediately after installing `requirements.txt`**—without generating `data/reviews.csv` or retraining models.

### A. Mandatory Setup (Required to Run Inference & Tests)

1. **Clone the repository:**
   ```bash
   git clone <YOUR_PUBLIC_REPO_URL>
   cd AZ4C-Campus-Challenge
   ```
2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
4. **Run example classification (works without `data/reviews.csv`):**
   ```bash
   python -c "from reviews import classify; print(classify(['The biryani was ice cold', 'Loved the dosa 😋', 'App crashed during payment']))"
   ```
5. **Run all tests (note: `test_weekly_report_on_your_data` reads `data/reviews.csv` if generated):**
   ```bash
   python -m pytest -v
   ```
   To run the CSV-independent tests without generating a dataset:
   ```bash
   python -m pytest tests/test_classifier.py tests/test_weekly_report.py -v
   ```

### B. Optional Dataset Generation, Research, Retraining & Coverage

1. **Generate your personalised dataset** (replace placeholder with your registered email; never commit `data/reviews.csv`):
   ```bash
   python data/generate.py --me "your.email@example.com"
   ```
2. **Run Exploratory Data Analysis (EDA):**
   ```bash
   python scripts/analyze_data.py
   ```
3. **Run fair NLP comparison benchmark:**
   ```bash
   python scripts/compare_approaches.py
   ```
4. **Retrain and save final models:**
   ```bash
   python scripts/train_models.py
   ```
5. **Generate 4-week complaint reports:**
   ```bash
   python scripts/generate_report.py
   ```
6. **Run code coverage check** (install optional dev dependency `pytest-cov` first if needed):
   ```bash
   pip install pytest-cov
   python -m pytest --cov=reviews --cov-report=term-missing
   ```

---

## 7. Challenges, Limitations & Future Improvements

### Challenges & Solutions
- **Duplicate/near-duplicate leakage:** `53` normalized duplicate reviews existed across the dataset; solved by grouping on canonical normalized text via `StratifiedGroupKFold` (`0` overlap).
- **Typos and Hinglish variants:** Solved using `FeatureUnion` combining word 1–2 grams and `char_wb` 3–5 grams.
- **Noisy intern labels & blank inputs:** Mitigated label overfitting with CV-tuned L2 regularization (`C=2.0`, `C=0.5`), and fixed blank/whitespace inputs falling back to negative intercepts by returning neutral `other`.

### Known Limitations
- Small 600-row labelled training set with ~1–2% intern label noise caps ceiling accuracy around ~85–87%.
- Bag-of-n-grams does not explicitly model clause position when two complaints have equal feature strength in one review.
- Rare unseen positive phrasing alongside complaint nouns (e.g., `"quick delivery"`) can occasionally sit close to complaint class boundaries.

### Future Improvements
- Active learning / human verification on high-uncertainty unlabelled reviews to expand clean training data beyond 600 samples.
- Clause-level splitting on conjunctions (`"but"`, `"and"`, `"plus"`) to enforce strict first-complaint priority on multi-problem reviews.
- Lightweight fine-tuned multilingual transformer (e.g., IndicBERT / MuRIL) benchmarked if GPU resources or higher latency budgets become available.

---

## 8. Honest AI Usage Disclosure

> *[Review & Personalize Note: Confirm or adjust the bullet points below so every statement accurately reflects what you personally reviewed, modified, and verified before submission.]*

- **ChatGPT:** Used during initial planning for project structuring, breaking the assignment into modular development phases, and drafting step-by-step development prompts.
- **Google Antigravity (AI Coding Assistant):** Used for implementation assistance across modular Python files (`reviews/preprocessing.py`, `reviews/rules.py`, `reviews/model.py`, `reviews/classifier.py`), experiment/training/reporting scripts (`scripts/*.py`), unit/integration test creation (`tests/test_classifier.py`, `tests/test_weekly_report.py`), debugging edge cases (such as `numpy.str_` conversion and blank-input fallback), and drafting documentation (`README.md`, `RESEARCH.md`, `docs/*.md`).
- **What was actually executed & verified locally:** Dataset generation via `data/generate.py`, EDA (`scripts/analyze_data.py`), grouped CV and held-out benchmarking (`scripts/compare_approaches.py`), model training (`scripts/train_models.py`), weekly report generation (`scripts/generate_report.py`), and all `41` `pytest` cases plus `pytest-cov` coverage and batch latency benchmarks were genuinely executed inside `.venv` on this machine.
- **Personal review checkpoints *(candidate to confirm)*:** Review [reviews/classifier.py](reviews/classifier.py), [reviews/model.py](reviews/model.py), [RESEARCH.md](RESEARCH.md), and this disclosure in full so you can explain every design decision, metric, and trade-off in your own words during the demo video and technical interview.

# 5-Minute Demonstration Video Script

**Target Duration:** `4:30 – 4:50` (must stay strictly under 5:00)  
**Format:** Screen + voice recording (1080p terminal + code editor side by side)

---

## Pre-Recording Setup Instructions

1. Open your terminal in `AZ4C-Campus-Challenge/` with `.venv` activated:
   - Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
   - Increase font size to 14–16pt so terminal text is crisp on video.
2. Open these tabs in your editor ahead of time so switching takes 1 second:
   - `RESEARCH.md`
   - `reviews/classifier.py`
   - `reviews/model.py`
3. Clear your terminal (`cls` or `clear`) right before hitting Record.
4. Keep `data/reviews.csv` generated locally so `scripts/generate_report.py` displays all four weeks cleanly.

---

## Timed Script & Live Walkthrough (`4:40` Total)

### Section 1: Introduction & Problem Statement (`0:00 – 0:30`, ~30s)
- **On Screen:** `README.md` (top overview) or clean terminal.
- **Say:**
  > "Hi, I'm [Your Name], and this is my Level 2 submission for the AZ4C Campus Challenge: TiffinRocket Customer Complaints Analysis. TiffinRocket gets around 2,000 food-delivery reviews a week across English and Hinglish, with typos, emojis, sarcasm, and multi-complaint reviews. My goal was to classify every review by theme and sentiment, and automatically build a weekly top-3 negative complaint report—while keeping the code fast, offline, and easy to explain."

---

### Section 2: Project Architecture (`0:30 – 1:10`, ~40s)
- **On Screen:** Expand folder tree in editor (`reviews/`, `scripts/`, `models/`, `tests/`) and show `reviews/classifier.py`.
- **Say:**
  > "I preserved the starter pack's `reviews` package and public functions—`classify` and `weekly_report`—without modifying `data/generate.py` or `tests/test_sample.py`. Around it, I modularized preprocessing in `reviews/preprocessing.py`, rule baselines in `reviews/rules.py`, and scikit-learn pipelines in `reviews/model.py`. Pre-trained models live in `models/` as `.joblib` files, so inference runs completely offline and doesn't even require `data/reviews.csv`."

---

### Section 3: Research Comparison & Model Selection (`1:10 – 2:10`, ~60s)
- **On Screen:** Switch to `RESEARCH.md` (show the comparison table).
- **Say:**
  > "Before building the final classifier, I compared Approaches A, B, and C—plus a hybrid check—on the 600 labelled reviews. To prevent duplicate text leakage, I grouped canonical normalized reviews and used `StratifiedGroupKFold` for an 80:20 split—480 training and 120 held-out test reviews with zero group overlap. All hyperparameter tuning stayed inside 5-fold CV on the training split only."
  >
  > "Approach A, Keywords and Rules, hit 80.0% theme accuracy and 81.7% sentiment accuracy. Approach B, TF-IDF with Multinomial Naive Bayes, scored 87.5% theme and 85.0% sentiment on the 120-row split. Approach C, Word plus Character N-gram TF-IDF with Logistic Regression, scored 86.7% theme and 85.0% sentiment on the test split—and crucially beat Naive Bayes by over 5 points on 5-fold Theme CV Macro F1, 0.7874 vs 0.7344. I rejected the hybrid candidate because adding rule signals hurt sentiment CV. I chose Approach C because character 3-to-5 grams handle unseen typos and Hinglish variants, balanced class weights protect minority themes, and inference runs in 0.12 seconds per 1,000 reviews at zero API cost."

---

### Section 4: Live Classification Demonstration (`2:10 – 3:00`, ~50s)
- **On Screen:** Terminal.
- **Command to Run:**
  ```powershell
  python -c "from reviews import classify; samples = ['The biryani was ice cold', 'Great job, only 85 minutes late 👏🙄', 'khana bilkul thanda tha yaar', 'App crashed during payment', 'Loved the masala dosa 😋']; print('\n'.join(f'{s} -> {r}' for s, r in zip(samples, classify(samples))))"
  ```
- **Say:**
  > "Let's run `classify()` live on five tricky unseen reviews—cold food, sarcasm with emojis, Hinglish, an app payment crash, and positive praise. Notice how the sarcastic 'Great job, only 85 minutes late' is tagged `late_delivery` and `negative`, and Hinglish 'khana bilkul thanda tha' is correctly tagged `cold_food` and `negative`. Models load lazily on the first call and stay cached in memory for vectorized batch prediction."

---

### Section 5: Live Weekly Report Demonstration (`3:00 – 3:40`, ~40s)
- **On Screen:** Terminal + brief glance at `weekly_report()` in `reviews/classifier.py`.
- **Command to Run:**
  ```powershell
  python scripts/generate_report.py
  ```
- **Say:**
  > "Next, let's generate the four-week operational report using `scripts/generate_report.py`, which calls `weekly_report()`. For each 7-day window, it preserves existing valid labels, batch-classifies only the unlabelled in-week rows, counts only negative complaints excluding `other`, sorts descending with alphabetical tie-breaking, and selects the earliest review by date and original list order as the example—all without mutating the input data."

---

### Section 6: Live Test Execution & Results (`3:40 – 4:10`, ~30s)
- **On Screen:** Terminal.
- **Command to Run:**
  ```powershell
  python -m pytest -v
  ```
- **Say:**
  > "Now let's run the full test suite. All 41 tests pass—including all 4 original sample tests, 22 classifier robustness tests covering Hinglish, typos, emojis, negation, blank inputs, and CSV-free inference, plus 15 deterministic tests for `weekly_report()`. That gives 100% line coverage on `reviews/classifier.py` and 97% across all implemented modules."

---

### Section 7: Key Design Choice, Limitations & Conclusion (`4:10 – 4:45`, ~35s)
- **On Screen:** Switch briefly to `reviews/model.py` (`FeatureUnion`) or `README.md`.
- **Say:**
  > "My key design choice was pairing word 1-to-2 grams with character `char_wb` 3-to-5 grams inside a single Logistic Regression pipeline—preserving negations and emojis instead of using heavy stemming or stopword removal. The main limitation is that accuracy around 85 to 87 percent is bounded by the 600-row labelled set, minor intern label noise, and bag-of-n-grams ignoring clause position on multi-complaint reviews. With more time, I would add clause-splitting for multi-problem priority and active learning on the unlabelled pool. Thank you for watching!"

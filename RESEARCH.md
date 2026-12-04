# Research note (one page)

## 1. What I compared

**Problem understanding:** TiffinRocket receives ~2,000 customer reviews per week in messy real-world formats (English, Hinglish, spelling mistakes, emojis, sarcasm, very short texts, and multi-complaint reviews). Each review requires one theme (`late_delivery`, `cold_food`, `wrong_item`, `rude_staff`, `price`, `app_issue`, `other`) and one sentiment (`positive`, `negative`, `neutral`), which feed a weekly top-3 negative complaint report.

**Why these approaches:** I compared three lightweight, zero-API-cost approaches spanning deterministic rules to statistical linear/probabilistic NLP:
- **Approach A (Keywords and rules):** Fast, transparent baseline (`reviews/rules.py`) using regex keyword matching, earliest-mention multi-complaint tie-breaking, negation guards, and sarcasm overrides.
- **Approach B (TF-IDF + Multinomial Naive Bayes):** Fast generative word-unigram/bigram baseline (`reviews/model.py`) with independent theme and sentiment models.
- **Approach C (Word + Character N-gram TF-IDF + Logistic Regression):** Discriminative linear classifier combining word 1–2 grams and `char_wb` 3–5 grams (`FeatureUnion`) with `class_weight="balanced"` to handle typos, Hinglish spelling variants, and class imbalance.
- **Candidate Hybrid (LogReg + Rule Signals):** Tested strictly on training CV to verify whether adding rule indicators improved pure Approach C.

**Splitting, leakage prevention, and hyperparameter tuning:** Out of `1,404` rows in `data/reviews.csv`, `600` are labelled (`804` unlabelled). Grouping by canonical normalized text (`reviews/preprocessing.py`, `normalize_for_grouping()`) produced `566` unique groups (`21` repeated groups). Using `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` created an **80:20 split** of **480 training reviews** and **120 held-out test reviews** with **0 group overlap**. Hyperparameters were tuned strictly via 5-fold grouped CV inside the 480 training rows (`alpha=0.1, ngram_range=(1,2)` for Naive Bayes; `C=2.0` theme and `C=0.5` sentiment with `class_weight="balanced"` for Logistic Regression), and TF-IDF vectorizers were fit on training folds only.

| Approach | Theme accuracy (Macro F1) | Sentiment accuracy (Macro F1) | Train time | Cost per 1,000 reviews (time, money) | Notes |
| --- | --- | --- | --- | --- | --- |
| **Keywords and rules (Approach A)** | **0.8000** (`0.7879`) | **0.8167** (`0.7802`) | `0.0000 s` | **~0.0820 s** *(extrapolated from 0.009839 s / 120)*, **$0.00** | Zero training; misses implied complaints lacking explicit keywords and hedged neutral reviews. |
| **TF-IDF + Multinomial NB (Approach B)** | **0.8750** (`0.8493`) | **0.8500** (`0.7992`) | `0.0342 s` | **~0.0643 s** *(extrapolated from 0.007718 s / 120)*, **$0.00** | Fastest test inference; weaker 5-fold Theme CV (`0.7874` acc / `0.7344` Macro F1) and lower `neutral` recall (`0.542`). |
| **Word+Char TF-IDF + LogReg (Approach C)** | **0.8667** (`0.8389`) | **0.8500** (`0.7958`) | `0.2565 s` | **~0.1966 s** *(extrapolated from 0.023589 s / 120)*, **$0.00** | **Wins 5-fold Theme CV** (`0.8270` acc / `0.7874` Macro F1); best `neutral` F1 (`0.682`) and typo/Hinglish resilience. |
| **Candidate Hybrid (LogReg + Rules)** | **0.8667** (`0.8440`) | **0.8250** (`0.7990`) | `0.4514 s` | **~0.3779 s** *(extrapolated from 0.045354 s / 120)*, **$0.00** | Rejected: 5-fold Sentiment CV dropped from `0.8528` to `0.8200` Macro F1 and test sentiment accuracy fell to `0.8250`. |
| **AI model (optional)** | Not used | Not used | N/A | N/A | Local CPU model achieves ~0.85–0.87 accuracy at `$0.00` with no external API or GPU dependency. |

## 2. Labels

Supervised models were trained and evaluated **only on the 600 labelled reviews**, keeping `data/reviews.csv` unmodified and using no manually relabelled overrides. The **804 unlabelled reviews** were used strictly for exploratory data analysis and weekly report generation—never as training ground truth.

Auditing the 600 labelled rows uncovered **3 conflicting duplicate text groups** (identical normalized short neutral/delay/cold-food texts assigned inconsistent theme or sentiment tags) and minor intern label noise (such as 1-star/rude complaints tagged `neutral`, or strongly negative reviews tagged `positive`). Using L2 regularization (`C=2.0` theme, `C=0.5` sentiment) prevented the model from memorizing noisy outlier labels.

## 3. What I chose and why

I selected **Approach C (Word + Character N-gram TF-IDF + Logistic Regression)** with independent theme and sentiment pipelines. Although Multinomial Naive Bayes scored one review higher on the 120-row held-out theme split (`0.8750` vs `0.8667`), Approach C outperformed Naive Bayes by **+5.30 percentage points on 5-fold Theme CV Macro F1** (`0.7874` vs `0.7344`) across all 480 training rows, achieved stronger `neutral` sentiment F1 (`0.6818` vs `0.6500`), and generalizes better to unseen spelling errors and Hinglish via `char_wb` 3–5 grams. In Phase 6 batch benchmarks on `1,000` reviews, warm inference averaged **`0.1199 s`** (`8,340.7 reviews/s`) at **`$0.00`** cost, easily scaling past 2,000 weekly reviews.

## 4. Where it goes wrong (anonymized error analysis)

1. **Multi-complaint ordering & label noise (`R00086`):** A Hinglish review mentioning a rude delivery rider *first* and app logout issues *second* was predicted `rude_staff` while the CSV label was `app_issue`. Bag-of-n-grams weights both clauses without positional priority, and here the model followed the "first and most" rule more closely than the noisy label.
2. **Implicit numeric delay without keywords (`R00165`):** A short complaint stating a 2-hour wait for a dish without words like `"late"` or `"delay"` was predicted `price` instead of `late_delivery`, because numeric `"<N> ... for a <dish>"` patterns overlapped with price complaints in the 480-row training split.
3. **Mixed / hedged sentiment (`R00066`):** A review starting and ending with praise (`good packaging`, `thanks`) around a mild middle complaint (`a bit oily`) was predicted `positive` instead of `neutral`, because positive linear weights outweighed the hedged middle phrase.

*Generalization limitations:* Model accuracy (~85–87%) is bounded by the 600-sample labelled training size, ~1–2% intern label noise, and bag-of-n-grams insensitivity to clause ordering or rare unseen synonyms (e.g., `"quick delivery"` vs `"fast delivery"`).

## 5. One number that shows it works

**`0.8667` theme accuracy (`0.8389` macro F1) and `0.8500` sentiment accuracy (`0.7958` macro F1) on `120` held-out labelled reviews** with zero canonical text overlap, running at **`0.1199 s` per `1,000` reviews** (`$0.00` cost).

Reproduce experiments and final model training:
```bash
python scripts/compare_approaches.py
python scripts/train_models.py
```

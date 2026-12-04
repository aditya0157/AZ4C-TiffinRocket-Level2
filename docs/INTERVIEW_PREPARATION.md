# Technical Interview Preparation Guide (TiffinRocket – AZ4C Level 2)

32 project-specific questions grounded directly in this repository's code, experiments, and metrics.

---

### 1. Project Overview & Architecture

**Q1. Can you summarize the TiffinRocket problem and your end-to-end solution in 60 seconds?**  
TiffinRocket receives ~2,000 customer reviews weekly in English and Hinglish with typos, emojis, sarcasm, and multi-complaint text. I built an offline NLP classification and weekly reporting package in `reviews/` using Word+Character N-gram TF-IDF with L2-regularized Logistic Regression (separate theme and sentiment models), persisted with `joblib` in `models/`, and exposed through `classify()` and `weekly_report()` in `reviews/classifier.py`. On a leak-free 120-row held-out test set, it achieved `86.67%` theme accuracy and `85.00%` sentiment accuracy, running at `~0.12 s` per 1,000 reviews with `41/41` tests passing.

**Q2. Why did you keep the `reviews/` folder and exact function names unchanged?**  
The grading harness imports `from reviews import classify, weekly_report` directly. Preserving `reviews/__init__.py`, `reviews/classifier.py`, `THEMES`, `SENTIMENTS`, and `load_reviews()` guarantees automated hidden tests run cleanly while modular helpers (`preprocessing.py`, `rules.py`, `model.py`) stay cleanly separated.

**Q3. Why did you choose a local scikit-learn pipeline instead of calling `reviews/llm.py`?**  
Local TF-IDF + Logistic Regression runs at `$0.00` API cost, needs no internet or GPU, processes `1,000` reviews in `0.12 s` (vs. hundreds of milliseconds per review over HTTP), and gives deterministic outputs across runs.

---

### 2. Python & Software Engineering

**Q4. Why did you convert `numpy.str_` outputs to native Python `str` inside `classify()`?**  
During Phase 4 testing, `sklearn`'s `.predict()` returned `np.str_` objects (`np.str_('late_delivery')`). Explicitly calling `str(th)` and `str(se)` guarantees strict `type(val) is str` checks and clean JSON serialization.

**Q5. How do you ensure file paths work regardless of which directory calls your code?**  
In `reviews/classifier.py`, I compute `MODELS_DIR = Path(__file__).resolve().parents[1] / "models"`. Using `pathlib.Path(__file__).resolve()` anchors paths relative to the installed module rather than the caller's current working directory, which we verified by running `classify()` from `%TEMP%`.

**Q6. Why did you set `keep_default_na=False` in `scripts/analyze_data.py`?**  
By default, `pandas.read_csv()` converts empty cells `""` (and strings like `"NA"`) into `NaN` floats. Passing `dtype=str, keep_default_na=False` preserves unlabelled cells as empty strings `""`, matching `load_reviews()` in `reviews/classifier.py` and preventing float-vs-string `TypeError` bugs.

---

### 3. NLP & Text Preprocessing

**Q7. Why didn't you remove English stopwords in `reviews/preprocessing.py`?**  
Standard stopword lists strip critical sentiment and negation words like `"not"`, `"no"`, `"never"`, `"but"`, and `"very"`. Removing them turns `"not hot"` into `"hot"` and breaks negation and sarcasm signals.

**Q8. How does `preprocess_text()` handle contractions, elongations, and emojis?**  
1. Expands contractions (`wasn't` → `was not`, `can't` → `cannot`) so negation tokens are shared consistently across reviews.  
2. Collapses 3+ repeated letters to 2 (`coooold` → `coold`) while preserving valid double letters like `"good"`, `"food"`, and `"fee"`.  
3. Space-pads non-ASCII symbols/emojis (`😡😡` → `😡 😡`) and `!?` punctuation so emojis stay intact as separate tokens instead of merging with adjacent words.

**Q9. Why did you preserve emojis instead of stripping non-ASCII characters?**  
Phase 2 EDA showed `602` of `1,404` reviews (`42.9%`) contain emojis or non-ASCII symbols. Emojis like `😋`, `😍` vs. `😡`, `🤬`, `🙄` carry high sentiment and sarcasm signal, especially on 1–3 word reviews (`169` reviews had `<= 3` words).

---

### 4. TF-IDF, N-Grams & Classifiers

**Q10. How does TF-IDF work, and why did you enable `sublinear_tf=True`?**  
TF-IDF weights each term by how frequently it appears in a review (TF) multiplied by how rare it is across all training reviews (IDF = $\log \frac{1+N}{1+\text{df}} + 1$). Setting `sublinear_tf=True` replaces raw term count with $1 + \log(\text{tf})$, dampening repeated spam words or repeated emojis (`😡😡😡`) so one repeated token doesn't dominate the linear score.

**Q11. Why combine word n-grams `(1, 2)` and character n-grams `char_wb (3, 5)` in `FeatureUnion`?**  
- **Word (1–2) grams** capture multi-word meaning (`"ice cold"`, `"not hot"`, `"delivery fee"`, `"nahi raha"`) and emojis.  
- **Character `char_wb` (3–5) grams** extract subwords inside word boundaries, handling spelling mistakes (e.g., `"rdier"` shares `"ier"` with `"rider"`, `"delivry"` shares `"deliv"` with `"delivery"`) and Hinglish spelling variations (`"thik"` vs `"theek"`).

**Q12. How does Multinomial Naive Bayes (Approach B) work, and where did it fall short?**  
Multinomial NB computes $P(y \mid x) \propto P(y)\prod_i P(x_i \mid y)^{f_i}$ assuming conditional independence of features given the class. It trained in `0.034 s` and scored `0.8750` theme accuracy on the single 120-row test fold, but scored **5.30 points lower** than Logistic Regression on 5-fold Theme CV Macro F1 (`0.7344` vs `0.7874`) and had lower `neutral` recall (`0.542` vs `0.625`).

**Q13. How does Logistic Regression (Approach C) classify 7 themes and 3 sentiments?**  
`scikit-learn`'s `LogisticRegression` learns a weight vector $w_k$ per class and computes class probabilities via softmax: $P(y=k \mid x) = \frac{\exp(w_k^\top x + b_k)}{\sum_j \exp(w_j^\top x + b_j)}$. We train two independent models (`theme_model` and `sentiment_model`) because `other` spans all three sentiments and complaint themes can be negative or neutral.

**Q14. What does hyperparameter `C` control, and why are `C=2.0` (theme) and `C=0.5` (sentiment) different?**  
`C` is the inverse L2 regularization strength ($C = 1/\lambda$). Smaller `C` (`0.5` for sentiment) enforces stronger shrinkage, preventing the sentiment model from memorizing noisy intern labels (`"1 star"` tagged `neutral`) or overfitting sparse adjectives. Slightly higher `C` (`2.0` for theme) lets theme-specific words (`"thanda"`, `"refund"`, `"momos"`) retain sharper decision boundaries across 7 classes.

**Q15. How did you address class imbalance in the 600 labelled reviews?**  
In the 600 labelled rows, `other` has `196` reviews vs `45` for `rude_staff` (4.36x imbalance), and `negative` has `372` vs `111` `positive` (3.35x). Testing `[None, "balanced"]` inside 5-fold training CV selected `class_weight="balanced"`, which scales per-sample loss inversely to class frequency ($N / (K \cdot N_k)$), improving `neutral` sentiment F1 (`0.6818` vs `0.6500` for NB) and minority complaint recall.

---

### 5. Evaluation Metrics & Experimental Discipline

**Q16. Why measure Macro F1 alongside Accuracy?**  
Because `other` (`32.7%`) and `negative` (`62.0%`) dominate the dataset, accuracy alone can mask poor performance on minority classes like `rude_staff` (`7.5%`) or `neutral` (`19.5%`). Macro F1 averages per-class F1 equally across all classes, exposing minority-class weaknesses.

**Q17. Explain Precision, Recall, and F1-score using an example from your results.**  
- **Precision** = $\frac{TP}{TP + FP}$ (when the model predicts `app_issue`, how often is it right? Approach C achieved `1.000` precision on `app_issue`).  
- **Recall** = $\frac{TP}{TP + FN}$ (out of all true `app_issue` reviews, how many did it catch? Approach C caught `8/13 = 0.6154`).  
- **F1** = $\frac{2PR}{P+R}$ (`0.7619` for `app_issue`), balancing false alarms against missed complaints.

**Q18. What did the confusion matrices reveal?**  
The theme confusion matrix showed `wrong_item` (`16/17`), `late_delivery` (`15/16`), and `cold_food` (`13/14`) were cleanly separated, while `app_issue` had `3/13` false negatives confused with `rude_staff` (when reviews mentioned support chat alongside app issues). The sentiment matrix showed `negative` recall was `70/73` (`95.9%`), while `neutral` was hardest (`15/24`), splitting between mild `negative` and mild `positive`.

**Q19. Why use `StratifiedGroupKFold` grouped by `normalize_for_grouping(text)` instead of `train_test_split`?**  
EDA revealed `9` normalized duplicate reviews among the 600 labelled rows (`566` unique canonical groups across `600` rows). A naive random split could place `"Bit delayed today"` or `"Average"` in both train and test sets—causing **data leakage** and inflated accuracy. `StratifiedGroupKFold` kept all canonical duplicates in the same fold (`0` overlap) while preserving class proportions.

**Q20. How did you prevent overfitting to the held-out test set?**  
All hyperparameter grids (`alpha`, `ngram_range`, `C`, `class_weight`) and the Hybrid vs. pure Approach C decision were evaluated strictly using 5-fold grouped CV inside the **480 training rows**. The 120-row held-out split was touched only once for final evaluation, and `TF-IDF` vocabularies were fit only on training folds.

**Q21. Why did you reject the Hybrid (LogReg + Rule Signals) model?**  
Per Phase 3 discipline, a hybrid model had to prove meaningful improvement on training-set CV. On 5-fold training CV, adding binary rule outputs dropped sentiment Macro F1 from `0.8528` to `0.8200` (and held-out sentiment accuracy from `0.8500` to `0.8250`) while doubling inference latency, so I rejected it.

---

### 6. Serialization, Caching & Performance

**Q22. Why serialize the full `Pipeline` (`FeatureUnion` + `LogisticRegression`) with `joblib`?**  
Saving the entire fitted `Pipeline` guarantees identical preprocessing, word/char vocabularies, IDF weights, and classifier weights at inference time. `joblib` handles large NumPy arrays inside scikit-learn much faster than standard `pickle`, producing compact `530 KB` and `307 KB` artifacts.

**Q23. How do lazy loading and caching work in `reviews/classifier.py`?**  
`_MODEL_CACHE` starts empty at import time. Only on the first non-blank call to `classify()` does `_load_models()` verify file existence and load both `.joblib` files once (`0.642 s` cold start). Subsequent calls reuse `_MODEL_CACHE["models"]`, verified by a `monkeypatch` unit test asserting `joblib.load` runs only once per model across multiple `classify()` calls.

**Q24. Why does batch prediction outperform single-review loops so dramatically?**  
Our Phase 6 benchmarks showed `1` review takes `2.57 ms` (`389 reviews/s`), whereas a `1,000`-review batch takes `119.9 ms` (`8,340.7 reviews/s`, `0.12 ms/review`)—a **21x throughput gain**. Calling `.predict()` once on a list vectorizes sparse TF-IDF construction and BLAS matrix multiplication instead of paying Python/sklearn dispatch overhead per review.

**Q25. How does `classify()` behave if someone passes empty strings, whitespace, or an empty list?**  
- `classify([])` returns `[]` immediately without loading models.  
- Blank/whitespace-only strings (`""`, `"   "`) are routed directly to `{"theme": "other", "sentiment": "neutral"}` rather than letting all-zero TF-IDF vectors fall back to Logistic Regression's negative class intercept (a bug we caught and fixed during Phase 6).

---

### 7. Weekly Report Algorithm & Complexity

**Q26. Walk through `weekly_report(reviews, week_start)` step by step.**  
1. Strictly validate `week_start` (`^\d{4}-\d{2}-\d{2}$` + `date.fromisoformat`) and compute `end_date = start_date + timedelta(days=6)`.  
2. Scan `reviews` with `enumerate`: skip rows outside `[start_date, end_date]` so out-of-week reviews are never classified.  
3. If both `theme` and `sentiment` are non-empty, preserve them; otherwise append the review's text to `missing_texts` (even if partially labelled).  
4. Call `classify(missing_texts)` **once** in a single batch and populate the missing predictions into an internal working list (never mutating input dicts).  
5. Count only rows with `sentiment == "negative"` and `theme != "other"`, tracking the best example per theme using `min((review_date, orig_idx))`.  
6. Sort themes by `(-counts[theme], theme)` and return the top 3 `{"theme", "count", "example"}` dicts.

**Q27. How does your tie-breaking work for both theme ranking and example selection?**  
- **Theme ranking:** `key=lambda th: (-counts[th], th)` sorts descending by count (`-counts[th]`) and breaks ties alphabetically ascending (`th`).  
- **Example selection:** Comparing tuples `(review_date, orig_idx)` automatically picks the earliest calendar date first, and breaks same-date ties by smaller `orig_idx` (earlier position in the input list).

**Q28. What is the time and space complexity of `weekly_report()`?**  
For $N$ input reviews, $W \le N$ in-week reviews, $M \le W$ unlabelled in-week reviews, and $K \le 6$ complaint themes:  
- **Time:** $O(N + M \cdot \bar{L} + K \log K) = O(N + M \cdot \bar{L})$ since $K \le 6$ is constant.  
- **Space:** $O(W)$ for in-week working records plus $O(K)$ for aggregation dictionaries. Running across all `1,404` rows took `37.4 ms`.

---

### 8. Testing, Mocking & Limitations

**Q29. Why did you mock `classify()` in `tests/test_weekly_report.py`?**  
Using `monkeypatch.setattr(clf_module, "classify", ...)` decouples **report business-logic correctness** from **ML prediction accuracy**. It lets us deterministically assert that `weekly_report()` is NOT called when labels exist, IS called exactly once in a single batch for in-week unlabelled/partially-labelled rows, and ignores out-of-week unlabelled reviews.

**Q30. What is your current test count and code coverage?**  
All **`41/41`** `pytest` tests pass (`4/4` original sample tests, `22` classifier tests, `15` weekly report tests). Code coverage via `pytest --cov=reviews` is **`100%`** on `reviews/__init__.py`, `reviews/classifier.py`, `reviews/model.py`, and `reviews/preprocessing.py` (**`97.0%`** across implemented modules; `88%` total including unused `reviews/llm.py`).

**Q31. What are the main honest limitations of your current system?**  
1. Only `600` labelled training reviews (~1–2% intern label noise), bounding held-out accuracy around `85–87%`.  
2. Bag-of-n-grams lacks positional clause weighting when two complaints of equal strength appear in one review.  
3. Unseen positive synonyms next to complaint nouns (e.g., `"quick delivery"` vs `"fast delivery"`) can sit close to the `late_delivery`/`other` decision boundary.

**Q32. If given two more weeks, what would you improve first?**  
1. Run uncertainty sampling on the `804` unlabelled reviews to curate ~400 additional clean labels and re-audit the `3` conflicting groups.  
2. Add clause splitting on conjunctions (`"and"`, `"but"`, `"plus"`) so multi-complaint reviews explicitly score the first clause higher.  
3. Benchmark a quantized multilingual transformer (e.g., MuRIL / IndicBERT) against Logistic Regression if a higher latency budget is acceptable.

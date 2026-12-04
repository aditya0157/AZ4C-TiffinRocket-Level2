"""Fair benchmarking script comparing Approaches A, B, C (and optional Hybrid).

Methodology:
- Uses only labelled rows from data/reviews.csv.
- Uses a reproducible grouped 80:20 train-test split (StratifiedGroupKFold)
  grouped by canonical normalized review text so duplicate or near-identical
  texts cannot leak between training and evaluation sets.
- Performs hyperparameter selection strictly via 5-fold cross-validation inside
  the training split (never tuning on the held-out test set).
- Fits TF-IDF vectorizers only on training data.
- Separates training time from inference time and clearly separates measured
  held-out metrics from extrapolated per-1,000-review estimates.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tiffinrocket_mpl"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from reviews.classifier import DATA, SENTIMENTS, THEMES, load_reviews
from reviews.model import (
    RANDOM_STATE,
    build_hybrid_logreg_pipeline,
    build_logreg_pipeline,
    build_nb_pipeline,
)
from reviews.preprocessing import normalize_for_grouping
from reviews.rules import RuleBasedClassifier

RESEARCH_DIR = PROJECT_ROOT / "outputs" / "research"
METRICS_JSON = PROJECT_ROOT / "outputs" / "research_metrics.json"


def load_labelled_dataset(csv_path: Path = DATA) -> tuple[list[str], list[str], list[str], list[str]]:
    """Return (review_ids, texts, themes, sentiments) for fully labelled reviews."""
    rows = load_reviews(csv_path)
    labelled = [
        r for r in rows
        if r.get("theme", "").strip() in THEMES and r.get("sentiment", "").strip() in SENTIMENTS
    ]
    return (
        [r["review_id"] for r in labelled],
        [r["text"] for r in labelled],
        [r["theme"] for r in labelled],
        [r["sentiment"] for r in labelled],
    )


def find_group_conflicts(
    review_ids: list[str],
    texts: list[str],
    themes: list[str],
    sentiments: list[str],
) -> dict[str, Any]:
    """Identify duplicate/near-identical groups and any conflicting labels."""
    groups: dict[str, list[tuple[str, str, str, str]]] = {}
    for rid, text, th, se in zip(review_ids, texts, themes, sentiments):
        key = normalize_for_grouping(text)
        groups.setdefault(key, []).append((rid, text, th, se))

    repeated = {k: v for k, v in groups.items() if len(v) > 1}
    conflicts = []
    for k, items in repeated.items():
        unique_pairs = {(th, se) for _, _, th, se in items}
        if len(unique_pairs) > 1:
            conflicts.append({
                "group_key": k,
                "items": [
                    {"review_id": rid, "text": txt, "theme": th, "sentiment": se}
                    for rid, txt, th, se in items
                ],
            })

    return {
        "total_labelled": len(texts),
        "unique_groups": len(groups),
        "repeated_groups": len(repeated),
        "conflicting_groups_count": len(conflicts),
        "conflicting_groups": conflicts,
    }


def make_grouped_split(
    texts: list[str],
    themes: list[str],
    sentiments: list[str],
    n_splits: int = 5,
    test_fold: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Create a reproducible grouped 80:20 train-test split with zero group overlap."""
    groups = [normalize_for_grouping(t) for t in texts]
    strat_targets = [f"{th}__{se}" for th, se in zip(themes, sentiments)]
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)

    splits = list(splitter.split(texts, strat_targets, groups))
    train_idx, test_idx = splits[test_fold]

    train_groups = {groups[i] for i in train_idx}
    test_groups = {groups[i] for i in test_idx}
    assert train_groups.isdisjoint(test_groups), "Group leakage detected between train and test!"
    return train_idx, test_idx, groups


def tune_on_train_cv(
    X_train: list[str],
    y_train: list[str],
    groups_train: list[str],
    param_grid: list[dict[str, Any]],
    builder: Callable[..., Any],
) -> tuple[dict[str, Any], float, float]:
    """Select the best hyperparameters via 5-fold StratifiedGroupKFold on train data only."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    best_params: dict[str, Any] = {}
    best_f1 = -1.0
    best_acc = -1.0

    for params in param_grid:
        fold_f1s: list[float] = []
        fold_accs: list[float] = []
        for tr_i, val_i in cv.split(X_train, y_train, groups_train):
            X_tr = [X_train[i] for i in tr_i]
            y_tr = [y_train[i] for i in tr_i]
            X_va = [X_train[i] for i in val_i]
            y_va = [y_train[i] for i in val_i]

            model = builder(**params)
            model.fit(X_tr, y_tr)
            preds = model.predict(X_va)
            fold_f1s.append(float(f1_score(y_va, preds, average="macro", zero_division=0)))
            fold_accs.append(float(accuracy_score(y_va, preds)))

        mean_f1 = float(np.mean(fold_f1s))
        mean_acc = float(np.mean(fold_accs))
        if (mean_f1, mean_acc) > (best_f1, best_acc):
            best_f1 = mean_f1
            best_acc = mean_acc
            best_params = params

    return best_params, round(best_f1, 4), round(best_acc, 4)


def compute_task_metrics(
    y_true: list[str],
    y_pred: list[str],
    labels: tuple[str, ...],
) -> dict[str, Any]:
    """Compute accuracy, macro F1, per-class metrics, and confusion matrix."""
    report = classification_report(
        y_true, y_pred, labels=list(labels), output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(labels))
    per_class = {
        label: {
            "precision": round(float(report[label]["precision"]), 4),
            "recall": round(float(report[label]["recall"]), 4),
            "f1": round(float(report[label]["f1-score"]), 4),
            "support": int(report[label]["support"]),
        }
        for label in labels
    }
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def evaluate_rule_approach(
    X_test: list[str],
    y_theme_test: list[str],
    y_sent_test: list[str],
) -> dict[str, Any]:
    """Evaluate Approach A (Keywords & Rules) on the held-out test split."""
    clf = RuleBasedClassifier()
    t0 = time.perf_counter()
    preds = clf.predict(X_test)
    inf_sec = time.perf_counter() - t0

    pred_themes = [p["theme"] for p in preds]
    pred_sents = [p["sentiment"] for p in preds]

    return {
        "name": "Approach A: Keywords & Rules",
        "key": "approach_a_rules",
        "train_time_sec": 0.0,
        "inference_time_sec": round(inf_sec, 6),
        "est_time_per_1000_sec": round((inf_sec / len(X_test)) * 1000.0, 4),
        "monetary_cost_per_1000_usd": 0.0,
        "theme": compute_task_metrics(y_theme_test, pred_themes, THEMES),
        "sentiment": compute_task_metrics(y_sent_test, pred_sents, SENTIMENTS),
        "pred_themes": pred_themes,
        "pred_sents": pred_sents,
        "cv_summary": {"note": "Deterministic rules; no supervised fitting"},
    }


def evaluate_ml_approach(
    name: str,
    key: str,
    builder: Callable[..., Any],
    theme_grid: list[dict[str, Any]],
    sent_grid: list[dict[str, Any]],
    X_train: list[str],
    y_theme_train: list[str],
    y_sent_train: list[str],
    groups_train: list[str],
    X_test: list[str],
    y_theme_test: list[str],
    y_sent_test: list[str],
) -> dict[str, Any]:
    """Tune on training CV, fit on full train split, and evaluate on held-out test."""
    best_th_params, cv_th_f1, cv_th_acc = tune_on_train_cv(
        X_train, y_theme_train, groups_train, theme_grid, builder
    )
    best_se_params, cv_se_f1, cv_se_acc = tune_on_train_cv(
        X_train, y_sent_train, groups_train, sent_grid, builder
    )

    theme_model = builder(**best_th_params)
    sent_model = builder(**best_se_params)

    t_train0 = time.perf_counter()
    theme_model.fit(X_train, y_theme_train)
    sent_model.fit(X_train, y_sent_train)
    train_sec = time.perf_counter() - t_train0

    t_inf0 = time.perf_counter()
    pred_themes = list(theme_model.predict(X_test))
    pred_sents = list(sent_model.predict(X_test))
    inf_sec = time.perf_counter() - t_inf0

    return {
        "name": name,
        "key": key,
        "train_time_sec": round(train_sec, 4),
        "inference_time_sec": round(inf_sec, 6),
        "est_time_per_1000_sec": round((inf_sec / len(X_test)) * 1000.0, 4),
        "monetary_cost_per_1000_usd": 0.0,
        "theme": compute_task_metrics(y_theme_test, pred_themes, THEMES),
        "sentiment": compute_task_metrics(y_sent_test, pred_sents, SENTIMENTS),
        "pred_themes": pred_themes,
        "pred_sents": pred_sents,
        "cv_summary": {
            "theme_best_params": {k: str(v) for k, v in best_th_params.items()},
            "theme_cv_macro_f1": cv_th_f1,
            "theme_cv_accuracy": cv_th_acc,
            "sentiment_best_params": {k: str(v) for k, v in best_se_params.items()},
            "sentiment_cv_macro_f1": cv_se_f1,
            "sentiment_cv_accuracy": cv_se_acc,
        },
    }


def plot_comparison_charts(results: list[dict[str, Any]], output_dir: Path = RESEARCH_DIR) -> list[Path]:
    """Save bar chart comparing accuracy/F1 and confusion matrices for A, B, C."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    core = results[:3]  # Approaches A, B, C

    # 1. Model comparison bar chart
    names = [r["name"].replace("Approach ", "") for r in core]
    th_acc = [r["theme"]["accuracy"] for r in core]
    th_f1 = [r["theme"]["macro_f1"] for r in core]
    se_acc = [r["sentiment"]["accuracy"] for r in core]
    se_f1 = [r["sentiment"]["macro_f1"] for r in core]

    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    b1 = ax.bar(x - 1.5 * w, th_acc, w, label="Theme Accuracy", color="#2563eb")
    b2 = ax.bar(x - 0.5 * w, th_f1, w, label="Theme Macro F1", color="#60a5fa")
    b3 = ax.bar(x + 0.5 * w, se_acc, w, label="Sentiment Accuracy", color="#16a34a")
    b4 = ax.bar(x + 1.5 * w, se_f1, w, label="Sentiment Macro F1", color="#86efac")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=7.5)

    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Score")
    ax.set_title("Held-Out Test Performance Across NLP Approaches")
    ax.legend(ncol=2, fontsize=8.5)
    fig.tight_layout()
    p_comp = output_dir / "model_comparison.png"
    fig.savefig(p_comp, dpi=150)
    plt.close(fig)
    saved.append(p_comp)

    # 2. Confusion matrices (Theme and Sentiment)
    for task, labels, fname in (
        ("theme", THEMES, "theme_confusion_matrices.png"),
        ("sentiment", SENTIMENTS, "sentiment_confusion_matrices.png"),
    ):
        fig, axes = plt.subplots(1, len(core), figsize=(5.2 * len(core), 4.6))
        for ax, res in zip(axes, core):
            cm = np.array(res[task]["confusion_matrix"])
            ax.imshow(cm, cmap="Blues")
            ax.set_title(f"{res['name'].replace('Approach ', '')}\n({task}, acc={res[task]['accuracy']:.3f})", fontsize=9.5)
            ax.set_xticks(range(len(labels)))
            ax.set_yticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
            ax.set_yticklabels(labels, fontsize=8)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            thresh = cm.max() / 2.0 if cm.max() > 0 else 0
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(
                        j, i, str(cm[i, j]),
                        ha="center", va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontsize=8,
                    )
        fig.tight_layout()
        p_cm = output_dir / fname
        fig.savefig(p_cm, dpi=150)
        plt.close(fig)
        saved.append(p_cm)

    return saved


def print_summary(
    split_info: dict[str, Any],
    conflicts_info: dict[str, Any],
    results: list[dict[str, Any]],
    X_test: list[str],
    rids_test: list[str],
    y_theme_test: list[str],
    y_sent_test: list[str],
    saved_charts: list[Path],
) -> None:
    """Print complete experimental findings, per-class tables, and error cases."""
    print("=" * 80)
    print("TIFFINROCKET PHASE 3 - APPROACH BENCHMARKING REPORT")
    print("=" * 80)

    print("\n1. EVALUATION SPLIT & DATA LEAKAGE AUDIT")
    print(f"  Total labelled reviews     : {conflicts_info['total_labelled']}")
    print(f"  Unique canonical texts     : {conflicts_info['unique_groups']}")
    print(f"  Repeated text groups       : {conflicts_info['repeated_groups']}")
    print(f"  Conflicting label groups   : {conflicts_info['conflicting_groups_count']}")
    for c in conflicts_info["conflicting_groups"]:
        print(f"    Conflict key '{c['group_key']}': {c['items']}")
    print(f"  Train split size           : {split_info['train_size']} ({split_info['train_pct']:.1%})")
    print(f"  Held-out test split size   : {split_info['test_size']} ({split_info['test_pct']:.1%})")
    print(f"  Train/Test group overlap   : {split_info['group_overlap']}")

    print("\n2. TRAINING-SET 5-FOLD CV TUNING RESULTS")
    for res in results:
        print(f"  - {res['name']}: {res['cv_summary']}")

    print("\n3. HELD-OUT TEST COMPARISON (MEASURED vs EXTRAPOLATED)")
    header = (
        f"{'Approach':<42} | {'Th Acc':>6} | {'Th F1':>6} | {'Se Acc':>6} | {'Se F1':>6} | "
        f"{'Train(s)':>8} | {'Test Inf(s)':>11} | {'Est/1k(s)':>9} | {'$/1k':>5}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['name']:<42} | {r['theme']['accuracy']:>6.4f} | {r['theme']['macro_f1']:>6.4f} | "
            f"{r['sentiment']['accuracy']:>6.4f} | {r['sentiment']['macro_f1']:>6.4f} | "
            f"{r['train_time_sec']:>8.4f} | {r['inference_time_sec']:>11.6f} | "
            f"{r['est_time_per_1000_sec']:>9.4f} | ${r['monetary_cost_per_1000_usd']:>4.2f}"
        )

    print("\n4. PER-CLASS METRICS ON HELD-OUT TEST SET")
    for r in results[:3]:
        print(f"\n  [{r['name']}]")
        print("    Theme per-class:")
        for lbl, m in r["theme"]["per_class"].items():
            print(f"      {lbl:<15} P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}  (n={m['support']})")
        print("    Sentiment per-class:")
        for lbl, m in r["sentiment"]["per_class"].items():
            print(f"      {lbl:<15} P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}  (n={m['support']})")

    # Inspect misclassifications for Approach C (Word+Char LogReg)
    logreg_res = next(r for r in results if r["key"] == "approach_c_logreg")
    print("\n5. GENUINE MISCLASSIFICATION EXAMPLES (Approach C - Held-Out Test)")
    shown = 0
    for rid, text, t_true, s_true, t_pred, s_pred in zip(
        rids_test,
        X_test,
        y_theme_test,
        y_sent_test,
        logreg_res["pred_themes"],
        logreg_res["pred_sents"],
    ):
        if t_true != t_pred or s_true != s_pred:
            print(
                f"  - {rid} | True=({t_true}, {s_true}) | Pred=({t_pred}, {s_pred}) | Text: {text}"
            )
            shown += 1
            if shown >= 10:
                break

    print("\n6. SAVED ARTIFACTS")
    print(f"  - {METRICS_JSON.relative_to(PROJECT_ROOT)}")
    for c in saved_charts:
        print(f"  - {c.relative_to(PROJECT_ROOT)}")


def main() -> None:
    rids, texts, themes, sentiments = load_labelled_dataset()
    conflicts_info = find_group_conflicts(rids, texts, themes, sentiments)
    train_idx, test_idx, groups = make_grouped_split(texts, themes, sentiments)

    rids_test = [rids[i] for i in test_idx]
    X_train = [texts[i] for i in train_idx]
    X_test = [texts[i] for i in test_idx]
    y_theme_train = [themes[i] for i in train_idx]
    y_theme_test = [themes[i] for i in test_idx]
    y_sent_train = [sentiments[i] for i in train_idx]
    y_sent_test = [sentiments[i] for i in test_idx]
    groups_train = [groups[i] for i in train_idx]

    split_info = {
        "train_size": len(X_train),
        "test_size": len(X_test),
        "train_pct": round(len(X_train) / len(texts), 4),
        "test_pct": round(len(X_test) / len(texts), 4),
        "group_overlap": 0,
        "random_state": RANDOM_STATE,
    }

    nb_grid = [
        {"alpha": a, "ngram_range": ng}
        for a in (0.1, 0.25, 0.5, 1.0, 2.0)
        for ng in ((1, 1), (1, 2))
    ]
    logreg_grid = [
        {"c_value": c, "class_weight": cw}
        for c in (0.5, 1.0, 2.0, 4.0, 8.0)
        for cw in (None, "balanced")
    ]

    res_a = evaluate_rule_approach(X_test, y_theme_test, y_sent_test)
    res_b = evaluate_ml_approach(
        "Approach B: TF-IDF + Multinomial NB",
        "approach_b_nb",
        build_nb_pipeline,
        nb_grid,
        nb_grid,
        X_train, y_theme_train, y_sent_train, groups_train,
        X_test, y_theme_test, y_sent_test,
    )
    res_c = evaluate_ml_approach(
        "Approach C: Word+Char TF-IDF + LogReg",
        "approach_c_logreg",
        build_logreg_pipeline,
        logreg_grid,
        logreg_grid,
        X_train, y_theme_train, y_sent_train, groups_train,
        X_test, y_theme_test, y_sent_test,
    )
    res_hybrid = evaluate_ml_approach(
        "Candidate Hybrid: LogReg + Rule Signals",
        "candidate_hybrid",
        build_hybrid_logreg_pipeline,
        logreg_grid,
        logreg_grid,
        X_train, y_theme_train, y_sent_train, groups_train,
        X_test, y_theme_test, y_sent_test,
    )

    results = [res_a, res_b, res_c, res_hybrid]
    saved_charts = plot_comparison_charts(results)

    # Persist aggregate metrics without dumping full dataset texts.
    serializable_results = []
    for r in results:
        copy_r = {k: v for k, v in r.items() if k not in ("pred_themes", "pred_sents")}
        serializable_results.append(copy_r)

    METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "split": split_info,
                "label_audit": {
                    k: v for k, v in conflicts_info.items() if k != "conflicting_groups"
                },
                "results": serializable_results,
            },
            f,
            indent=2,
        )

    print_summary(
        split_info, conflicts_info, results, X_test, rids_test, y_theme_test, y_sent_test, saved_charts
    )


if __name__ == "__main__":
    main()

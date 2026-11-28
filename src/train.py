"""Train and compare sentiment classifiers.

Usage:
    python -m src.train                 # quick run on the bundled sample data
    python -m src.train --data imdb     # full 50k IMDB reviews (downloads ~80 MB)

Pipeline: clean_text -> TF-IDF (unigrams + bigrams) -> classifier
Models compared: Multinomial Naive Bayes, Logistic Regression, Linear SVM.
The best model (by test F1) is saved to models/sentiment_model.joblib.
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save plots without needing a display
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data_loader import load_dataset
from src.preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = MODELS_DIR / "sentiment_model.joblib"
SEED = 42


def build_models(max_features: int) -> dict[str, Pipeline]:
    def tfidf():
        return TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2),
            max_features=max_features,
            sublinear_tf=True,
        )

    return {
        "Naive Bayes": Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB(alpha=0.5))]),
        "Logistic Regression": Pipeline([
            ("tfidf", tfidf()),
            ("clf", LogisticRegression(C=4.0, max_iter=1000, random_state=SEED)),
        ]),
        "Linear SVM": Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(C=0.5, random_state=SEED))]),
    }


def top_words(pipeline: Pipeline, n: int = 15):
    """Return the n most positive and most negative words the model learned."""
    vocab = np.array(pipeline.named_steps["tfidf"].get_feature_names_out())
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):
        weights = clf.coef_.ravel()
    else:  # Naive Bayes: log-probability difference between classes
        weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    order = np.argsort(weights)
    neg = list(zip(vocab[order[:n]], weights[order[:n]]))
    pos = list(zip(vocab[order[-n:]][::-1], weights[order[-n:]][::-1]))
    return pos, neg


def plot_comparison(results: dict, path: Path):
    names = list(results)
    acc = [results[m]["accuracy"] for m in names]
    f1 = [results[m]["f1"] for m in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    b1 = ax.bar(x - 0.2, acc, 0.4, label="Accuracy", color="#4C72B0")
    b2 = ax.bar(x + 0.2, f1, 0.4, label="F1 score", color="#DD8452")
    ax.bar_label(b1, fmt="%.3f", fontsize=9)
    ax.bar_label(b2, fmt="%.3f", fontsize=9)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.08)
    ax.set_title("Model comparison on test set")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(y_true, y_pred, labels, title, path: Path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_top_words(pos, neg, title, path: Path):
    words = [w for w, _ in neg][::-1] + [w for w, _ in pos][::-1]
    vals = [v for _, v in neg][::-1] + [v for _, v in pos][::-1]
    colors = ["#C44E52" if v < 0 else "#55A868" for v in vals]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(words) + 1))
    ax.barh(words, vals, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("weight  (red = negative, green = positive)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train sentiment analysis models")
    parser.add_argument("--data", choices=["sample", "imdb"], default="sample")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--max-features", type=int, default=50000)
    args = parser.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    df = load_dataset(args.data).dropna()
    print(f"Loaded {len(df):,} reviews from '{args.data}' dataset")
    print(df["sentiment"].value_counts().to_string(), "\n")

    X, y = df["review"], df["sentiment"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=SEED
    )

    results, fitted = {}, {}
    for name, model in build_models(args.max_features).items():
        start = time.time()
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        results[name] = {
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred, pos_label="positive"), 4),
            "cv_accuracy_mean": round(cv.mean(), 4),
            "cv_accuracy_std": round(cv.std(), 4),
            "train_seconds": round(time.time() - start, 2),
        }
        fitted[name] = model
        r = results[name]
        print(f"{name:<20} test acc={r['accuracy']:.3f}  F1={r['f1']:.3f}  "
              f"5-fold CV acc={r['cv_accuracy_mean']:.3f} ± {r['cv_accuracy_std']:.3f}")

    best_name = max(results, key=lambda m: (results[m]["f1"], results[m]["cv_accuracy_mean"]))
    best = fitted[best_name]
    best_pred = best.predict(X_test)
    print(f"\nBest model: {best_name}\n")
    print(classification_report(y_test, best_pred, digits=3))

    labels = ["negative", "positive"]
    plot_comparison(results, RESULTS_DIR / "model_comparison.png")
    plot_confusion(y_test, best_pred, labels, f"Confusion matrix: {best_name}",
                   RESULTS_DIR / "confusion_matrix.png")
    pos, neg = top_words(best)
    plot_top_words(pos, neg, f"Most influential words ({best_name})",
                   RESULTS_DIR / "top_words.png")

    joblib.dump(best, MODEL_PATH)
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump({"dataset": args.data, "n_reviews": len(df), "best_model": best_name,
                   "results": results}, f, indent=2)

    print(f"Saved model   -> {MODEL_PATH.relative_to(ROOT)}")
    print(f"Saved results -> {RESULTS_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()

"""Predict the sentiment of new text with the trained model.

Usage:
    python -m src.predict "This movie was absolutely wonderful!"
    python -m src.predict            # interactive mode, type reviews one by one
"""

import sys
from pathlib import Path

import joblib
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "sentiment_model.joblib"


def load_model(path: Path = MODEL_PATH):
    if not path.exists():
        sys.exit("No trained model found. Run `python -m src.train` first.")
    return joblib.load(path)


def predict(model, texts: list[str]) -> list[dict]:
    """Return label + confidence for each text."""
    labels = model.predict(texts)
    clf = model.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        conf = model.predict_proba(texts).max(axis=1)
    else:  # LinearSVC has no probabilities: squash the margin into 0.5..1
        margin = np.abs(model.decision_function(texts))
        conf = 1 / (1 + np.exp(-2 * margin))
    return [{"text": t, "sentiment": l, "confidence": round(float(c), 3)}
            for t, l, c in zip(texts, labels, conf)]


def _show(r: dict):
    icon = "😊" if r["sentiment"] == "positive" else "😞"
    print(f"{icon} {r['sentiment'].upper()} (confidence {r['confidence']:.0%})")


def main():
    model = load_model()
    if len(sys.argv) > 1:
        _show(predict(model, [" ".join(sys.argv[1:])])[0])
        return
    print("Type a review and press Enter (empty line to quit).")
    while True:
        text = input("> ").strip()
        if not text:
            break
        _show(predict(model, [text])[0])


if __name__ == "__main__":
    main()

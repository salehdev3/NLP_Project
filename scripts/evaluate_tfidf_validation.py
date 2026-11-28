"""Fit the TF-IDF baseline and score the development validation split."""
import csv
import json
import re
from pathlib import Path

import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["legitimate", "scam"]


def load(name):
    path = ROOT / "data" / "development" / f"{name}.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def model_text(row):
    # Collapse source-specific redaction tokens to reduce label shortcuts.
    return re.sub(r"\[[A-Z_]+\]", " [MASK] ", row["text"])


def main():
    train, validation = load("train"), load("validation")
    assert {r["template_group"] for r in train}.isdisjoint(
        {r["template_group"] for r in validation}
    )
    classifier = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5)),
        LogisticRegression(class_weight="balanced", random_state=27),
    )
    classifier.fit([model_text(r) for r in train], [r["label"] for r in train])
    predicted = classifier.predict([model_text(r) for r in validation])
    expected = [r["label"] for r in validation]
    result = {
        "split": "validation",
        "sklearn_version": sklearn.__version__,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "label_order": LABELS,
        "confusion_matrix": confusion_matrix(expected, predicted, labels=LABELS).tolist(),
        "macro_f1": f1_score(expected, predicted, labels=LABELS, average="macro"),
        "scam_recall": recall_score(expected, predicted, pos_label="scam"),
        "predictions": [
            {"id": row["id"], "sector": row["sector"], "expected": label, "predicted": prediction}
            for row, label, prediction in zip(validation, expected, predicted, strict=True)
        ],
    }
    encoded = json.dumps(result, indent=2) + "\n"
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    (results / "tfidf_validation.json").write_text(encoded, encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "predictions"}))


if __name__ == "__main__":
    main()

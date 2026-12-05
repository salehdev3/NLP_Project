"""Compare the second reviewer's labels with the golden-test labels (Cohen's kappa).

    python -m scripts.cohens_kappa data/golden/review_sheet.csv
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data/golden/golden_test.csv"
LABELS = ("legitimate", "scam")


def kappa(first, second):
    assert len(first) == len(second) and first, "need two equal, non-empty label lists"
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / n
    expected = sum((first.count(label) / n) * (second.count(label) / n) for label in LABELS)
    if expected == 1:
        return observed, None
    return observed, (observed - expected) / (1 - expected)


def main(sheet):
    with GOLD.open(encoding="utf-8-sig", newline="") as file:
        reference = {row["id"]: row["label"] for row in csv.DictReader(file)}
    with Path(sheet).open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    problems = [row["id"] for row in rows if row["reviewer_label"].strip() not in LABELS]
    if problems:
        sys.exit(f"Fill reviewer_label with 'legitimate' or 'scam' for: {', '.join(problems)}")
    first = [reference[row["id"]] for row in rows]
    second = [row["reviewer_label"].strip() for row in rows]
    observed, value = kappa(first, second)
    matrix = [[sum(a == x and b == y for a, b in zip(first, second)) for y in LABELS] for x in LABELS]
    disagreements = [row["id"] for row, a, b in zip(rows, first, second) if a != b]
    report = {"messages": len(rows), "agreement": round(observed, 3),
              "cohens_kappa": None if value is None else round(value, 3),
              "confusion_rows_reference_cols_reviewer": {"labels": LABELS, "matrix": matrix},
              "disagreements": disagreements}
    out = ROOT / "results/golden_review_agreement.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data/golden/review_sheet.csv")

"""Compare the second reviewer's labels with the reference labels (Cohen's kappa).

    python -m scripts.cohens_kappa data/golden/review_sheet.csv [more sheets ...]

Sheets with golden-test ids are combined into results/golden_review_agreement.json; sheets with
training or validation ids into results/development_review_agreement.json.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCES = (ROOT / "data/golden/golden_test.csv", ROOT / "data/development/train_augmented.csv",
              ROOT / "data/development/validation.csv")
LABELS = ("legitimate", "scam")


def kappa(first, second):
    assert len(first) == len(second) and first, "need two equal, non-empty label lists"
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second)) / n
    expected = sum((first.count(label) / n) * (second.count(label) / n) for label in LABELS)
    if expected == 1:
        return observed, None
    return observed, (observed - expected) / (1 - expected)


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def report(rows, reference, sheets):
    first = [reference[row["id"]] for row in rows]
    second = [row["reviewer_label"].strip() for row in rows]
    observed, value = kappa(first, second)
    matrix = [[sum(a == x and b == y for a, b in zip(first, second)) for y in LABELS] for x in LABELS]
    return {"sheets": sheets, "messages": len(rows), "agreement": round(observed, 3),
            "cohens_kappa": None if value is None else round(value, 3),
            "confusion_rows_reference_cols_reviewer": {"labels": LABELS, "matrix": matrix},
            "disagreements": [row["id"] for row, a, b in zip(rows, first, second) if a != b]}


def main(sheets):
    reference = {}
    for path in REFERENCES:
        reference.update({row["id"]: row["label"] for row in read(path)})
    groups = {"golden": [], "development": []}
    names = {"golden": [], "development": []}
    for sheet in sheets:
        rows = read(sheet)
        problems = [row["id"] for row in rows if row["reviewer_label"].strip() not in LABELS]
        if problems:
            sys.exit(f"{sheet}: fill reviewer_label with 'legitimate' or 'scam' for: {', '.join(problems)}")
        unknown = [row["id"] for row in rows if row["id"] not in reference]
        if unknown:
            sys.exit(f"{sheet}: unknown ids: {', '.join(unknown)}")
        for row in rows:
            groups["golden" if row["id"].startswith("G-") else "development"].append(row)
        kind = "golden" if rows and rows[0]["id"].startswith("G-") else "development"
        names[kind].append(Path(sheet).name)
    for kind, rows in groups.items():
        if rows:
            result = report(rows, reference, names[kind])
            (ROOT / f"results/{kind}_review_agreement.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(kind, json.dumps(result, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:] or [ROOT / "data/golden/review_sheet.csv"])

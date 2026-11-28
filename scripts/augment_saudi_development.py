"""Add one representative from each eligible synthetic training template."""
import csv
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def normalized(text):
    stripped = re.sub(r"[\u064b-\u065f\u0640]", "", unicodedata.normalize("NFKC", text))
    return re.findall(r"\w+", stripped.casefold())


def signature(text):
    words = normalized(text)
    return tuple(words), set(zip(words, words[1:], words[2:]))


def overlaps(candidate, references):
    words, grams = signature(candidate)
    return any(
        words == reference
        or (grams and other and len(grams & other) / len(grams | other) >= 0.50)
        for reference, other in references
    )


def main():
    data = ROOT / "data"
    development = data / "development"
    train = read(development / "train.csv")
    validation = read(development / "validation.csv")
    golden = read(data / "golden/golden_test.csv")
    references = [signature(row["text"]) for row in train + validation + golden]
    fields = [*train[0], "source_type", "source_ref", "label_status", "reason"]
    rows = [
        {**row, "source_type": "imported", "source_ref": "Kaggle Arabic SMS Spam Dataset",
         "label_status": "accepted_user_review", "reason": ""}
        for row in train
    ]
    used_groups = set()
    for row in read(data / "sms_dataset_750_draft.csv"):
        group = row["template_group"]
        if row["split"] != "train" or group in used_groups:
            continue
        # Only inspect the initial representative, never a padded variation.
        used_groups.add(group)
        if overlaps(row["text"], references):
            continue
        assert row["label_a"] in {"legitimate", "scam"} and row["reason"]
        rows.append({
            "id": row["id"], "text": row["text"], "label": row["label_a"],
            "sector": row["sector"], "template_group": f"synthetic-{group}",
            "source_type": "synthetic", "source_ref": row["source_ref"],
            "label_status": "synthetic_proposed", "reason": row["reason"],
        })
        references.append(signature(row["text"]))

    assert len(rows) == len({row["id"] for row in rows})
    assert {r["template_group"] for r in rows}.isdisjoint(
        {r["template_group"] for r in validation}
    )
    with (development / "train_augmented.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("Rows by source:", dict(Counter(r["source_type"] for r in rows)))
    print("Synthetic additions:", dict(Counter(
        (r["sector"], r["label"]) for r in rows if r["source_type"] == "synthetic"
    )))


if __name__ == "__main__":
    main()

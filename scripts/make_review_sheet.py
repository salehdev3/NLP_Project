"""Create the blind second-reviewer sheet: 50 golden messages, one per pair, 25 of each label.

    python -m scripts.make_review_sheet

Writes data/golden/review_sheet.csv (id, text, reviewer_label). The reference labels are not in the
sheet. The reviewer must not be the person who wrote or approved the golden test.
"""
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data/golden/golden_test.csv"
SHEET = ROOT / "data/golden/review_sheet.csv"
PER_SECTOR = {"bank": 17, "delivery": 17, "government": 16}


def main(seed=27):
    with GOLD.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    rng = random.Random(seed)
    by_pair = {}
    for row in rows:
        by_pair.setdefault((row["sector"], row["pair_id"]), []).append(row)
    chosen = []
    for sector, count in PER_SECTOR.items():
        pairs = sorted(key for key in by_pair if key[0] == sector)
        for key in rng.sample(pairs, count):
            chosen.append(by_pair[key])
    rng.shuffle(chosen)
    selected = []
    for index, pair in enumerate(chosen):
        wanted = "scam" if index % 2 else "legitimate"
        selected.append(next(row for row in pair if row["label"] == wanted))
    rng.shuffle(selected)
    with SHEET.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "text", "reviewer_label"])
        for row in selected:
            writer.writerow([row["id"], row["text"], ""])
    labels = [row["label"] for row in selected]
    print(f"{len(selected)} messages: {labels.count('scam')} scam, {labels.count('legitimate')} legitimate")


if __name__ == "__main__":
    main()

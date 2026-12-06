"""Create blind second-reviewer sheets (the reference labels are never in a sheet).

    python -m scripts.make_review_sheet                  # 50 golden messages (first sheet, unchanged)
    python -m scripts.make_review_sheet --set golden-rest  # the other 100 golden messages
    python -m scripts.make_review_sheet --set dev          # the 85 training + 12 validation messages

Each sheet has the columns id, text, reviewer_label. The reviewer must not be the person who wrote
or approved the labels.
"""
import argparse
import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data/golden/golden_test.csv"
TRAIN = ROOT / "data/development/train_augmented.csv"
VALIDATION = ROOT / "data/development/validation.csv"
PER_SECTOR = {"bank": 17, "delivery": 17, "government": 16}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def golden_50(rows, seed=27):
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
    return selected


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "text", "reviewer_label"])
        for row in rows:
            writer.writerow([row["id"], row["text"], ""])
    labels = [row["label"] for row in rows]
    print(f"{path.name}: {len(rows)} messages ({labels.count('scam')} scam, {labels.count('legitimate')} legitimate)")


def main(which="golden50", seed=27):
    gold = read(GOLD)
    first = golden_50(gold, seed)
    if which == "golden50":
        write(ROOT / "data/golden/review_sheet.csv", first)
    elif which == "golden-rest":
        used = {row["id"] for row in first}
        rest = [row for row in gold if row["id"] not in used]
        random.Random(seed + 1).shuffle(rest)
        write(ROOT / "data/golden/review_sheet_rest.csv", rest)
    else:
        dev = read(TRAIN) + read(VALIDATION)
        random.Random(seed + 2).shuffle(dev)
        write(ROOT / "data/development/review_sheet_dev.csv", dev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", dest="which", choices=("golden50", "golden-rest", "dev"), default="golden50")
    main(parser.parse_args().which)

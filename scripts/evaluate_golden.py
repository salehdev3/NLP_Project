"""Evaluate frozen baselines on the approved Saudi SMS golden test."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data/golden/golden_test.csv"
TRAIN = ROOT / "data/development/train_augmented.csv"
RESULTS = ROOT / "results"
LABELS = ("legitimate", "scam")
SYSTEMS = ("tfidf", "qwen_base", "qwen_lora")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save(name, data):
    path = RESULTS / name
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def score(rows, strict=False, *, allow_review=False):
    def prediction(row):
        return "invalid" if strict and not row["strict_json_valid"] else row["predicted"]

    prediction_order = (*LABELS, "invalid", "review") if allow_review else (*LABELS, "invalid")
    assert all(prediction(row) in prediction_order for row in rows)
    matrix = [
        [sum(row["expected"] == expected and prediction(row) == predicted for row in rows)
         for predicted in prediction_order]
        for expected in LABELS
    ]
    f1 = []
    for index in range(2):
        denominator = sum(matrix[index]) + sum(row[index] for row in matrix)
        f1.append(2 * matrix[index][index] / denominator if denominator else 0)
    report = {
        "rows": len(rows),
        "correct": matrix[0][0] + matrix[1][1],
        "macro_f1": sum(f1) / 2,
        "scam_recall": matrix[1][1] / sum(matrix[1]) if sum(matrix[1]) else None,
        "false_alarms": matrix[0][1],
        "scams_predicted_legitimate": matrix[1][0],
        "invalid_legitimate": matrix[0][2],
        "invalid_scam": matrix[1][2],
        "confusion_matrix": matrix,
    }
    if allow_review:
        report["review_legitimate"] = matrix[0][3]
        report["review_scam"] = matrix[1][3]
        report["prediction_order"] = prediction_order
    return report


def tfidf(gold, train):
    from evaluate_tfidf_validation import (
        LogisticRegression, TfidfVectorizer, make_pipeline, model_text,
    )

    classifier = make_pipeline(
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5)),
        LogisticRegression(class_weight="balanced", random_state=27),
    )
    classifier.fit([model_text(row) for row in train], [row["label"] for row in train])
    predictions = classifier.predict([model_text(row) for row in gold])
    return [
        {"id": row["id"], "sector": row["sector"], "expected": row["label"], "predicted": str(prediction)}
        for row, prediction in zip(gold, predictions, strict=True)
    ]


def qwen(gold, model_path, adapter_path):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train_lora import evaluate

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, local_files_only=True,
    )
    if adapter_path is not None:
        model = PeftModel.from_pretrained(model, adapter_path, local_files_only=True)
    predictions = []
    for start in range(0, len(gold), 24):
        chunk = gold[start:start + 24]
        # Use the same decoding and parser as validation.
        predictions.extend(evaluate(model, tokenizer, chunk)["predictions"])
        print(f"Scored {len(predictions)}/{len(gold)}", flush=True)
    return predictions


def compare():
    gold = read(GOLD)
    reference = {row["id"]: (row["label"], row["sector"]) for row in gold}
    reports = {
        name: json.loads((RESULTS / f"golden_{name}.json").read_text(encoding="utf-8"))
        for name in SYSTEMS
    }
    gold_hash = hashlib.sha256(GOLD.read_bytes()).hexdigest()
    train_hash = hashlib.sha256(TRAIN.read_bytes()).hexdigest()
    output = {"gold_sha256": gold_hash, "train_sha256": train_hash,
              "expected_order": LABELS, "predicted_order": (*LABELS, "invalid"), "systems": {}}
    pairs = defaultdict(list)
    for row in gold:
        pairs[row["pair_id"]].append(row["id"])
    assert len(pairs) == 75 and all(len(ids) == 2 for ids in pairs.values())
    correct = {}
    for name, report in reports.items():
        rows = report["predictions"]
        assert len(rows) == len(reference)
        assert {row["id"]: (row["expected"], row["sector"]) for row in rows} == reference
        assert report["gold_sha256"] == gold_hash and report["train_sha256"] == train_hash
        summary = score(rows)
        summary["by_sector"] = {
            sector: score([row for row in rows if row["sector"] == sector])
            for sector in ("bank", "delivery", "government")
        }
        if name != "tfidf":
            summary["strict_json_valid"] = sum(row["strict_json_valid"] for row in rows)
            summary["strict_json_metrics"] = score(rows, strict=True)
        correct[name] = {row["id"]: row["expected"] == row["predicted"] for row in rows}
        summary["pairs_both_correct"] = sum(
            all(correct[name][key] for key in ids) for ids in pairs.values()
        )
        output["systems"][name] = summary

    output["lora_vs_base"] = {
        "wrong_to_right": sum(not correct["qwen_base"][key] and correct["qwen_lora"][key] for key in reference),
        "right_to_wrong": sum(correct["qwen_base"][key] and not correct["qwen_lora"][key] for key in reference),
    }
    save("golden_comparison.json", output)
    print(json.dumps({name: {key: value for key, value in report.items() if key not in {"by_sector", "strict_json_metrics"}}
                      for name, report in output["systems"].items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=(*SYSTEMS, "compare"))
    parser.add_argument("--base", type=Path)
    parser.add_argument("--adapter", type=Path, default=ROOT / "artifacts/qwen3-0.6b-lora-augmented")
    args = parser.parse_args()
    if args.system == "compare":
        compare()
        return
    gold = read(GOLD)
    train = read(TRAIN)
    assert len(gold) == len({row["id"] for row in gold}) == 150
    assert len(train) == 85
    assert {row["text"] for row in train}.isdisjoint({row["text"] for row in gold})
    if args.system == "tfidf":
        predictions = tfidf(gold, train)
    else:
        if args.base is None:
            parser.error("--base is required for Qwen evaluation")
        adapter = args.adapter if args.system == "qwen_lora" else None
        predictions = qwen(gold, args.base, adapter)
    save(f"golden_{args.system}.json", {
        "system": args.system,
        "gold_sha256": hashlib.sha256(GOLD.read_bytes()).hexdigest(),
        "train_sha256": hashlib.sha256(TRAIN.read_bytes()).hexdigest(),
        "predictions": predictions,
    })
    print(args.system, score(predictions), flush=True)


if __name__ == "__main__":
    main()

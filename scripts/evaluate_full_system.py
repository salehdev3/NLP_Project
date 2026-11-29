"""Measure the effect of the local verification layer on frozen LoRA predictions."""
import argparse
import hashlib
import json

from evaluate_golden import GOLD, RESULTS, ROOT, read, save, score
from verify_saudi_sms import cautious_triage, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--app-policy", action="store_true", help="Use the policy deployed in Streamlit.")
    args = parser.parse_args()
    if args.validation:
        rows = read(ROOT / "data/development/validation.csv")
        base = json.loads((RESULTS / "qwen_lora_augmented_validation.json").read_text())["lora"]
        report_name = "full_system_validation.json"
    else:
        rows = read(GOLD)
        base = json.loads((RESULTS / "golden_qwen_lora.json").read_text())
        assert base["gold_sha256"] == hashlib.sha256(GOLD.read_bytes()).hexdigest()
        report_name = "golden_full_system.json"
    if args.app_policy:
        report_name = report_name.replace("full_system", "app_policy")

    source = {row["id"]: row for row in rows}
    previous = base["predictions"]
    assert len(source) == len(previous)
    assert {row["id"]: (row["label"], row["sector"]) for row in rows} == {
        row["id"]: (row["expected"], row["sector"]) for row in previous
    }

    decide = cautious_triage if args.app_policy else verify
    predictions = []
    for row in previous:
        raw = row["raw_output"]
        reason = json.loads(raw)["reason"] if row["strict_json_valid"] else ""
        decision = decide(source[row["id"]]["text"], row["predicted"], reason)
        predictions.append({
            "id": row["id"], "sector": row["sector"], "expected": row["expected"],
            "model_predicted": row["predicted"], "predicted": decision["label"],
            "reason": decision["reason"], "evidence": decision["evidence"],
        })

    changed = [row for row in predictions if row["model_predicted"] != row["predicted"]]
    output = {
        "split": "validation" if args.validation else "golden",
        "model": score(previous),
        "full_system": score(predictions, allow_review=args.app_policy),
        "by_sector": {
            sector: score([row for row in predictions if row["sector"] == sector],
                          allow_review=args.app_policy)
            for sector in ("bank", "delivery", "government")
            if any(row["expected"] == "scam" and row["sector"] == sector for row in predictions)
        },
        "wrong_to_right": sum(row["predicted"] == row["expected"] for row in changed),
        "right_to_wrong": sum(row["model_predicted"] == row["expected"] for row in changed),
        "predictions": predictions,
    }
    if args.app_policy:
        output["policy"] = "streamlit"
        output["input_metadata"] = "none; sender and claimed organization are absent from this split"
    if not args.validation:
        output["gold_sha256"] = base["gold_sha256"]
    save(report_name, output)
    print(json.dumps({key: value for key, value in output.items() if key not in {"predictions", "by_sector"}}, indent=2))


if __name__ == "__main__":
    main()

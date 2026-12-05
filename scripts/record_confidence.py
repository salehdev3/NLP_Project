"""Record the model's confidence in its own label and show how a threshold triggers the agent.

Run from the repository root (about 10 minutes on CPU for 162 messages):

    python -m scripts.record_confidence

Writes results/confidence_validation.json and results/confidence_golden.json.
Choose the agent threshold from the validation table, not from the golden test.
"""
import argparse
import json
import os
from pathlib import Path

THRESHOLDS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95)


def threshold_table(records, thresholds=THRESHOLDS):
    """For each threshold: how many messages trigger the agent and how accurate the model is on each side."""
    table = []
    for threshold in thresholds:
        triggered = [r for r in records if r["predicted"] == "invalid"
                     or (r["confidence"] is not None and r["confidence"] < threshold)]
        kept = [r for r in records if r not in triggered]

        def accuracy(rows):
            return round(sum(r["predicted"] == r["expected"] for r in rows) / len(rows), 3) if rows else None

        table.append({"threshold": threshold, "triggered": len(triggered), "kept": len(kept),
                      "accuracy_triggered": accuracy(triggered), "accuracy_kept": accuracy(kept)})
    return table


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from scripts.agent import label_confidence
    from scripts.evaluate_golden import GOLD, RESULTS, ROOT, read, save
    from scripts.train_lora import decode_payload, prompt_ids

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(os.environ.get("SAUDI_SMS_BASE_MODEL", ROOT.parent / "qwen3" / "hf-0.6b")))
    parser.add_argument("--adapter", type=Path, default=Path(os.environ.get("SAUDI_SMS_ADAPTER", ROOT / "artifacts/qwen3-0.6b-lora-augmented")))
    args = parser.parse_args()

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, local_files_only=True)
    model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True).eval()

    splits = {"validation": ROOT / "data/development/validation.csv", "golden": GOLD}
    for name, path in splits.items():
        records = []
        rows = read(path)
        for index, row in enumerate(rows, 1):
            ids = torch.tensor([prompt_ids(tokenizer, {"text": row["text"]})])
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=160,
                    use_cache=True, pad_token_id=tokenizer.pad_token_id, temperature=None, top_p=None, top_k=None,
                    return_dict_in_generate=True, output_scores=True)
            sequence = generated.sequences[0, ids.shape[1]:]
            probabilities = [torch.softmax(step[0].float(), dim=-1)[token].item()
                             for step, token in zip(generated.scores, sequence)]
            pieces = [tokenizer.decode([token]) for token in sequence]
            raw = tokenizer.decode(sequence, skip_special_tokens=True).strip()
            payload = decode_payload(raw)
            records.append({"id": row["id"], "expected": row["label"],
                            "predicted": payload["label"] if payload else "invalid",
                            "confidence": label_confidence(pieces, probabilities)})
            print(f"{name} {index}/{len(rows)}: {records[-1]['predicted']} {records[-1]['confidence']}", flush=True)
        table = threshold_table(records)
        save(f"confidence_{name}.json", {"split": name, "adapter": str(args.adapter.name), "records": records, "thresholds": table})
        print(f"\n{name}")
        for row in table:
            print(row)


if __name__ == "__main__":
    main()

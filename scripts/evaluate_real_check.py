"""Score the systems on the small set of real messages (data/real/real_messages.csv).

These messages are never used for training or tuning. They are a separate real-world check.

    python -m scripts.evaluate_real_check               # TF-IDF, LoRA model, rules only, full system (about 3 minutes on CPU)
    python -m scripts.evaluate_real_check --rules-only  # rules and sender check only; needs no model
"""
import argparse
import csv
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data/real/real_messages.csv"
TRAIN = ROOT / "data/development/train_augmented.csv"
REFERENCES = ROOT / "config/saudi_sms_references.json"
RESULTS = ROOT / "results"
LABELS = ("legitimate", "scam")


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def score(records):
    matrix = {e: {p: 0 for p in (*LABELS, "review", "invalid")} for e in LABELS}
    for r in records:
        matrix[r["expected"]][r["predicted"]] += 1
    f1 = []
    for label in LABELS:
        tp = matrix[label][label]
        fp = sum(matrix[e][label] for e in LABELS if e != label)
        fn = sum(matrix[label].values()) - tp
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0)
    scams = sum(matrix["scam"].values())
    return {"rows": len(records), "correct": matrix["legitimate"]["legitimate"] + matrix["scam"]["scam"],
            "macro_f1": round(sum(f1) / 2, 3), "scams_found": matrix["scam"]["scam"], "scams": scams,
            "false_alarms": matrix["legitimate"]["scam"], "scams_called_legitimate": matrix["scam"]["legitimate"],
            "needs_verification_scam": matrix["scam"]["review"], "needs_verification_legitimate": matrix["legitimate"]["review"],
            "invalid": matrix["scam"]["invalid"] + matrix["legitimate"]["invalid"], "matrix": matrix}


def mask(text):
    return re.sub(r"\[[A-Z_]+\]", " [MASK] ", text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules-only", action="store_true")
    parser.add_argument("--base", type=Path, default=Path(os.environ.get("SAUDI_SMS_BASE_MODEL", ROOT.parent / "qwen3" / "hf-0.6b")))
    parser.add_argument("--adapter", type=Path, default=Path(os.environ.get("SAUDI_SMS_ADAPTER", ROOT / "artifacts/qwen3-0.6b-lora-augmented")))
    args = parser.parse_args()

    from scripts.agent import agent_triage, label_confidence
    from scripts.verify_saudi_sms import cautious_triage
    rows = read(REAL)
    references = json.loads(REFERENCES.read_text(encoding="utf-8"))
    systems = {"rules_only": []}
    for row in rows:
        decision = cautious_triage(row["text"], "legitimate", reference=references.get(row["org"]), sender=row["sender"])
        systems["rules_only"].append({"id": row["id"], "expected": row["label"], "predicted": decision["label"]})

    if not args.rules_only:
        import torch
        from peft import PeftModel
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from scripts.train_lora import decode_payload, prompt_ids

        train = read(TRAIN)
        classifier = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(3, 5)),
                                   LogisticRegression(class_weight="balanced", random_state=27))
        classifier.fit([mask(r["text"]) for r in train], [r["label"] for r in train])
        systems["tfidf"] = [{"id": r["id"], "expected": r["label"], "predicted": str(p)}
                            for r, p in zip(rows, classifier.predict([mask(r["text"]) for r in rows]))]

        torch.set_num_threads(4)
        tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, local_files_only=True)
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True).eval()
        systems["lora"], systems["full_system"] = [], []
        for index, row in enumerate(rows, 1):
            ids = torch.tensor([prompt_ids(tokenizer, {"text": row["text"]})])
            with torch.inference_mode():
                out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False, max_new_tokens=160,
                                     use_cache=True, pad_token_id=tokenizer.pad_token_id, temperature=None, top_p=None,
                                     top_k=None, return_dict_in_generate=True, output_scores=True)
            sequence = out.sequences[0, ids.shape[1]:]
            probabilities = [torch.softmax(s[0].float(), dim=-1)[t].item() for s, t in zip(out.scores, sequence)]
            pieces = [tokenizer.decode([t]) for t in sequence]
            payload = decode_payload(tokenizer.decode(sequence, skip_special_tokens=True).strip())
            label, reason = (payload["label"], payload["reason"]) if payload else ("invalid", "")
            systems["lora"].append({"id": row["id"], "expected": row["label"], "predicted": label})
            final = agent_triage(row["text"], label, reason, reference=references.get(row["org"]), sender=row["sender"],
                                 confidence=label_confidence(pieces, probabilities), network=False)
            systems["full_system"].append({"id": row["id"], "expected": row["label"], "predicted": final["label"]})
            print(f"{index}/{len(rows)} {row['id']}: model={label} final={final['label']} expected={row['label']}", flush=True)

    summary = {name: score(records) for name, records in systems.items()}
    RESULTS.mkdir(exist_ok=True)
    name = "real_check_rules_only.json" if args.rules_only else "real_check.json"
    (RESULTS / name).write_text(json.dumps({"summary": summary, "predictions": systems}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for system, report in summary.items():
        print(f"\n{system}: correct {report['correct']}/{report['rows']}, Macro-F1 {report['macro_f1']}, "
              f"scams found {report['scams_found']}/{report['scams']}, false alarms {report['false_alarms']}, "
              f"scams called legitimate {report['scams_called_legitimate']}, needs verification (scam/legit) "
              f"{report['needs_verification_scam']}/{report['needs_verification_legitimate']}, invalid {report['invalid']}")
    ids = {r["id"]: r for r in rows}
    final = systems.get("full_system", systems["rules_only"])
    print("\nErrors of", "full_system" if "full_system" in systems else "rules_only")
    for p in final:
        if p["expected"] != p["predicted"]:
            print(p["id"], p["expected"], "->", p["predicted"], "|", ids[p["id"]]["text"][:90])


if __name__ == "__main__":
    main()

"""Score the verification step on messages that carry an organisation, sender ID and link.

The model is held at a neutral label ("legitimate") so the result shows what the
sender, domain and text checks add on their own. No network access is used.

    python -m scripts.evaluate_agent_set
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/agent_test/agent_test.csv"
REFERENCES = ROOT / "config/saudi_sms_references.json"
OUTPUT = ROOT / "results/agent_set_results.json"


def run(rows, references, triage):
    results = []
    for row in rows:
        decision = triage(row["text"], "legitimate", reference=references.get(row["org"]), sender=row["sender"])
        results.append({"id": row["id"], "expected": row["label"], "hard_group": row["hard_group"],
                        "kind": row["kind"], "decision": decision["label"],
                        "flagged": decision["label"] != "legitimate", "reason": decision["reason"]})
    return results


def summarise(results):
    def part(selected):
        scams = [r for r in selected if r["expected"] == "scam"]
        legit = [r for r in selected if r["expected"] == "legitimate"]
        return {"scams": len(scams), "scams_flagged": sum(r["flagged"] for r in scams),
                "legitimate": len(legit), "legitimate_flagged": sum(r["flagged"] for r in legit)}
    groups = defaultdict(list)
    kinds = defaultdict(list)
    for r in results:
        groups[r["hard_group"]].append(r)
        kinds[r["kind"]].append(r)
    return {"all": part(results), "by_hard_group": {k: part(v) for k, v in groups.items()},
            "by_kind": {k: part(v) for k, v in kinds.items()},
            "scams_not_flagged": [r["id"] for r in results if r["expected"] == "scam" and not r["flagged"]],
            "legitimate_flagged": [r["id"] for r in results if r["expected"] == "legitimate" and r["flagged"]]}


def main():
    from scripts.verify_saudi_sms import cautious_triage
    with DATA.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    references = json.loads(REFERENCES.read_text(encoding="utf-8"))
    results = run(rows, references, cautious_triage)
    summary = summarise(results)
    OUTPUT.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    for r in results:
        print(r["id"], r["expected"], "->", r["decision"], "|", r["kind"], "|", r["reason"][:60])


if __name__ == "__main__":
    main()

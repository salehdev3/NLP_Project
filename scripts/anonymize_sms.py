"""Mask personal data in collected real SMS messages.

    python -m scripts.anonymize_sms

Reads data/real/raw_collection.csv (LOCAL ONLY, never commit it) and writes
data/real/real_messages.csv with masked text. Names cannot be found reliably, so every
message flagged in the 'check' column must be read and fixed by hand before the file is committed.
"""
import csv
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/real/raw_collection.csv"
OUT = ROOT / "data/real/real_messages.csv"

URL = re.compile(r"(?:https?://|www\.)[^\s<>\"'،؛]+|\b[a-z0-9][a-z0-9-]*(?:\.[a-z0-9-]+)*\.(?:com|net|org|me|co|ly|sa|io|info|xyz|top|link)(?:/[^\s<>\"'،؛]*)?", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
IBAN = re.compile(r"\bSA\d{2}[A-Z0-9]{18,22}\b", re.I)
CARD_END = re.compile(r"(?:\*{2,}|[xX]{2,}|•{2,})\s?\d{3,4}")
CODE = re.compile(r"((?:رمز|كود|التحقق|التفعيل|code|otp)[^\d\n]{0,25})(\d{4,8})", re.I)
PHONE = re.compile(r"(?<!\d)(?:(?:\+?966|00966|0)\s?)?(?:5\d{8}|9200\d{5}|800\d{7}|1\d{8})(?!\d)")
SPACED_NUMBER = re.compile(r"(?<!\d)\+?\d(?:[\s-]?\d){8,}(?!\d)")
LONG_DIGITS = re.compile(r"(?<!\d)\d{7,}(?!\d)")
GREETING = re.compile(r"(?:عزيزي|عزيزتي|السيد|السيدة|الأستاذ|الاستاذ|الأخ|الاخ|الأخت|مرحبا|أهلا|اهلا|dear|mr|mrs)\s+\S+", re.I)
LEFTOVER = re.compile(r"(?<![\[\w])\d{5,}")


def domain_of(text):
    for match in URL.finditer(EMAIL.sub(" ", text)):
        link = match.group().rstrip(".,)")
        host = urlsplit(link if "//" in link else "//" + link).hostname
        if host:
            return host.lower()
    return ""


def mask(text):
    text = EMAIL.sub("[EMAIL]", text)
    text = URL.sub("[URL]", text)
    text = IBAN.sub("[IBAN]", text)
    text = CARD_END.sub("[CARD_END]", text)
    text = CODE.sub(lambda m: m.group(1) + "[CODE]", text)
    text = PHONE.sub("[PHONE_NUMBER]", text)
    text = SPACED_NUMBER.sub("[PHONE_NUMBER]", text)
    text = LONG_DIGITS.sub("[NUMBER]", text)
    return text


def check_reasons(original, masked):
    reasons = []
    if GREETING.search(masked):
        reasons.append("greeting may be followed by a name")
    if LEFTOVER.search(masked):
        reasons.append("digits left (5 or more)")
    if re.search(r"[A-Za-z]{3,}\s+[A-Za-z]{3,}", re.sub(r"\[[A-Z_]+\]", "", masked)) and re.search(r"[A-Z][a-z]+\s+[A-Z][a-z]+", masked):
        reasons.append("Latin name-like words")
    return "; ".join(reasons)


def main():
    if not RAW.exists():
        sys.exit(f"Missing {RAW}. Copy data/real/collection_template.csv to raw_collection.csv and fill it in.")
    with RAW.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    problems = [i for i, r in enumerate(rows, 2) if r["label"].strip() not in ("scam", "legitimate")
                or r["sector"].strip() not in ("bank", "delivery", "government") or not r["raw_text"].strip()]
    if problems:
        sys.exit("Fix label (scam/legitimate), sector (bank/delivery/government) and raw_text in rows: " + ", ".join(map(str, problems)))
    with OUT.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "text", "label", "sector", "org", "sender", "domain", "source_type", "check"])
        flagged = 0
        for index, row in enumerate(rows, 1):
            text = row["raw_text"].strip()
            masked = mask(text)
            check = check_reasons(text, masked)
            flagged += bool(check)
            writer.writerow([f"REAL-{index:03d}", masked, row["label"].strip(), row["sector"].strip(), row["org"].strip(),
                             row["sender_id"].strip(), domain_of(text), "real", check])
    labels = [r["label"].strip() for r in rows]
    print(f"{len(rows)} messages ({labels.count('scam')} scam, {labels.count('legitimate')} legitimate); "
          f"{flagged} flagged in the 'check' column. Read every row of {OUT.name} before committing it.")


if __name__ == "__main__":
    main()

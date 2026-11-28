import csv
import itertools
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "data"
target = root / "development"
target.mkdir(exist_ok=True)

def load(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))

def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def tokens(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return re.findall(r"\w+", re.sub("[\u064b-\u065f\u0640]", "", text))

def trigrams(words):
    return set(zip(words, words[1:], words[2:]))

# Decisions are about suitability for this split. Source and approved labels are preserved.
excluded = {
    "outside_scope": {
        "0023 0087 0167 0234 0322 0328 0501 0527 0552": "عرض تسويقي، ولا يظهر في النص مؤشر احتيال محدد.",
        "0118 0313 0348 0466 0485 0628": "كلمة أبشر مستخدمة في محادثة عادية.",
        "0146": "خبر عن جهة حكومية، وليس إشعار خدمة.",
        "0400": "فاتورة طاقة، والمصرف مذكور كخيار مكافآت.",
        "0506": "عرض قسيمة لمتجر، ولفظ نفاذ يشير إلى نفاد الكمية.",
    },
    "uncertain": {
        "0598 0606": "الصياغة بعد حجب الرابط والأرقام لا تميّزها بما يكفي عن إشعار توصيل سليم.",
        "0547": "الرسالة مختصرة ولا يظهر فيها ما يحدد طبيعة طلب التجديد.",
    },
    "duplicate": {
        "0451": "مطابقة نصيًا لـ KAG-0125 بعد التطبيع.",
        "0566": "مطابقة نصيًا لـ KAG-0472 بعد التطبيع.",
    },
}
decisions = {
    f"KAG-{number}": (status, note)
    for status, blocks in excluded.items()
    for numbers, note in blocks.items()
    for number in numbers.split()
}
sector_overrides = {
    "KAG-0061": ("bank", "إيصال شحن رصيد جوال يتضمن مرجعًا مصرفيًا؛ خارج نطاق الخدمة المصرفية."),
    "KAG-0235": ("delivery", "الموضوع رسوم الشحنة، والبطاقة وسيلة دفع."),
    "KAG-0268": ("government", "إشعار صحي حكومي من وزارة الصحة."),
    "KAG-0437": ("government", "الموضوع إصدار الهوية وتسليم الوثيقة الحكومية."),
}
decisions["KAG-0061"] = ("outside_scope", sector_overrides["KAG-0061"][1])

families = {
    "bank-operation-code": "0037 0248 0578",
    "bank-incoming-transfer": "0149 0363",
    "bank-pos-purchase": "0195 0217",
    "bank-account-blocked": "0006 0188 0197 0311 0570",
    "bank-update-details": "0170 0214 0576",
    "bank-card-suspended": "0515 0558",
    "delivery-branch-pickup-payment": "0062 0559",
    "delivery-arrange-pickup": "0077 0249 0271",
    "delivery-courier-today": "0177 0314 0483 0534 0560",
    "delivery-courier-code": "0024 0112",
    "delivery-address-impersonation": "0125 0142 0162 0316 0349 0386 0451 0472 0479 0542 0566 0601",
    "government-flu-vaccine": "0186 0452",
    "government-access-code": "0005 0446 0568",
}
groups = {
    f"KAG-{number}": family
    for family, numbers in families.items()
    for number in numbers.split()
}
additional_sectors = {
    **{f"KAG-{number}": "bank" for number in
       "0028 0037 0149 0195 0217 0248 0363 0392 0420 0578".split()},
    **{f"KAG-{number}": "government" for number in
       "0262 0263 0294 0307 0491 0520".split()},
}
for key, sector in additional_sectors.items():
    sector_overrides[key] = (sector, "القطاع حُدد بعد فحص الرسائل التي لم تحمل مؤشرًا أوليًا.")
sector_overrides["KAG-0307"] = (
    "government", "ادعاء سلطة حكومية لإغلاق بطاقة مصرفية ثم طلب الاتصال بالمرسل."
)
decisions["KAG-0263"] = (
    "uncertain", "إعلان توظيف متداول، والرابط المحجوب لا يكفي لإثبات انتحال جهة."
)
decisions["KAG-0520"] = (
    "uncertain", "دعوة لتنزيل تطبيق، ولا يتيح النص المنقح التحقق من وجهته أو هوية ناشره."
)
source = [
    row for row in load(root / "external/arabic_sms_spam/candidates.csv")
    if row["sector_hint"] or row["id"] in additional_sectors
]
assert len(source) == 71 + len(additional_sectors)
gold = load(root / "golden/golden_test.csv")
assert len(gold) == 150
gold_tokens = [tokens(r["text"]) for r in gold]
gold_grams = [trigrams(words) for words in gold_tokens]
gold_exact = {tuple(words) for words in gold_tokens}
audit = []
for row in source:
    key = row["id"]
    sector, sector_note = sector_overrides.get(key, (row["sector_hint"], "القطاع مستند إلى موضوع الرسالة."))
    assert sector in {"bank", "delivery", "government"}
    status, note = decisions.get(key, ("eligible", sector_note))
    words = tokens(row["text"])
    grams = trigrams(words)
    score = max((len(grams & other) / len(grams | other) for other in gold_grams if grams | other), default=0)
    if status == "eligible" and (tuple(words) in gold_exact or score >= 0.50):
        status, note = "gold_overlap", "استبعاد احترازي لتشابه نصي مع الاختبار الذهبي."
    audit.append(dict(id=key, sector=sector, template_group=groups.get(key, key.lower()),
                      original_label=row["original_label"], label=row["final_label"], status=status, split="", note=note,
                      golden_trigram_similarity=f"{score:.3f}", text=row["text"]))

eligible = [r for r in audit if r["status"] == "eligible"]
by_group = defaultdict(list)
for row in eligible:
    by_group[row["template_group"]].append(row)
strata = defaultdict(list)
for group, members in by_group.items():
    pairs = {(r["sector"], r["label"]) for r in members}
    assert len(pairs) == 1
    strata[pairs.pop()].append(group)

# Enumerate possible validation group counts per stratum, then choose as close
# to 20% overall as possible with best sector/class representation.
options = []
for names in strata.values():
    total = sum(len(by_group[n]) for n in names)
    choices = {}
    for k in range(1 if len(names) > 1 else 0, len(names)):
        for combo in itertools.combinations(sorted(names), k):
            size = sum(len(by_group[n]) for n in combo)
            choices.setdefault(size, combo)
    options.append([(size, abs(size - total * 0.2), combo) for size, combo in choices.items()])

desired = round(len(eligible) * 0.2)
selection = min(itertools.product(*options), key=lambda opts: (
    abs(sum(opt[0] for opt in opts) - desired),
    sum(opt[1] for opt in opts),
    tuple(opt[2] for opt in opts),
))
validation_groups = {name for _, _, combo in selection for name in combo}
splits = {"train": [], "validation": []}
for row in eligible:
    row["split"] = "validation" if row["template_group"] in validation_groups else "train"
    splits[row["split"]].append({key: row[key] for key in ("id", "text", "label", "sector", "template_group")})
train, val = splits.values()
assert {r["template_group"] for r in train}.isdisjoint({r["template_group"] for r in val})
assert {r["id"] for r in train + val}.isdisjoint({r["id"] for r in gold})
assert len({tuple(tokens(r["text"])) for r in train + val}) == len(eligible)
assert all(float(r["golden_trigram_similarity"]) < 0.50 for r in eligible)
assert {r["label"] for r in train} == {r["label"] for r in val} == {"legitimate", "scam"}
write(target / "sector_audit.csv", audit)
for name, rows in splits.items():
    write(target / f"{name}.csv", rows)
print("Audit:", dict(Counter(r["status"] for r in audit)))
print("Templates:", len(by_group))
print("Gold max:", max(float(r["golden_trigram_similarity"]) for r in eligible))
for name, rows in splits.items():
    print(name, len(rows), dict(Counter((r["sector"], r["label"]) for r in rows)))

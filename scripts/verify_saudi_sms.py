"""Apply local, evidence-based checks to a Saudi SMS classification."""
import re
import unicodedata
from urllib.parse import urlsplit

# Signals describe an action requested in the text. A link, brand name,
# verification code or urgent phrasing alone is insufficient.
SHARE = re.compile(
    r"(?<!\w)(?:ارسل|شارك|اعطنا|عطنا|عط|رد|اكتب|ادخل|زودنا|سلم|سلمنا|قدم)"
    r"(?:ي|وا)?(?:\s|ّ)"
)
PROTECTED = re.compile(
    r"(?:كلمه المرور|كلمه مرور(?:ك)?|الرقم السري|رقمك السري|الرقم السري القديم|"
    r"بيانات (?:الدخول|دخول|البطاق(?:ه|ات)|حساب الدخول|بطاقت(?:ك|ه)|بطاق[هة]\b)|"
    r"صوره (?:البطاقه|بطاقت(?:ك|ه))|"
    r"رمز (?:التحقق|الدخول|المصادقه|دخول|التاكيد|التفويض|تحقق|تفويض)|"
    r"بيانات حساب النفاذ|تفاصيل البطاقه|رقم (?:البطاقه|بطاقه|بطاقت(?:ك|كم|ه|ها))\b)"
)
PAYMENT = re.compile(r"(?<!\w)(?:ادفع|سدد|حول|تحويل|اودع|ايداع|الدفع|السداد|ترسل|ارسل)(?:\s|\b)")
UNUSUAL_DESTINATION = re.compile(
    r"(?:حساب (?:شخصي|خاص|وسيط|موظف|مندوب|متابع|وكيل)|"
    r"الحساب (?:الشخصي|البديل)|حساب \S{2,20} الشخصي|"
    r"حساب غير اسم|مستفيد (?:شخصي|بديل)|بطاقه (?:هدايا|شحن))"
)
APPROVE = re.compile(r"(?<!\w)(?:وافق|اعتمد|اقبل)(?:\s|\b)")
UNEXPECTED = re.compile(
    r"(?:لم تبدا|ما فتحتها|لم تطلبه|قبل ان تبدا|مختلف عن طلبك|"
    r"جهه غير الجهه|غير متوقع|حتى (?:نوقفه|يلغى)|لرفض تسجيل الدخول)"
)
APPROVAL_CONTEXT = re.compile(r"نفاذ|تسجيل الدخول|طلب (?:الدخول|التحقق|نفاذ)")

PRIZE_CONTACT = re.compile(r"(?<!\w)(?:اتصل|تواصل)(?:وا)?\s")
PRIZE_CLAIM = re.compile(
    r"(?:ل(?:لحصول علي|استلام|لمطالبه ب)\s*(?:ال)?جائزه|"
    r"(?:فزت|ربحت)\s+ب(?:ال)?جائزه)"
)

FINDINGS = (
    ("credential_request", "الرسالة تطلب مشاركة بيانات دخول أو بطاقة أو رمز تحقق.",
     SHARE, PROTECTED, 85, False),
    ("unusual_payment", "الرسالة توجه إلى دفع مبلغ عبر حساب شخصي أو وسيلة دفع غير معتادة.",
     PAYMENT, UNUSUAL_DESTINATION, 95, False),
    ("unexpected_approval", "الرسالة تطلب اعتماد دخول أو تحقق غير متوقع أو غير مطابق.",
     APPROVE, UNEXPECTED, 100, True),
)


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\u064b-\u065f\u0670\u0640\u200b-\u200f\u202a-\u202e\u2066-\u2069]", "", text)
    return text.translate(str.maketrans("أإآٱىة", "اااايه"))


def evidence(text):
    normalized = normalize(text)
    findings = []
    for clause in re.split(r"[.!؟؛\n]+", normalized):
        for code, reason, action, risk, distance, approval_context in FINDINGS:
            if approval_context and not APPROVAL_CONTEXT.search(clause):
                continue
            for match in action.finditer(clause):
                prefix = clause[:match.start()].rstrip()
                if re.search(r"(?:^|\s)(?:لا|لن|لم|عدم|دون ان)\s*$", prefix):
                    continue
                if risk.search(clause, match.end(), min(len(clause), match.end() + distance)):
                    if not any(finding["code"] == code for finding in findings):
                        findings.append({"code": code, "reason": reason})
                    break
    for clause in re.split(r"[.!؟؛\n]+", normalized):
        contacts = PRIZE_CONTACT.finditer(clause)
        if PRIZE_CLAIM.search(clause) and any(
            not re.search(r"(?:^|\s)(?:لا|لن|لم|عدم)\s*$", clause[:match.start()].rstrip())
            for match in contacts
        ):
            findings.append({
                "code": "prize_callback",
                "reason": "الرسالة تحث على الاتصال للمطالبة بجائزة، وهو مؤشر على احتيال محتمل.",
            })
            break
    return findings


def verify(text, model_label, model_reason=""):
    """Escalate explicit evidence, and retain the model decision otherwise."""
    findings = evidence(text)
    if findings:
        return {"label": "scam", "reason": findings[0]["reason"], "evidence": findings}
    return {"label": model_label, "reason": model_reason, "evidence": []}


REVIEW_SIGNALS = (
    (
        re.compile(r"(?<!\w)(?:[ء-ي]\s+){3,}[ء-ي](?!\w)"),
        "الحروف المتباعدة قد تخفي الطلب.",
    ),
    (
        re.compile(r"(?:يتطلب|يلزم|مشروط|بشرط|يطلب|مطلوب|لزم)[^.؛؟!\n]{0,85}"
                   r"(?:رمز|كلمه المرور|بيانات (?:الدخول|دخول|البطاقه)|الرقم السري)"),
        "تربط الرسالة تنفيذ الإجراء بطلب بيانات حساسة.",
    ),
)
LINK = re.compile(r"(?:h(?:tt|xx)ps?://|www\.)[^\s<>]+|\[url\]|\[\.\]", re.I)
SUSPICIOUS_CONTACT = re.compile(r"اتصل|تواصل|راسل")
PRESSURE = re.compile(r"ايقاف|اغلاق|تعليق|حظر|جائزه|ربحت|فزت")


def check_metadata(text, reference=None, sender=""):
    reference = reference or {}
    domains = reference.get("domains", ())
    senders = reference.get("approved_senders", ())
    findings = []
    for match in LINK.finditer(text):
        link = match.group().rstrip(".,،؛!?)]")
        host = ""
        if link.lower().startswith(("http://", "https://", "www.")) and "[.]" not in link:
            try:
                host = urlsplit(link if "://" in link else f"https://{link}").hostname or ""
                host = host.rstrip(".").encode("idna").decode("ascii").lower()
            except ValueError:
                host = ""
        if host and any(host == domain or host.endswith("." + domain) for domain in domains):
            findings.append({"code": "domain_match", "reason": f"النطاق {host} يطابق مرجع الجهة المحددة."})
        else:
            kind = "domain_mismatch" if host and domains else "domain_unverified"
            reason = "النطاق لا يطابق مرجع الجهة المحددة." if kind == "domain_mismatch" else "تعذّر مطابقة نطاق الرابط مع مرجع رسمي."
            findings.append({"code": kind, "reason": reason})
    sender_key = sender.strip().casefold()
    if sender_key:
        if sender_key in {item.casefold() for item in senders}:
            findings.append({"code": "sender_match", "reason": "معرّف المرسل يطابق القائمة المرجعية."})
        elif sender_key in {item.casefold() for item in reference.get("observed_senders", ())}:
            findings.append({
                "code": "sender_observed",
                "reason": "معرّف المرسل يطابق اسمًا أضافه فريق المشروع وينتظر التوثيق من الجهة.",
            })
        elif not senders:
            findings.append({"code": "sender_unverified", "reason": "لا توجد قائمة موثقة لمعرّفات مرسل هذه الجهة."})
        else:
            findings.append({"code": "sender_mismatch", "reason": "معرّف المرسل لا يطابق القائمة المرجعية."})
    return findings


def cautious_triage(text, model_label, model_reason="", *, reference=None, sender=""):
    """Check text and optional metadata without making network requests."""
    decision = verify(text, model_label, model_reason)
    metadata = check_metadata(text, reference, sender)
    findings = decision["evidence"] + metadata
    if decision["evidence"]:
        return {**decision, "evidence": findings, "evidence_strength": "قوية"}
    normalized = normalize(text)
    reason = next((reason for pattern, reason in REVIEW_SIGNALS if pattern.search(normalized)), "")
    if not reason and SUSPICIOUS_CONTACT.search(normalized) and PRESSURE.search(normalized):
        reason = "الرسالة تربط طلب التواصل بإغلاق خدمة أو الفوز بجائزة."
    if not reason:
        reason = next((item["reason"] for item in metadata if item["code"] in {
            "domain_mismatch", "domain_unverified", "sender_mismatch", "sender_unverified", "sender_observed",
        }), "")
    if reason:
        return {"label": "review", "reason": reason, "evidence": findings, "evidence_strength": "محدودة"}
    return {**decision, "evidence": findings, "evidence_strength": "غير كافية للحسم من القواعد"}

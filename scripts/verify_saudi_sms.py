"""Apply local, evidence-based checks to a Saudi SMS classification."""
import re
import unicodedata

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


# These indicators trigger the more sensitive policy used by the app.
REVIEW_SIGNALS = (
    (
        re.compile(r"(?<!\w)(?:[ء-ي]\s+){3,}[ء-ي](?!\w)"),
        "الحروف المتباعدة قد تخفي الطلب. تحقق من الرسالة عبر القناة الرسمية.",
    ),
    (
        re.compile(r"(?:https?://|hxxps?://|\[url\]|\[\.\]|www\.)", re.I),
        "تتضمن الرسالة رابطًا لم نتحقق من وجهته. افتح الخدمة من قناتها الرسمية.",
    ),
    (
        re.compile(r"(?:يتطلب|يلزم|مشروط|بشرط|يطلب|مطلوب|لزم)[^.؛؟!\n]{0,85}"
                   r"(?:رمز|كلمه المرور|بيانات (?:الدخول|دخول|البطاقه)|الرقم السري)"),
        "تربط الرسالة تنفيذ الإجراء بطلب حساس. راجع الإجراء عبر القناة الرسمية.",
    ),
)
SUSPICIOUS_CONTACT = re.compile(r"اتصل|تواصل|راسل")
PRESSURE = re.compile(r"ايقاف|اغلاق|تعليق|حظر|جائزه|ربحت|فزت")


def cautious_triage(text, model_label, model_reason=""):
    """Flag any recognized suspicious indicator as potential fraud."""
    decision = verify(text, model_label, model_reason)
    if decision["label"] == "scam":
        return decision

    normalized = normalize(text)
    for pattern, reason in REVIEW_SIGNALS:
        if pattern.search(normalized):
            return {"label": "scam", "reason": reason,
                    "evidence": [{"code": "suspicious_indicator", "reason": reason}]}
    if SUSPICIOUS_CONTACT.search(normalized) and PRESSURE.search(normalized):
        reason = "الرسالة تربط طلب التواصل بإغلاق خدمة أو الفوز بجائزة. تحقق من الجهة عبر قناتها الرسمية."
        return {"label": "scam", "reason": reason,
                "evidence": [{"code": "suspicious_contact", "reason": reason}]}
    return decision

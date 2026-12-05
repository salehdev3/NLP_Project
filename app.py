"""Local Streamlit interface for Saudi SMS triage."""
import json
import os
from pathlib import Path
from threading import Lock

import streamlit as st
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.train_lora import decode_payload, prompt_ids
from scripts.agent import DEFAULT_THRESHOLD, agent_triage, label_confidence

ROOT = Path(__file__).resolve().parent
# Link checks open network connections, so they are off unless explicitly enabled.
AGENT_NETWORK = os.environ.get("SAUDI_SMS_AGENT_NETWORK") == "1"
CONFIDENCE_THRESHOLD = float(os.environ.get("SAUDI_SMS_CONFIDENCE", DEFAULT_THRESHOLD))
DEFAULT_BASE = ROOT.parent / "qwen3" / "hf-0.6b"
DEFAULT_ADAPTER = ROOT / "artifacts" / "qwen3-0.6b-lora-augmented"
REFERENCES = json.loads((ROOT / "config/saudi_sms_references.json").read_text(encoding="utf-8"))
LABELS = {"scam": "احتيال محتمل", "legitimate": "تبدو سليمة", "invalid": "غير حاسم", "review": "يحتاج تحقق"}
AGENT_WHY = {"invalid_output": "مخرج النموذج غير صالح", "low_confidence": "ثقة النموذج منخفضة"}

st.set_page_config(page_title="فرز الرسائل السعودية", page_icon="✉️")
st.html("""
<style>
.stApp { direction: rtl; text-align: start; }
[data-testid="stMainBlockContainer"] { max-width: 740px; padding-top: 4rem; }
textarea { direction: rtl; text-align: start; }
[data-testid="stAlert"] { direction: rtl; }
[data-testid="stText"] { direction: rtl; white-space: pre-wrap; overflow-wrap: anywhere; }
</style>
""")


@st.cache_resource(show_spinner=False)
def load_model(base, adapter):
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        base, dtype=torch.bfloat16, local_files_only=True,
    )
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model.eval()
    return tokenizer, model, Lock()


def classify(text, reference, sender):
    base = Path(os.environ.get("SAUDI_SMS_BASE_MODEL", DEFAULT_BASE)).expanduser()
    adapter = Path(os.environ.get("SAUDI_SMS_ADAPTER", DEFAULT_ADAPTER)).expanduser()
    if not base.is_dir() or not adapter.is_dir():
        raise FileNotFoundError("Local model or adapter directory is missing.")
    tokenizer, model, inference_lock = load_model(str(base), str(adapter))
    ids = torch.tensor([prompt_ids(tokenizer, {"text": text})])
    with inference_lock, torch.inference_mode():
        generated = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
            max_new_tokens=160, use_cache=True, pad_token_id=tokenizer.pad_token_id,
            temperature=None, top_p=None, top_k=None,
            return_dict_in_generate=True, output_scores=True,
        )
    sequence = generated.sequences[0, ids.shape[1]:]
    probabilities = [torch.softmax(step[0].float(), dim=-1)[token].item()
                     for step, token in zip(generated.scores, sequence)]
    pieces = [tokenizer.decode([token]) for token in sequence]
    confidence = label_confidence(pieces, probabilities)
    raw = tokenizer.decode(sequence, skip_special_tokens=True).strip()
    payload = decode_payload(raw)
    options = dict(reference=reference, sender=sender, confidence=confidence,
                   threshold=CONFIDENCE_THRESHOLD, network=AGENT_NETWORK)
    if payload is None:
        return agent_triage(text, "invalid", "تعذّر استخراج تصنيف صالح من النموذج.", **options)
    return agent_triage(text, payload["label"], payload["reason"], **options)



st.title("فرز الرسائل السعودية")
st.write("حلّل رسالة SMS بالعربية واعرض سبب التصنيف. تتم المعالجة على هذا الجهاز.")
with st.form("classify_sms", clear_on_submit=False):
    message = st.text_area(
        "نص الرسالة",
        placeholder="الصق نص الرسالة هنا بعد إزالة الرموز والأرقام الشخصية",
        height=180,
        max_chars=1500,
    )
    organization = st.selectbox("الجهة المذكورة (اختياري)", ("غير محددة", *REFERENCES))
    sender = st.text_input(
        "معرّف المرسل كما ظهر على الهاتف (اختياري)",
        max_chars=40,
        help="اختر الجهة المذكورة لمقارنة معرّف المرسل بقائمتها المرجعية.",
    )
    submitted = st.form_submit_button("تحليل الرسالة", type="primary")

if submitted:
    message = message.strip()
    if not message:
        st.warning("أدخل نص رسالة أولًا.")
    else:
        with st.spinner("جارٍ تحليل الرسالة…"):
            try:
                result = classify(message, REFERENCES.get(organization), sender)
            except (OSError, RuntimeError, ValueError):
                result = None
        if result is None:
            st.error("تعذّر تشغيل النموذج المحلي. تأكد من إعداد مساري النموذج والمحوّل.")
        else:
            label = result["label"]
            show_status = {"scam": st.error, "legitimate": st.success, "invalid": st.warning, "review": st.warning}
            show_status[label](LABELS[label])
            st.text(result["reason"])
            st.caption("قوة الدليل: " + result["evidence_strength"])
            if result["evidence"]:
                st.caption("المصدر: فحص مؤشرات الاحتيال في نص الرسالة أو بياناتها.")
                for item in result["evidence"]:
                    if item["reason"] != result["reason"]:
                        st.text(item["reason"])
            agent = result.get("agent", {})
            if agent.get("triggered"):
                st.caption("إجراء الوكيل: تحقق إضافي لأن " + AGENT_WHY[agent["why"]])
                for action in agent["actions"]:
                    st.text(action["note"])

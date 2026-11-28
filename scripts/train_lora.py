"""Train a CPU LoRA adapter and compare the base and tuned models on validation."""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

if __package__:
    from .evaluate_qwen_validation import LABELS, PROMPT, ROOT
else:
    from evaluate_qwen_validation import LABELS, PROMPT, ROOT

REASONS = {
    "bank-account-blocked": "يدّعي إيقاف الحساب ويطلب التواصل أو التحديث عبر قناة أوردها المرسل.",
    "bank-update-details": "يستخدم التهديد بإيقاف الخدمة لحث العميل على تحديث بياناته عبر رقم في الرسالة.",
    "bank-incoming-transfer": "إشعار بحوالة واردة يعرض بيانات العملية ولا يطلب إجراءً من المستلم.",
    "bank-pos-purchase": "إشعار عملية شراء يعرض بياناتها دون طلب مشاركة رمز أو معلومات دخول.",
    "delivery-courier-code": "إشعار بموعد التسليم ويعرض رمز التسليم المخصص للشحنة.",
    "delivery-courier-today": "يعطي تحديثًا عن حالة الشحنة أو موعد وصول المندوب.",
    "delivery-branch-pickup-payment": "يذكر فرع الاستلام ورمز الطرد وخيارات التسليم ضمن تفاصيل الشحنة.",
    "delivery-address-impersonation": "يدّعي تعذّر التسليم ويضغط لتحديث العنوان عبر رابط الرسالة.",
    "government-flu-vaccine": "يدعو إلى أخذ اللقاح عبر تطبيق صحتي.",
    "KAG-0001": "طلب تقييم تجربة البريد بعد استخدام الخدمة.",
    "KAG-0028": "إشعار بإضافة الاسترداد النقدي إلى البطاقة.",
    "KAG-0086": "إشعار يحدد فترة توقف الخدمات المصرفية للصيانة.",
    "KAG-0219": "استبيان عن خدمة إصدار تقرير مساحي تلقتها الجهة المستفيدة.",
    "KAG-0235": "يعرض وسائل سداد رسوم الشحنة دون طلب الرقم السري.",
    "KAG-0250": "يوجه إلى حساب العميل في موقع سبل أو تطبيقها لتحديث العنوان.",
    "KAG-0262": "إشعار بنتيجة أهلية الضمان مع إتاحة الاعتراض من الحساب.",
    "KAG-0268": "إشعار عن فحص اللياقة المدرسي والتطعيم في المركز الصحي.",
    "KAG-0294": "يوجه إلى حساب العميل في منصة قوى لمراجعة العقد.",
    "KAG-0307": "يدّعي أن قواعد حكومية أغلقت بطاقة الصراف ويطلب الاتصال برقم الرسالة.",
    "KAG-0392": "إشعار بحجز مبلغ على بطاقة يوضح رقم العملية.",
    "KAG-0420": "إشعار باسترداد عملية شراء إلى البطاقة.",
    "KAG-0437": "يشرح تسليم الهوية وتفعيلها عبر منصة أبشر.",
    "KAG-0491": "إشعار باستلام طلب حساب المواطن دون طلب بيانات إضافية.",
    "KAG-0539": "إشعار بفاتورة وثائق حكومية يبين المبلغ ومدة صلاحية الفاتورة.",
    "KAG-0612": "يذكر أن الشحنة جاهزة للاستلام.",
}


def read_split(name, path=None):
    path = path or ROOT / "data/development" / f"{name}.csv"
    with path.open(
        encoding="utf-8-sig", newline=""
    ) as file:
        return list(csv.DictReader(file))


def prompt_ids(tokenizer, row):
    text = re.sub(r"\[[A-Z_]+\]", " [MASK] ", row["text"])
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": PROMPT},
         {"role": "user", "content": json.dumps({"sms": text}, ensure_ascii=False)}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )


def training_example(tokenizer, row):
    prompt = prompt_ids(tokenizer, row)
    reason = row.get("reason") or REASONS.get(row["id"]) or REASONS[row["template_group"]]
    completion = json.dumps({"label": row["label"], "reason": reason}, ensure_ascii=False)
    answer = tokenizer.encode(completion + tokenizer.eos_token, add_special_tokens=False)
    return prompt + answer, [-100] * len(prompt) + answer


def batch_train(examples, pad_id):
    length = max(len(tokens) for tokens, _ in examples)
    input_ids, masks, labels = [], [], []
    for tokens, targets in examples:
        padding = length - len(tokens)
        input_ids.append(tokens + [pad_id] * padding)
        masks.append([1] * len(tokens) + [0] * padding)
        labels.append(targets + [-100] * padding)
    return dict(input_ids=torch.tensor(input_ids), attention_mask=torch.tensor(masks),
                labels=torch.tensor(labels))


def decode_payload(raw):
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw.strip(), flags=re.S)
    try:
        payload = json.loads(fence[1] if fence else raw)
    except json.JSONDecodeError:
        return None
    if (isinstance(payload, dict) and payload.get("label") in LABELS
            and isinstance(payload.get("reason"), str) and payload["reason"].strip()):
        return payload
    return None


def parse_output(raw):
    payload = decode_payload(raw)
    if payload is None:
        return "invalid", False
    return payload["label"], not raw.strip().startswith("```")


@torch.inference_mode()
def evaluate(model, tokenizer, rows):
    model.eval()
    predictions = []
    for start in range(0, len(rows), 4):
        chunk = rows[start:start + 4]
        prompts = [prompt_ids(tokenizer, row) for row in chunk]
        width = max(map(len, prompts))
        ids = [[tokenizer.pad_token_id] * (width - len(p)) + p for p in prompts]
        mask = [[0] * (width - len(p)) + [1] * len(p) for p in prompts]
        output = model.generate(
            input_ids=torch.tensor(ids), attention_mask=torch.tensor(mask),
            max_new_tokens=160, do_sample=False, use_cache=True,
            pad_token_id=tokenizer.pad_token_id, temperature=None, top_p=None, top_k=None,
        )
        for row, answer in zip(chunk, output[:, width:], strict=True):
            raw = tokenizer.decode(answer, skip_special_tokens=True).strip()
            label, valid = parse_output(raw)
            predictions.append({
                "id": row["id"], "sector": row["sector"], "expected": row["label"],
                "predicted": label, "strict_json_valid": valid, "raw_output": raw,
            })
    matrix = [[sum(p["expected"] == a and p["predicted"] == b for p in predictions)
               for b in (*LABELS, "invalid")] for a in LABELS]
    f1 = [2 * matrix[i][i] / (sum(matrix[i]) + sum(r[i] for r in matrix)) for i in range(2)]
    return {
        "correct": sum(matrix[i][i] for i in range(2)),
        "strict_json_valid": sum(p["strict_json_valid"] for p in predictions),
        "strict_json_correct": sum(p["strict_json_valid"] and p["expected"] == p["predicted"] for p in predictions),
        "macro_f1": sum(f1) / 2,
        "scam_recall": matrix[1][1] / sum(matrix[1]),
        "confusion_matrix": matrix,
        "predictions": predictions,
    }


def summary(metrics):
    return {key: value for key, value in metrics.items() if key != "predictions"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--train-file", type=Path)
    parser.add_argument("--report", type=Path, default=ROOT / "results/qwen_lora_validation.json")
    parser.add_argument("--epochs", default=3, type=int)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/qwen3-0.6b-lora")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(27)
    rng = random.Random(27)
    train = read_split("train", args.train_file)
    validation = read_split("validation")
    assert {x["template_group"] for x in train}.isdisjoint(x["template_group"] for x in validation)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=torch.bfloat16, local_files_only=True,
    )
    model.name_or_path = "Qwen/Qwen3-0.6B"
    model.config._name_or_path = model.name_or_path
    examples = [training_example(tokenizer, row) for row in train]
    base = evaluate(model, tokenizer, validation)
    print("Base:", summary(base), flush=True)
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM", base_model_name_or_path="Qwen/Qwen3-0.6B",
    ))
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=3e-4)
    best_key = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(examples)
        losses = []
        for start in range(0, len(examples), 4):
            batch = batch_train(examples[start:start + 4], tokenizer.pad_token_id)
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch, use_cache=False).loss
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if len(losses) % 4 == 0:
                print(f"Epoch {epoch}, batch {len(losses)}: loss {losses[-1]:.4f}", flush=True)
        tuned = evaluate(model, tokenizer, validation)
        epoch_summary = {"epoch": epoch, "training_loss": sum(losses) / len(losses), **summary(tuned)}
        history.append(epoch_summary)
        print(epoch_summary, flush=True)
        key = tuned["macro_f1"], tuned["strict_json_valid"]
        if best_key is None or key > best_key:
            best_key, best, best_epoch = key, tuned, epoch
            model.save_pretrained(args.output, safe_serialization=True, save_embedding_layers=False)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "base_model": "Qwen/Qwen3-0.6B", "precision": "bfloat16", "split": "validation",
            "train_rows": len(train), "validation_rows": len(validation),
            "expected_order": LABELS, "predicted_order": (*LABELS, "invalid"),
            "best_epoch": best_epoch, "base": base, "lora": best, "epochs": history,
        }
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

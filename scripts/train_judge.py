# train_judge.py —— 判断能力内化：用正反例训练集 QLoRA 训 1.5B（2026-12-06）
# 目标：把「判断产物合不合格」这个能力长进权重。
# 验证：训练前留出集判不对的，训练后判对了 = 内化生效。
import json, os, sys
import torch

MODEL = "E:/models/Qwen2.5-3B-Instruct"
TRAIN = "E:/鲸倩/train/data/div-train.jsonl"
HELD = "E:/鲸倩/train/data/div-heldout.jsonl"
OUT = "E:/鲸倩/train/out/div-3b"
USE_4BIT = False

def load_pairs(fp):
    rows = [json.loads(l) for l in open(fp, encoding="utf-8") if l.strip()]
    return rows

def to_messages_text(msgs):
    return msgs

from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset

def main():
    os.makedirs(OUT, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_pairs(TRAIN)
    held_rows = load_pairs(HELD)

    # 把 messages 转成 chat template 文本
    def fmt(msgs):
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        except Exception:
            parts = []
            for m in msgs:
                parts.append(("问：" if m["role"] == "user" else "答：") + m["content"])
            return "\n".join(parts)

    train_texts = [fmt(r["messages"]) for r in train_rows]
    held_texts = [fmt(r["messages"]) for r in held_rows]

    ds = Dataset.from_dict({"text": train_texts})

    def tokenize(ex):
        return tokenizer(ex["text"], truncation=True, max_length=512, padding=False)

    ds = ds.map(tokenize, remove_columns=["text"])

    # 8B 4bit QLoRA：用 BitsAndBytesConfig 加载（显存省），device_map=auto 分发
    from transformers import BitsAndBytesConfig
    if USE_4BIT:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, quantization_config=bnb, device_map="auto", trust_remote_code=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, torch_dtype=torch.float16, trust_remote_code=True
        ).to("cuda")
    try:
        model.gradient_checkpointing_enable()
    except Exception:
        pass
    model = prepare_model_for_kbit_training(model)
    lora = LoraConfig(
        r=64, lora_alpha=128, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=OUT,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=10,
        learning_rate=2e-4,
        logging_steps=1,
        save_strategy="no",
        fp16=True,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    trainer.train()
    model.save_pretrained(OUT)
    tokenizer.save_pretrained(OUT)
    print("DONE saved to", OUT)

if __name__ == "__main__":
    main()

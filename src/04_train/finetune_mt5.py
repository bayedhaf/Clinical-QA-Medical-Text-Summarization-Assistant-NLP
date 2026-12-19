"""Fine-tune mT5-base on the merged Amharic task file (summarize: + answer:).

Smoke test first:   python finetune_mt5.py --root . --max_train 64 --epochs 1
Full run on Colab:  python finetune_mt5.py --root /content/drive/MyDrive/clinical-qa-amharic
Resume after a disconnect: add --resume
"""
import os, json, math, argparse
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq,
                          Seq2SeqTrainer, Seq2SeqTrainingArguments)

p = argparse.ArgumentParser()
p.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
p.add_argument("--model", default="google/mt5-base")
p.add_argument("--epochs", type=float, default=3)
p.add_argument("--lr", type=float, default=5e-4)
p.add_argument("--batch", type=int, default=2)
p.add_argument("--accum", type=int, default=8)
p.add_argument("--max_in", type=int, default=512)
p.add_argument("--max_out", type=int, default=384)
p.add_argument("--max_train", type=int, default=0, help="use only N training examples (smoke test)")
p.add_argument("--out", default="", help="where checkpoints and the final model go (use /content/mt5-out on Colab)")
p.add_argument("--final", default="", help="also save the finished model here (use a Drive folder) so it survives a Colab reset")
p.add_argument("--keep", type=int, default=1, help="how many epoch checkpoints to keep (each is about 2.4 GB)")
p.add_argument("--resume", action="store_true")
a = p.parse_args()

CLEAN = os.path.join(a.root, "data", "clean")
OUT = a.out or os.path.join(a.root, "models", "mt5-amharic-medical")
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.join(a.root, "results"), exist_ok=True)

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForSeq2SeqLM.from_pretrained(a.model)
model.config.use_cache = False

ds = load_dataset("json", data_files={
    "train": os.path.join(CLEAN, "multitask_train.jsonl"),
    "validation": os.path.join(CLEAN, "multitask_validation.jsonl"),
})
if a.max_train:
    ds["train"] = ds["train"].select(range(a.max_train))
    ds["validation"] = ds["validation"].select(range(min(a.max_train, len(ds["validation"]))))

def encode(batch):
    enc = tok(batch["input"], max_length=a.max_in, truncation=True)
    enc["labels"] = tok(text_target=batch["target"], max_length=a.max_out, truncation=True)["input_ids"]
    return enc

ds = ds.map(encode, batched=True, remove_columns=ds["train"].column_names)

warmup = max(1, int(0.05 * math.ceil(len(ds["train"]) / (a.batch * a.accum)) * a.epochs))  # about 5% of all steps
args = Seq2SeqTrainingArguments(
    output_dir=OUT,
    num_train_epochs=a.epochs,
    per_device_train_batch_size=a.batch,
    per_device_eval_batch_size=a.batch,
    gradient_accumulation_steps=a.accum,
    learning_rate=a.lr,
    optim="adafactor",            # low memory, stable for T5-family models
    fp16=False, bf16=False,       # mT5 produces NaN losses in fp16
    gradient_checkpointing=True,  # trades speed for memory (fits a 16 GB T4)
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=a.keep,
    logging_steps=25,
    warmup_steps=warmup,
    predict_with_generate=False,  # ROUGE is computed later in 05_eval
    report_to="none",
    seed=42,
)

trainer = Seq2SeqTrainer(
    model=model, args=args,
    train_dataset=ds["train"], eval_dataset=ds["validation"],
    data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100),
)
trainer.train(resume_from_checkpoint=True if a.resume else None)

trainer.save_model(OUT)
tok.save_pretrained(OUT)
with open(os.path.join(a.root, "results", "training_log.json"), "w", encoding="utf-8") as f:
    json.dump(trainer.state.log_history, f, indent=2)
if a.final:                                   # copy of the finished model on Drive, saved before anything can reset
    os.makedirs(a.final, exist_ok=True)
    model.save_pretrained(a.final)
    tok.save_pretrained(a.final)
    print("final model also saved to", a.final)
print("saved model + tokenizer to", OUT)
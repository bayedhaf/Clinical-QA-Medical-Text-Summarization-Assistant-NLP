"""Generate on the test sets and score with Amharic-aware ROUGE-1/2/L.

For Kaggle, enable a GPU and make the project data and trained checkpoint
available to the notebook. Pass their actual paths using --root and --model_dir.
Add --limit 20 for a quick check before scoring the full test split.
"""
import os, re, csv, json, argparse, torch
from rouge_score import rouge_scorer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

p = argparse.ArgumentParser()
p.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
p.add_argument("--model_dir", default="")
p.add_argument("--limit", type=int, default=0, help="score only N examples per task (quick check)")
p.add_argument("--batch", type=int, default=16)
p.add_argument("--beams", type=int, default=4)
a = p.parse_args()
model_dir = a.model_dir or os.path.join(a.root, "models", "mt5-amharic-medical")
dev = "cuda" if torch.cuda.is_available() else "cpu"

class AmharicTok:                       # the default ROUGE tokenizer deletes Ge'ez letters, so split on spaces and punctuation
    def tokenize(self, text):
        return [t for t in re.split(r"[\s።፣፤፥፦፧፨!?.,;:\"'()\[\]{}<>-]+", text) if t]
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=AmharicTok())

tok = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).to(dev).eval()
rows = [json.loads(l) for l in open(os.path.join(a.root, "data", "clean", "multitask_test.jsonl"), encoding="utf-8")]

def generate(texts, max_new):
    out = [None] * len(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # similar lengths together = faster
    for s in range(0, len(order), a.batch):
        idx = order[s:s + a.batch]
        enc = tok([texts[i] for i in idx], max_length=512, truncation=True, padding=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, num_beams=a.beams, no_repeat_ngram_size=3, early_stopping=True)
        for i, g in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            out[i] = g
        print(f"  {min(s + a.batch, len(order))}/{len(order)}", end="\r")
    return out

def lead1(text):                        # baseline: first sentence of the article
    body = text.split(":", 1)[-1].strip()
    return re.split(r"(?<=[።፧!?])\s+", body)[0]

def mean(scores, key):
    return round(100 * sum(s[key].fmeasure for s in scores) / len(scores), 2)

results, preds = [], []
for task, max_new in [("summarize", 128), ("answer", 256)]:
    sub = [r for r in rows if r["task"] == task]
    if a.limit: sub = sub[:a.limit]
    print(f"\n{task}: {len(sub)} test examples")
    hyp = generate([r["input"] for r in sub], max_new)
    sc = [scorer.score(r["target"], h) for r, h in zip(sub, hyp)]
    results.append({"task": task, "system": "fine-tuned mT5", "n": len(sub), **{k: mean(sc, k) for k in ["rouge1", "rouge2", "rougeL"]}})
    if task == "summarize":
        bs = [scorer.score(r["target"], lead1(r["input"])) for r in sub]
        results.append({"task": task, "system": "baseline: first sentence", "n": len(sub), **{k: mean(bs, k) for k in ["rouge1", "rouge2", "rougeL"]}})
    for r, h, s in zip(sub, hyp, sc):
        preds.append({"task": task, "qtype": r.get("qtype", ""), "input": r["input"][:500], "reference": r["target"], "prediction": h,
                      "rougeL": round(100 * s["rougeL"].fmeasure, 2)})

os.makedirs(os.path.join(a.root, "results"), exist_ok=True)
with open(os.path.join(a.root, "results", "rouge_scores.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["task", "system", "n", "rouge1", "rouge2", "rougeL"]); w.writeheader(); w.writerows(results)
with open(os.path.join(a.root, "results", "predictions_test.jsonl"), "w", encoding="utf-8") as f:
    for r in preds: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("\n")
for r in results: print(r)
print("saved results/rouge_scores.csv and results/predictions_test.jsonl")
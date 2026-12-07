"""Compare the custom Amharic BPE with the mT5 tokenizer on held-out text."""
import os, json, csv, random
from tokenizers import Tokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLEAN = os.path.join(ROOT, "data", "clean")
N = 2000

def sample_texts():
    out = []
    for name, keys in [("sum_validation.jsonl", ("text",)), ("qa_validation.jsonl", ("question", "answer"))]:
        with open(os.path.join(CLEAN, name), encoding="utf-8") as f:
            for l in f:
                r = json.loads(l)
                for k in keys:
                    out += [p for p in r[k].splitlines() if len(p.split()) >= 3]
    random.Random(1).shuffle(out)
    return out[:N]

texts = sample_texts()
words = sum(len(t.split()) for t in texts)
custom = Tokenizer.from_file(os.path.join(ROOT, "tokenizer", "amharic_bpe.json"))
unk_id = custom.token_to_id("<unk>")

def stats(name, encode):
    ids = [encode(t) for t in texts]
    tokens = sum(len(i) for i in ids)
    return {"tokenizer": name, "tokens": tokens, "words": words,
            "tokens_per_word": round(tokens / words, 3)}

rows = []
r = stats("custom BPE (16k)", lambda t: custom.encode(t).ids)
r["unk_rate"] = round(sum(i == unk_id for t in texts for i in custom.encode(t).ids) / r["tokens"], 5)
r["vocab"] = custom.get_vocab_size()
rows.append(r)

try:
    from transformers import AutoTokenizer
    mt5 = AutoTokenizer.from_pretrained("google/mt5-base")
    r = stats("mT5-base", lambda t: mt5(t, add_special_tokens=False)["input_ids"])
    r["unk_rate"] = round(sum(i == mt5.unk_token_id for t in texts
                              for i in mt5(t, add_special_tokens=False)["input_ids"]) / r["tokens"], 5)
    r["vocab"] = len(mt5)
    rows.append(r)
except Exception as e:
    print("Could not load mT5 tokenizer (needs internet / transformers):", e)

for r in rows:
    print(r)
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
with open(os.path.join(ROOT, "results", "tokenizer_comparison.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["tokenizer", "vocab", "tokens", "words", "tokens_per_word", "unk_rate"])
    w.writeheader(); w.writerows(rows)
print("saved results/tokenizer_comparison.csv")
import os, json, random
import pandas as pd
from collections import defaultdict
from normalize_amharic import normalize_line, geez_ratio

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "data", "raw")
CLEAN = os.path.join(ROOT, "data", "clean")
os.makedirs(CLEAN, exist_ok=True)

df = pd.read_excel(os.path.join(RAW, "AmharicHQA.xlsx"))
df.columns = ["qtype", "question", "answer"]
for c in df.columns:
    df[c] = df[c].astype(str).map(lambda t: " ".join(normalize_line(t).split()))

df = df[(df.question.str.len() > 0) & (df.answer.str.split().str.len() >= 5)]
df = df[(df.question.map(geez_ratio) >= 0.4) & (df.answer.map(geez_ratio) >= 0.7)]
df = df.drop_duplicates(["question", "answer"])

# group by question text so identical questions never cross splits
groups = defaultdict(list)
for r in df.to_dict("records"):
    groups[r["question"]].append(r)
keys = sorted(groups)
random.Random(42).shuffle(keys)
n = len(keys)
cut1, cut2 = int(n * 0.8), int(n * 0.9)
splits = {"train": keys[:cut1], "validation": keys[cut1:cut2], "test": keys[cut2:]}

for name, ks in splits.items():
    rows = [r for k in ks for r in groups[k]]
    with open(os.path.join(CLEAN, f"qa_{name}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(name, len(rows))
print("total kept:", len(df), "of 2051")
print(df.qtype.value_counts())
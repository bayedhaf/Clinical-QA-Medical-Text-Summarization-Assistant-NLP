import os, json, random, statistics

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLEAN = os.path.join(ROOT, "data", "clean")
STATS = os.path.join(ROOT, "data", "stats")
os.makedirs(STATS, exist_ok=True)

def read(name):
    with open(os.path.join(CLEAN, name), encoding="utf-8") as f:
        return [json.loads(l) for l in f]

stats = {}
for split in ["train", "validation", "test"]:
    rows = []
    for r in read(f"sum_{split}.jsonl"):
        rows.append({"task": "summarize", "input": "summarize: " + r["text"], "target": r["summary"]})
    for r in read(f"qa_{split}.jsonl"):
        rows.append({"task": "answer", "input": "answer: " + r["question"], "target": r["answer"],
                     "qtype": r["qtype"]})
    if split == "train":
        random.Random(42).shuffle(rows)
    with open(os.path.join(CLEAN, f"multitask_{split}.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = {}
    for task in ["summarize", "answer"]:
        sub = [r for r in rows if r["task"] == task]
        iw = [len(r["input"].split()) for r in sub]
        tw = [len(r["target"].split()) for r in sub]
        s[task] = {"examples": len(sub),
                   "input_words_median": statistics.median(iw), "input_words_max": max(iw),
                   "target_words_median": statistics.median(tw), "target_words_max": max(tw)}
    stats[split] = s
    print(split, {t: v["examples"] for t, v in s.items()})

with open(os.path.join(STATS, "dataset_stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)
print("saved data/stats/dataset_stats.json")
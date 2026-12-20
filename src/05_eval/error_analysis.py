"""Stage 5, part 2: error analysis from results/predictions_test.jsonl (no GPU needed).

  python error_analysis.py --root <project root>
Prints summary statistics and writes results/error_analysis_sample.csv: 15 summaries + 15 answers
for you to label by hand (column 'label': faithful / missing info / wrong fact / repetition / copy / other).
"""
import os, re, csv, json, random, argparse, statistics as st
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
p.add_argument("--n", type=int, default=15, help="examples per task for the manual sample")
a = p.parse_args()
res = os.path.join(a.root, "results")
rows = [json.loads(l) for l in open(os.path.join(res, "predictions_test.jsonl"), encoding="utf-8")]

def words(t): return [w for w in re.split(r"[\s።፣፤፥፦፧፨!?.,;:\"'()\[\]{}<>-]+", t) if w]
def rep_rate(t):                                   # share of repeated word trigrams (loops)
    w = words(t); tri = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
    return 0.0 if not tri else 1 - len(set(tri)) / len(tri)

for task in ["summarize", "answer"]:
    sub = [r for r in rows if r["task"] == task]
    if not sub: continue
    pl = [len(words(r["prediction"])) for r in sub]; rl = [len(words(r["reference"])) for r in sub]
    copy = [len(set(words(r["prediction"])) & set(words(r["input"]))) / max(1, len(set(words(r["prediction"])))) for r in sub]
    print(f"\n== {task}: {len(sub)} examples")
    print(f"  median words: prediction {st.median(pl)}, reference {st.median(rl)}")
    print(f"  very short predictions (<5 words): {sum(x < 5 for x in pl)}")
    print(f"  repetition (>20% repeated trigrams): {sum(rep_rate(r['prediction']) > 0.2 for r in sub)}")
    if task == "summarize":
        print(f"  mean share of prediction words that also appear in the article: {round(100 * st.mean(copy))}%")
    print(f"  mean ROUGE-L: {round(st.mean(r['rougeL'] for r in sub), 2)}")
    if task == "answer":
        by = defaultdict(list)
        for r in sub: by[r["qtype"]].append(r["rougeL"])
        print("  ROUGE-L by question type (n):")
        for k, v in sorted(by.items(), key=lambda kv: -len(kv[1])): print(f"    {k}: {round(st.mean(v), 2)} ({len(v)})")

random.seed(7)
sample = []
for task in ["summarize", "answer"]:
    sub = [r for r in rows if r["task"] == task]
    sample += random.sample(sub, min(a.n, len(sub)))
with open(os.path.join(res, "error_analysis_sample.csv"), "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["task", "qtype", "input (start)", "reference", "prediction", "rougeL", "label", "note"])
    for r in sample: w.writerow([r["task"], r["qtype"], r["input"][:300], r["reference"], r["prediction"], r["rougeL"], "", ""])
print("\nsaved results/error_analysis_sample.csv (open in Excel and fill the 'label' column)")
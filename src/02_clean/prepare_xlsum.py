import os, json
from normalize_amharic import normalize_line, geez_ratio

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "data", "raw")
CLEAN = os.path.join(ROOT, "data", "clean")
os.makedirs(CLEAN, exist_ok=True)

def clean(t):
    return "\n".join(l for l in (normalize_line(x) for x in str(t).splitlines()) if l)

for split in ["train", "validation", "test"]:
    n_in = kept = 0
    with open(os.path.join(CLEAN, f"sum_{split}.jsonl"), "w", encoding="utf-8") as out:
        for line in open(os.path.join(RAW, f"xlsum_{split}.jsonl"), encoding="utf-8"):
            n_in += 1
            r = json.loads(line)
            t, s = clean(r["text"]), normalize_line(r["summary"])
            if geez_ratio(t) < 0.7 or geez_ratio(s) < 0.7 or len(t.split()) < 30:
                continue
            out.write(json.dumps({"id": r["id"], "text": t, "summary": s}, ensure_ascii=False) + "\n")
            kept += 1
    print(f"{split}: {kept} kept of {n_in}")
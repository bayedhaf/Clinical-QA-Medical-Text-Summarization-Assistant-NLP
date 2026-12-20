"""Stage 6: quantize the fine-tuned mT5 with CTranslate2 (int8) and compare with the original.

  python quantize.py --root <project root> [--model_dir <folder>] [--n 100] [--no_compare]
Needs: pip install ctranslate2 transformers torch rouge-score   (run it on Kaggle or Colab)
Output: models/mt5-ct2-int8/  and  results/quantization_comparison.csv
"""
import os, re, csv, time, json, argparse
import ctranslate2
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--root", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
p.add_argument("--model_dir", default="")
p.add_argument("--out_dir", default="")
p.add_argument("--n", type=int, default=100, help="test summaries used for the comparison")
p.add_argument("--no_compare", action="store_true")
a = p.parse_args()
src = a.model_dir or os.path.join(a.root, "models", "mt5-amharic-medical")
out = a.out_dir or os.path.join(a.root, "models", "mt5-ct2-int8")
os.makedirs(os.path.join(a.root, "results"), exist_ok=True)

def folder_mb(d):
    return round(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(d) for f in fs) / 1e6)

print("converting", src, "->", out)
ctranslate2.converters.TransformersConverter(src).convert(out, quantization="int8", force=True)
tok = AutoTokenizer.from_pretrained(src); tok.save_pretrained(out)      # keep the tokenizer next to the model
rows = [{"system": "original (fp32)", "size_mb": folder_mb(src)}, {"system": "CTranslate2 int8", "size_mb": folder_mb(out)}]
print(rows)

if not a.no_compare:
    import torch
    from rouge_score import rouge_scorer
    from transformers import AutoModelForSeq2SeqLM
    class Tok:
        def tokenize(self, t): return [w for w in re.split(r"[\s።፣፤፥፦፧፨!?.,;:\"'()\[\]{}<>-]+", t) if w]
    sc = rouge_scorer.RougeScorer(["rougeL"], tokenizer=Tok())
    test = [json.loads(l) for l in open(os.path.join(a.root, "data", "clean", "multitask_test.jsonl"), encoding="utf-8")]
    test = [r for r in test if r["task"] == "summarize"][: a.n]
    # original model (GPU if present)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = AutoModelForSeq2SeqLM.from_pretrained(src).to(dev).eval()
    t0 = time.time(); hyp = []
    for r in test:
        enc = tok(r["input"], max_length=512, truncation=True, return_tensors="pt").to(dev)
        with torch.no_grad():
            g = m.generate(**enc, max_new_tokens=128, num_beams=4, no_repeat_ngram_size=3, early_stopping=True)
        hyp.append(tok.decode(g[0], skip_special_tokens=True))
    rows[0].update(device=dev, sec_per_summary=round((time.time() - t0) / len(test), 2),
                   rougeL=round(100 * sum(sc.score(r["target"], h)["rougeL"].fmeasure for r, h in zip(test, hyp)) / len(test), 2))
    del m
    # quantized model on CPU
    tr = ctranslate2.Translator(out, device="cpu", compute_type="int8")
    t0 = time.time(); hyp = []
    for r in test:
        toks = tok.convert_ids_to_tokens(tok.encode(r["input"], max_length=512, truncation=True))
        res = tr.translate_batch([toks], beam_size=4, max_decoding_length=128, no_repeat_ngram_size=3)
        hyp.append(tok.decode(tok.convert_tokens_to_ids(res[0].hypotheses[0]), skip_special_tokens=True))
    rows[1].update(device="cpu", sec_per_summary=round((time.time() - t0) / len(test), 2),
                   rougeL=round(100 * sum(sc.score(r["target"], h)["rougeL"].fmeasure for r, h in zip(test, hyp)) / len(test), 2))
    print(rows)

with open(os.path.join(a.root, "results", "quantization_comparison.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["system", "size_mb", "device", "sec_per_summary", "rougeL"], restval="")
    w.writeheader(); w.writerows(rows)
print("saved results/quantization_comparison.csv")
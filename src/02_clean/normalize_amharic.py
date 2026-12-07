import json, re, os, unicodedata, hashlib

# ---------------- settings ----------------
INPUT_FILES = ["raw_moh.jsonl", "raw_private.jsonl"]   # raw files (jsonl with "url" and "text")
OUT_JSONL = "clean_amharic.jsonl"                      # cleaned documents
OUT_SENT = "clean_sentences.txt"                       # one Amharic sentence per line
MIN_LINE_RATIO = 0.7      # a line must be at least 70% Amharic letters, otherwise it is dropped
MIN_DOC_WORDS = 20        # a document needs at least 20 Amharic words after cleaning
STRIP_LATIN_WORDS = False # True = also delete English words inside Amharic lines
# ------------------------------------------

# Homophone letters -> one standard letter (all 7 vowel orders, built from Unicode ranges)
HOMOPHONE_RANGES = [
    (0x1210, 0x1200),  # ሐ -> ሀ
    (0x1280, 0x1200),  # ኀ -> ሀ
    (0x1220, 0x1230),  # ሠ -> ሰ
    (0x12D0, 0x12A0),  # ዐ -> አ
    (0x1340, 0x1338),  # ፀ -> ጸ
]
TABLE = {}
for src, dst in HOMOPHONE_RANGES:
    for k in range(7):
        TABLE[src + k] = dst + k

def geez_ratio(t):
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return 0.0
    return sum("\u1200" <= c <= "\u137F" for c in letters) / len(letters)

URL_RE   = re.compile(r"(https?://\S+|www\.\S+|\b\S+\.(com|org|net|gov|edu|et)\b\S*)", re.I)
EMAIL_RE = re.compile(r"\S+@\S+\.\S+")
PHONE_RE = re.compile(r"(\+?\d[\d\s\-()]{7,}\d)")
TAG_RE   = re.compile(r"<[^>]+>")
ZERO_RE  = re.compile(r"[\u200b\u200c\u200d\ufeff]")
LATIN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9\-']*\b")

def normalize_line(line):
    line = unicodedata.normalize("NFC", line)
    line = ZERO_RE.sub("", line)
    line = TAG_RE.sub(" ", line)
    line = URL_RE.sub(" ", line)                   # links removed
    line = EMAIL_RE.sub(" ", line)
    line = PHONE_RE.sub(" ", line)
    line = line.translate(TABLE)                   # homophone letters
    line = line.replace("\u1361", " ")             # old Ethiopic word separator ፡
    line = line.replace("\u1365", "\u1363")        # ፥ -> ፣
    line = re.sub(r"[“”„«»]", '"', line)
    line = re.sub(r"[‘’‚`´]", "'", line)
    line = re.sub(r"([።፧፤፣])\1+", r"\1", line)    # repeated punctuation
    line = re.sub(r"\s+([።፧፣፤!?])", r"\1", line)     # no space before punctuation
    line = re.sub(r"\s+", " ", line).strip()
    return line

def clean_document(text):
    kept = []
    for raw in str(text).splitlines():
        line = normalize_line(raw)
        if not line or geez_ratio(line) < MIN_LINE_RATIO:
            continue                               # other languages / noise ignored
        if STRIP_LATIN_WORDS:
            line = re.sub(r"\s+", " ", LATIN_RE.sub(" ", line)).strip()
        kept.append(line)
    return "\n".join(kept)

def sentences(text):
    parts = re.split(r"(?<=[።፧!?])\s+", text.replace("\n", " "))
    return [p.strip() for p in parts if len(p.split()) >= 3 and geez_ratio(p) >= MIN_LINE_RATIO]

def main():
    seen_docs, seen_lines = set(), set()
    n_in = n_kept = n_sent = 0
    with open(OUT_JSONL, "w", encoding="utf-8") as fo, open(OUT_SENT, "w", encoding="utf-8") as fs:
        for path in INPUT_FILES:
            if not os.path.exists(path):
                print("missing:", path); continue
            for line in open(path, encoding="utf-8"):
                n_in += 1
                rec = json.loads(line)
                paras = []
                for p in clean_document(rec["text"]).splitlines():
                    h = hashlib.md5(p.encode()).hexdigest()
                    if h in seen_lines:             # repeated menu/footer lines
                        continue
                    seen_lines.add(h); paras.append(p)
                text = "\n".join(paras)
                if len(text.split()) < MIN_DOC_WORDS:
                    continue
                h = hashlib.md5(text.encode()).hexdigest()
                if h in seen_docs:
                    continue
                seen_docs.add(h)
                fo.write(json.dumps({"url": rec.get("url", ""), "source": os.path.basename(path),
                                     "text": text}, ensure_ascii=False) + "\n")
                for s in sentences(text):
                    fs.write(s + "\n"); n_sent += 1
                n_kept += 1
    print(f"documents in: {n_in} | kept (Amharic, clean, unique): {n_kept} | sentences: {n_sent}")
    print("saved:", os.path.abspath(OUT_JSONL), "and", os.path.abspath(OUT_SENT))

if __name__ == "__main__":
    main()
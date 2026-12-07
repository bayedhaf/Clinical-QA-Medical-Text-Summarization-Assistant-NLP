import json
rows = [json.loads(l) for l in open("raw_moh.jsonl", encoding="utf-8")]
print(len(rows), "pages")

def geez_ratio(t):
    letters = [c for c in t if c.isalpha()]
    return sum("\u1200" <= c <= "\u137F" for c in letters) / len(letters) if letters else 0

amharic = [r for r in rows if geez_ratio(r["text"]) > 0.8]
print(len(amharic), "mostly Amharic pages")
print(amharic[0]["url"]); print(amharic[0]["text"][:500])
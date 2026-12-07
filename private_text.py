import requests, trafilatura, json, time, os

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
urls = open("urls1.txt", encoding="utf-8").read().split()
saved, errors = 0, 0

with open("raw_private.jsonl", "w", encoding="utf-8") as f:
    for i, u in enumerate(urls, 1):
        try:
            r = requests.get(u, headers=HEADERS, timeout=30)
            text = trafilatura.extract(r.text) if r.status_code == 200 else None
        except Exception:
            text, errors = None, errors + 1
        if text and len(text.split()) > 20:
            f.write(json.dumps({"url": u, "text": text}, ensure_ascii=False) + "\n")
            f.flush()
            saved += 1
        if i % 20 == 0:
            print(f"{i}/{len(urls)} done, saved {saved}, errors {errors}")
        time.sleep(2)

print("saved pages:", saved)
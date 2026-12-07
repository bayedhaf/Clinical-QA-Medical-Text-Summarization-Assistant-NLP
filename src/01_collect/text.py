# !pip -q install trafilatura
import trafilatura, json, time

urls = open("urls.txt", encoding="utf-8").read().split()
saved = 0

with open("raw_private.jsonl", "w", encoding="utf-8") as f:
    for i, u in enumerate(urls, 1):
        html = trafilatura.fetch_url(u)
        text = trafilatura.extract(html) if html else None
        if text and len(text.split()) > 20:
            f.write(json.dumps({"url": u, "text": text}, ensure_ascii=False) + "\n")
            saved += 1
        if i % 20 == 0:
            print(f"{i}/{len(urls)} done, saved {saved}")
        time.sleep(2)

print("saved pages:", saved)
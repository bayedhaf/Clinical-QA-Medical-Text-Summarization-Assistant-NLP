import requests, time
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

HEADERS = {"User-Agent": "student-research-bot (university project)"}

BASE = "https://ethiotebibhospital.com"
LIST_URL = BASE + "/PAGE-PATTERN-HERE/{p}"     # e.g. BASE + "/blog/page/{p}" or BASE + "/news?page={p}"
ARTICLE_MARKER = "/ARTICLE-PATH-HERE/"          # e.g. "/blog/" or "/post/"
DOMAIN = urlparse(BASE).netloc

def article_links(page_url):
    r = requests.get(page_url, timeout=30, headers=HEADERS)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")
    out = set()
    for a in soup.find_all("a", href=True):
        url = urljoin(page_url, a["href"]).split("#")[0]
        if urlparse(url).netloc == DOMAIN and ARTICLE_MARKER in url:
            out.add(url)
    return out

found_all = set()
for p in range(1, 21):                           # try 20 list pages first
    try:
        found = article_links(LIST_URL.format(p=p))
    except Exception as e:
        print(f"page {p}: stop ({e})")
        break
    if not found - found_all:                    # nothing new: end of the list
        print(f"page {p}: no new links, stop")
        break
    found_all |= found
    print(f"page {p}: {len(found)} links (total {len(found_all)})")
    time.sleep(2)

with open("urls1.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(sorted(found_all)))
print("TOTAL:", len(found_all))
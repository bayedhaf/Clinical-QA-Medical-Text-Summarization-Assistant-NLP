# import requests, time
# from bs4 import BeautifulSoup
# from urllib.parse import urljoin, urlparse

# HEADERS = {"User-Agent": "student-research-bot (university project)"}
# DOMAIN = "www.moh.gov.et"

# def node_links(page_url):
#     r = requests.get(page_url, timeout=30, headers=HEADERS)
#     r.raise_for_status()
#     soup = BeautifulSoup(r.text, "html.parser")
#     out = set()
#     for a in soup.find_all("a", href=True):
#         url = urljoin(page_url, a["href"]).split("#")[0]
#         if urlparse(url).netloc == DOMAIN and "/am/node/" in url:
#             out.add(url)
#     return out

# article_links = set()
# for p in range(0, 39):                      # pages 0..38
#     try:
#         found = node_links(f"https://www.moh.gov.et/am/articles?page={p}")
#         article_links |= found
#         print(f"page {p}: {len(found)} links (total {len(article_links)})")
#     except Exception as e:
#         print(f"page {p}: error {e}")
#     time.sleep(2)

# article_links.add("https://www.moh.gov.et/am/marburg-response")   # medical page found earlier

# with open("urls.txt", "w", encoding="utf-8") as f:
#     f.write("\n".join(sorted(article_links)))
# print("TOTAL article links:", len(article_links))

import requests, re, time

HEADERS = {"User-Agent": "student-research-bot (university project)"}
SITE = "https://ethiotebibhospital.com"

def sitemap_urls(url, depth=0):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    locs = re.findall(r"<loc>(.*?)</loc>", r.text)
    urls = []
    for loc in locs:
        if loc.endswith(".xml") and depth < 2:      # a sitemap index points to more sitemaps
            time.sleep(1)
            urls += sitemap_urls(loc, depth + 1)
        else:
            urls.append(loc)
    return urls

all_urls = sorted(set(sitemap_urls(SITE + "/sitemap.xml")))
print(len(all_urls), "urls")
for u in all_urls[:30]:
    print(u)

with open("urls1.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(all_urls))
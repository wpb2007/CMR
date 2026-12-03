"""Stream the Amazon-Reviews-2023 Books metadata and keep ONLY the ASINs
used by our LCF split (data/amazon_books/item_list.txt).

The full file is several GB; we never store it.  Output:
data/amazon_books/item_meta.json  {asin: {title, categories, description}}
"""
import json, time, urllib.request
from pathlib import Path

URL = ("https://hf-mirror.com/datasets/McAuley-Lab/Amazon-Reviews-2023"
       "/resolve/main/raw/meta_categories/meta_Books.jsonl")
ids = set()
with open("data/amazon_books/item_list.txt") as f:
    next(f)
    for line in f:
        p = line.split()
        if len(p) == 2:
            ids.add(p[0])
print(f"target ASINs: {len(ids)}", flush=True)

out = {}
t0 = time.time()
req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=180) as r:
    for i, raw in enumerate(r):
        try:
            o = json.loads(raw)
        except Exception:
            continue
        a = o.get("parent_asin") or o.get("asin")
        if a in ids and a not in out:
            out[a] = {"title": (o.get("title") or "")[:300],
                      "categories": o.get("categories") or [],
                      "description": (o.get("description") or [""])[0][:500]}
        if i and i % 200000 == 0:
            print(f"  {i} lines, {len(out)} matched, "
                  f"{time.time()-t0:.0f}s", flush=True)
Path("data/amazon_books/item_meta.json").write_text(json.dumps(out))
print(f"DONE {len(out)}/{len(ids)} matched in {time.time()-t0:.0f}s", flush=True)

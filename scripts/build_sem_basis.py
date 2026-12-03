"""Build a frozen SEMANTIC content basis from Amazon book titles.

Why: the PPMI/SVD i2i basis explains only ~2% of the co-occurrence
structure and is indistinguishable from a random basis in the ablation
(books R=2: full 0.0443 vs crand 0.0456).  A semantic basis from the item
text is the remaining legitimate way to make 'which items are retrieved'
matter.

Input : data/amazon_books/item_meta.json   (asin -> title/categories)
        data/amazon_books/item_list.txt    (asin -> internal id)
Output: data/amazon_books/content_sem.pt   (vocab x 384, row0 = 0)
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

META = Path("data/amazon_books/item_meta.json")
OUT = Path("data/amazon_books/content_sem.pt")
MODEL = "BAAI/bge-small-en-v1.5"


def main():
    meta = json.load(open(META))
    id2asin = {}
    with open("data/amazon_books/item_list.txt") as f:
        next(f)
        for line in f:
            p = line.split()
            if len(p) == 2:
                id2asin[int(p[1])] = p[0]
    vocab = max(id2asin) + 2
    print(f"meta entries={len(meta)} items={len(id2asin)} vocab={vocab}")

    texts, idx = [], []
    for i, asin in id2asin.items():
        m = meta.get(asin)
        if not m:
            continue
        cats = " > ".join(" > ".join(c) if isinstance(c, list) else str(c)
                          for c in (m.get("categories") or [])[:3])
        t = " ".join(x for x in [m.get("title", ""), cats,
                                 m.get("description", "")] if x).strip()
        if not t:
            continue
        texts.append(t[:512]); idx.append(i)
    print(f"encoded items={len(texts)} coverage={len(texts)/len(id2asin):.1%}")

    from sentence_transformers import SentenceTransformer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL, device=dev)
    emb = model.encode(texts, batch_size=512, show_progress_bar=True,
                       normalize_embeddings=True, convert_to_numpy=True)
    basis = np.zeros((vocab, emb.shape[1]), dtype=np.float32)
    basis[np.array(idx)] = emb.astype(np.float32)
    norms = np.linalg.norm(basis, axis=1, keepdims=True).clip(min=1e-8)
    basis = (basis / norms).astype(np.float32)
    basis[0] = 0.0
    torch.save(torch.from_numpy(basis), OUT)
    (OUT.with_suffix(".json")).write_text(json.dumps(
        {"source": "amazon_2023_meta_bge_small", "model": MODEL,
         "vocab": vocab, "dim": int(emb.shape[1]),
         "coverage": len(texts) / len(id2asin)}))
    print(f"wrote {OUT} {tuple(basis.shape)}")


if __name__ == "__main__":
    main()

"""Build a frozen, seeded, data-derived item-item co-occurrence ("i2i")
content basis for the LCF domains.

The 'content' retrieval strategy indexes the memory bank in a FROZEN
item-content space.  In the original code the ml-1m / amazon_books /
yelp18 bases were *random* placeholder projections (no content signal),
which caps how well selective retrieval can beat the uniform control.
This derives a real content structure straight from the corpus:
PPMI-weighted co-occurrence of items within user histories, then a
deterministic (seeded) spectral embedding to c_dim dims.  Frozen before
training and identical across strategies/seeds, so the comparison stays
fair.  Output:  data/<domain>/content_i2i.pt  (+ .json provenance).

Usage:  python -m scripts.build_i2i_basis --domain ml-1m
         python -m scripts.build_i2i_basis --all
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from mlmemory.data import DATASETS


def _user_seqs(domain: str):
    d = DATASETS[domain]
    p = Path(d["data_dir"])
    if d["kind"] == "json":
        users = json.loads((p / "train.json").read_text(encoding="utf-8"))
        return [u for u in users if len(u) >= 2]
    out = []
    for line in (p / "train.txt").open(encoding="utf-8"):
        parts = line.split()
        if len(parts) >= 3:
            items = [int(x) for x in parts[1:]]
            if len(items) >= 2:
                out.append(items)
    return out


def build_i2i_basis(domain: str, c_dim: int = 128,
                    window: int = 40, seed: int = 0,
                    data_root: str = "data") -> Path:
    seqs = _user_seqs(domain)
    n_raw = int(max(max(u) for u in seqs)) + 1
    vocab = n_raw + 1
    print(f"[i2i:{domain}] {len(seqs)} users, raw items={n_raw}, "
          f"vocab(after +1 shift)={vocab}", flush=True)

    # ---- windowed PPMI co-occurrence (sparse, symmetric) --------------
    cnt: Counter = Counter()
    for u in seqs:
        n = len(u)
        for i in range(n):
            a = u[i]
            for j in range(max(0, i - window), min(n, i + window + 1)):
                if j == i:
                    continue
                b = u[j]
                if a == b:
                    continue
                key = (a, b) if a < b else (b, a)
                cnt[key] += 1
    print(f"[i2i:{domain}] unique windowed pairs={len(cnt)}", flush=True)
    rows, cols, data = [], [], []
    for (a, b), c in cnt.items():
        rows += [a, b]
        cols += [b, a]
        data += [c, c]
    A = sparse.coo_matrix((data, (rows, cols)), shape=(n_raw, n_raw)).tocsr()
    A_coo = A.tocoo()
    # PPMI: log2( N * n_ab / (n_a * n_b) ), negatives clipped to 0
    deg = np.array((A > 0).sum(1)).ravel().astype(float)
    denom = deg[A_coo.row] * deg[A_coo.col] + 1e-9   # O(nnz), no n^2
    pmi = np.log2(A_coo.data * len(seqs) / denom)
    pmi = np.clip(pmi, 0, None)
    P = sparse.coo_matrix((pmi, (A_coo.row, A_coo.col)),
                          shape=(n_raw, n_raw)).tocsr()
    P.eliminate_zeros()
    P = (0.5 * (P + P.T)).tocsr()
    # PPMI is often very sparse; fall back to (symmetric) co-occurrence
    # counts when the positive-PMI graph is too thin for a stable SVD.
    if P.nnz < max(20000, c_dim * 500):
        print(f"[i2i:{domain}] PPMI too sparse ({P.nnz}); "
              f"using co-occurrence counts", flush=True)
        P = (0.5 * (A + A.T)).tocsr()
    P.data = P.data / (P.data.max() + 1e-9)      # scale to ~1
    print(f"[i2i:{domain}] basis matrix nnz={P.nnz}", flush=True)

    # ---- deterministic spectral embedding to c_dim --------------------
    if n_raw <= 6000:
        M = P.toarray()
        M = M / (np.linalg.norm(M) + 1e-9)
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
        emb = Vt[:c_dim].T                        # -> (n_raw, c_dim)
    else:
        from sklearn.decomposition import TruncatedSVD
        svd = TruncatedSVD(n_components=c_dim, random_state=seed)
        emb = svd.fit_transform(P)
        emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

    emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)
    basis = np.zeros((vocab, c_dim), dtype=np.float32)
    basis[1:] = emb.astype(np.float32)          # shifted ids: s <- raw s-1
    norms = np.linalg.norm(basis, axis=1, keepdims=True).clip(min=1e-8)
    basis = (basis / norms).astype(np.float32)
    basis[0] = 0.0
    out = Path(data_root) / domain / "content_i2i.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.from_numpy(basis), out)
    out.with_name("content_i2i.json").write_text(json.dumps(
        {"source": "i2i_ppmi_svd", "vocab": vocab, "c_dim": c_dim,
         "window": window, "seed": seed, "n_users": len(seqs),
         "n_raw_items": n_raw}), encoding="utf-8")
    print(f"[i2i:{domain}] wrote {out} shape={tuple(basis.shape)}",
          flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--c_dim", type=int, default=128)
    p.add_argument("--window", type=int, default=40)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_root", default="data")
    args = p.parse_args()
    domains = [args.domain] if args.domain else \
        [d for d in ("ml-1m", "amazon_books", "yelp18") if d in DATASETS]
    for d in domains:
        build_i2i_basis(d, c_dim=args.c_dim, window=args.window,
                        seed=args.seed, data_root=args.data_root)


if __name__ == "__main__":
    main()

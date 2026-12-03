"""Does the memory bank carry incremental signal when the context window
is SHORT?  (Route B diagnostic.)

For R in {2,3,5,10}: build the transition prior from train, then score
val with
    s = norm(context-prior) + lam * norm(bank-prior)
and sweep lam.  If the bank term helps at small R (and stops helping at
R=10), the "short window + memory bank" narrative is empirically real and
the main protocol should move to that R.

Books and yelp; train-derived co-occurrence only (no labels of val/test).
"""
from __future__ import annotations
import argparse
import numpy as np
import scipy.sparse as sp
import torch

from mlmemory.data import DataConfig, load_all


def build_prior(train, V):
    rows, cols = [], []
    for s in train:
        hist = [h for h in torch.cat(
            [s.context, s.bank[s.bank_mask]]).tolist() if h > 0]
        if hist:
            rows.extend(hist)
            cols.extend([s.target] * len(hist))
    return sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                         shape=(V, V)).tocsr()


def score_blocks(samples, M, V, bs=1000):
    out = []
    for i in range(0, len(samples), bs):
        b = samples[i:i + bs]
        Hc = sp.lil_matrix((len(b), V), dtype=np.float32)
        Hb = sp.lil_matrix((len(b), V), dtype=np.float32)
        for r, s in enumerate(b):
            for j in [x for x in s.context.tolist() if x > 0]:
                Hc[r, j] = 1.0
            for j in s.bank[s.bank_mask].tolist():
                if j > 0:
                    Hb[r, j] = 1.0
        out.append((np.asarray((Hc.tocsr() @ M).todense()),
                    np.asarray((Hb.tocsr() @ M).todense()),
                    np.array([s.target for s in b])))
    return out


def hr(blocks, lam, k=10):
    hits = []
    for sc, sb, tgt in blocks:
        scn = sc / np.maximum(sc.max(1, keepdims=True), 1e-9)
        sbn = sb / np.maximum(sb.max(1, keepdims=True), 1e-9)
        s = scn + lam * sbn
        s[:, 0] = -1e9
        top = np.argpartition(-s, k, axis=1)[:, :k]
        hits.append((top == tgt[:, None]).any(1))
    return float(np.concatenate(hits).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="amazon_books")
    ap.add_argument("--B", type=int, default=256)
    ap.add_argument("--Rs", default="2,3,5,10")
    args = ap.parse_args()
    for R in [int(x) for x in args.Rs.split(",")]:
        tr, va, te, vocab = load_all(
            DataConfig(domain=args.domain, recent_len=R, bank_max=args.B),
            seed=0)
        M = build_prior(tr, vocab)
        vb = score_blocks(va, M, vocab)
        bs = np.concatenate([b for _, _, b in []]) if False else None
        bank_sizes = []
        print(f"\n### R={R} train={len(tr)} val={len(va)}", flush=True)
        for lam in [0.0, 0.1, 0.2, 0.5, 1.0]:
            print(f"  R={R:2d} lam={lam:4.1f} val HR@10={hr(vb, lam):.4f}",
                  flush=True)
        del tr, va, te, vocab, M, vb


if __name__ == "__main__":
    main()

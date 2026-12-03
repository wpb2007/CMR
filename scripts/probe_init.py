"""Diagnostic: is the plain-transformer baseline handicapped by the
N(0,1) embedding init inherited from the CMR codebase?

Trains SASRec twice on books for a few epochs (0.02 init vs default) and
prints val HR@10.  Read-only diagnostic; the real protocol is unchanged.
"""
from __future__ import annotations
import argparse, time
import numpy as np
import torch
import torch.nn as nn

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.baselines import SASRec
from scripts.focused_run import DEV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="amazon_books")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--init", type=float, default=0.02)
    args = ap.parse_args()
    dom = args.domain
    B, R = (256, 10) if dom == "amazon_books" else (512, 10)
    train, val, test, vocab = load_all(
        DataConfig(domain=dom, recent_len=R, bank_max=B), seed=0)
    torch.manual_seed(0); np.random.seed(0)
    m = SASRec(vocab).to(DEV)
    with torch.no_grad():
        m.embedding.weight.normal_(0, args.init)
        m.embedding.weight[0].zero_()
    opt = torch.optim.Adam(m.parameters(), lr=5e-4)
    print(f"{dom} SASRec init_std={args.init}", flush=True)
    best = 0.0
    for ep in range(1, args.epochs + 1):
        m.train()
        rng = np.random.default_rng(ep)
        idx = list(range(len(train))); rng.shuffle(idx)
        t0 = time.time()
        for i in range(0, len(idx), 1024):
            b = [train[j] for j in idx[i:i + 1024]]
            ctx = torch.stack([s.context for s in b]).to(DEV)
            tgt = torch.tensor([s.target for s in b], dtype=torch.long).to(DEV)
            opt.zero_grad()
            m.next_item_loss(ctx, None, None, tgt).backward()
            opt.step()
        v = multi_k_metrics(m, val, DEV, ks=(10,), batch_size=512)["hr@10"]
        best = max(best, v)
        print(f"  ep{ep} val={v:.4f} best={best:.4f} ({time.time()-t0:.0f}s)",
              flush=True)


if __name__ == "__main__":
    main()

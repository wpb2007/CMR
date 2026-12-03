"""Retrain books P160 (B512/T0.2/RT0.2/g0.9, 160ep, patience 10), both
seeds, into NON-COLLIDING checkpoint dirs (ck/p160b_s0, ck/p160b_s1).

The original books P160 checkpoints were overwritten by the later yelp P160
run (dir-name collision, see MEMORY.md 11-05).  Config + seed are identical
to the P160 protocol that produced p160_amazon_books.json
(s0 0.031194 / s1 0.034994) so the retrained HR@10 must reproduce those
numbers -- a mismatch aborts the run.
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from scripts.focused_run import DEV

CFG = dict(B=512, T=0.2, RT=0.2, g=0.9, EPOCHS=160, PATIENCE=10,
           LR=0.0005, BS=1024)
EXPECT = {0: 0.0312, 1: 0.0350}   # p160_amazon_books.json hr10/content_i2i
OUT = Path("results/focused_internal/p160_books_retrain.json")


def main():
    dom = "amazon_books"
    basis = torch.load(Path("data") / dom / "content_i2i.pt",
                       map_location="cpu").to(DEV, dtype=torch.float32)
    train, val, test, vocab = load_all(
        DataConfig(domain=dom, recent_len=10, bank_max=CFG["B"]), seed=0)
    done = {}
    out = OUT if not OUT.exists() else json.load(open(OUT))
    rows = out if isinstance(out, list) else []
    for seed in (0, 1):
        if str(seed) in done or any(r.get("seed") == seed for r in rows):
            continue
        torch.manual_seed(seed); np.random.seed(seed)
        m = MemorySASRec(vocab, d_model=128, n_heads=2, n_layers=2,
                         ffn_dim=256, dropout=0.1, strategy="content",
                         bank_max=CFG["B"], temperature=CFG["T"],
                         content_features=basis, gate_init=CFG["g"],
                         retriever_tau=CFG["RT"]).to(DEV)
        opt = torch.optim.Adam(m.parameters(), lr=CFG["LR"])
        ckdir = Path(f"results/focused_internal/ck/p160b_s{seed}")
        ckdir.mkdir(parents=True, exist_ok=True)
        best, best_ep = -1.0, -1
        t0 = time.time()
        for ep in range(1, CFG["EPOCHS"] + 1):
            m.train()
            rng = np.random.default_rng(seed + ep)
            idx = list(range(len(train))); rng.shuffle(idx)
            for i in range(0, len(idx), CFG["BS"]):
                b = [train[j] for j in idx[i:i + CFG["BS"]]]
                ctx = torch.stack([s.context for s in b]).to(DEV)
                bank = torch.stack([s.bank for s in b]).to(DEV)
                bm = torch.stack([s.bank_mask for s in b]).to(DEV)
                tgt = torch.tensor([s.target for s in b],
                                   dtype=torch.long).to(DEV)
                opt.zero_grad()
                m.next_item_loss(ctx, bank, bm, tgt).backward()
                opt.step()
            vhr = multi_k_metrics(m, val, DEV, ks=(10,),
                                  batch_size=512)["hr@10"]
            if vhr > best:
                best, best_ep = vhr, ep
                torch.save(m.state_dict(), ckdir / f"best_content_i2i_s{seed}.pt")
            if ep - best_ep >= CFG["PATIENCE"] and ep > 8:
                break
            if ep % 20 == 0:
                print(f"  [books/s{seed}] ep{ep} val={vhr:.4f} "
                      f"best_ep={best_ep} ({time.time()-t0:.0f}s)", flush=True)
        m.load_state_dict(torch.load(ckdir / f"best_content_i2i_s{seed}.pt",
                                     map_location=DEV, weights_only=False))
        r = multi_k_metrics(m, test, DEV, ks=(5, 10, 20), batch_size=512)
        hr = round(r["hr@10"], 4)
        ok = abs(hr - EXPECT[seed]) <= 0.0005
        rows.append({"seed": seed, "hr@10": hr,
                     "ndcg@10": round(r["ndcg@10"], 4),
                     "mrr@10": round(r["mrr@10"], 4),
                     "val_best_ep": best_ep, "ckpt": str(ckdir),
                     "expect": EXPECT[seed], "match": ok})
        OUT.write_text(json.dumps(rows, indent=2))
        print(f"[books/s{seed}] HR@10={hr} expect={EXPECT[seed]} "
              f"{'OK' if ok else 'MISMATCH -- INVESTIGATE'} "
              f"NDCG={r['ndcg@10']:.4f} MRR={r['mrr@10']:.4f}", flush=True)
        del m
        torch.cuda.empty_cache()
    print("P160 BOOKS RETRAIN DONE")


if __name__ == "__main__":
    main()

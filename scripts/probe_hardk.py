"""Hard top-k memory retrieval: does CONTENT SELECTION finally matter?

Books, R=2, T=0.15, B=256, standard init.  Arms:
  i2i_k{k}   content basis, hard top-k, uniform weight inside the selection
  rand_k{k}  random basis, same selection size (content signal destroyed)
  none       no memory term (reference)
If i2i > rand and i2i > none, content-based selection is real; otherwise
the module's selection component is not identifiable on this data.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model_v2 import MemorySASRecV3
from mlmemory.content import random_content_basis
from scripts.focused_run import DEV

ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True)          # i2i_k3 / rand_k3 / none
ap.add_argument("--T", type=float, default=0.15)
ap.add_argument("--B", type=int, default=256)
ap.add_argument("--R", type=int, default=2)
ap.add_argument("--epochs", type=int, default=160)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--init", type=float, default=0.02)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
dom = "amazon_books"
kind, _, kk = a.arm.partition("_k")
k = int(kk) if kk else 0
strategy = "none" if a.arm == "none" else "content"
torch.manual_seed(a.seed); np.random.seed(a.seed)
train, val, test, vocab = load_all(
    DataConfig(domain=dom, recent_len=a.R, bank_max=a.B), seed=0)
basis = torch.load(Path("data") / dom / "content_i2i.pt",
                   map_location="cpu").to(DEV, dtype=torch.float32)
feat = basis if kind == "i2i" else random_content_basis(
    vocab, c_dim=basis.shape[-1], seed=0).to(DEV, dtype=torch.float32)
m = MemorySASRecV3(vocab, strategy=strategy, bank_max=a.B, temperature=a.T,
                   content_features=feat, gate_init=0.9, retriever_tau=0.2,
                   hard_k=k).to(DEV)
with torch.no_grad():
    m.embedding.weight.normal_(0, a.init); m.embedding.weight[0].zero_()
opt = torch.optim.Adam(m.parameters(), lr=5e-4)
print(f"[{a.arm}] R={a.R} T={a.T} hard_k={k} strategy={strategy}", flush=True)
best, best_ep = -1.0, -1
t0 = time.time()
for ep in range(1, a.epochs + 1):
    m.train(); rng = np.random.default_rng(a.seed + ep)
    idx = list(range(len(train))); rng.shuffle(idx)
    for i in range(0, len(idx), 1024):
        b = [train[j] for j in idx[i:i + 1024]]
        ctx = torch.stack([s.context for s in b]).to(DEV)
        bank = torch.stack([s.bank for s in b]).to(DEV)
        bm = torch.stack([s.bank_mask for s in b]).to(DEV)
        tgt = torch.tensor([s.target for s in b], dtype=torch.long).to(DEV)
        opt.zero_grad(); m.next_item_loss(ctx, bank, bm, tgt).backward(); opt.step()
    vhr = multi_k_metrics(m, val, DEV, ks=(10,), batch_size=512)["hr@10"]
    if vhr > best:
        best, best_ep = vhr, ep
        torch.save(m.state_dict(), f"results/focused_internal/ck/hardk_{a.arm}_s{a.seed}.pt")
    if ep - best_ep >= a.patience and ep > 8:
        break
m.load_state_dict(torch.load(f"results/focused_internal/ck/hardk_{a.arm}_s{a.seed}.pt",
                             map_location=DEV, weights_only=False))
r = multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512)
rec = {"arm": a.arm, "k": k, "R": a.R, "T": a.T, "B": a.B, "seed": a.seed,
       "val_best_ep": best_ep, "hr@10": round(r["hr@10"], 4),
       "ndcg@10": round(r["ndcg@10"], 4), "mrr@10": round(r["mrr@10"], 4),
       "secs": round(time.time() - t0)}
out = Path("results/focused_internal/probe_hardk.json")
rows = json.load(open(out)) if out.exists() else []
rows = [x for x in rows if x["arm"] != a.arm] + [rec]
out.write_text(json.dumps(rows, indent=2))
print(f"[{a.arm}] HR@10={rec['hr@10']:.4f} NDCG@10={rec['ndcg@10']:.4f} "
      f"MRR@10={rec['mrr@10']:.4f} (ep {best_ep}, {rec['secs']}s)")

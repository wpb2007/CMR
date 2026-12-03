"""Probe CMR v2 (content-space memory scoring) under the standard init.

Two arms, identical architecture and seed, only the memory term toggled:
    content : score = (h.e + g*alpha*(m_c.c)) / T
    none    : score = h.e / T          (memory ablated)
Books, H geometry (B256/R10/2-layer/d0.1), 160cm 40 epochs, N(0,0.02) init.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model_v2 import MemorySASRecV2
from scripts.focused_run import DEV

ap = argparse.ArgumentParser()
ap.add_argument("--strategy", default="content", choices=["content", "none"])
ap.add_argument("--T", type=float, default=0.3)
ap.add_argument("--g", type=float, default=0.9)
ap.add_argument("--alpha", type=float, default=1.0)
ap.add_argument("--B", type=int, default=256)
ap.add_argument("--R", type=int, default=10)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--init", type=float, default=0.02)
ap.add_argument("--tag", required=True)
a = ap.parse_args()
dom = "amazon_books"
torch.manual_seed(0); np.random.seed(0)
basis = torch.load(Path("data")/dom/"content_i2i.pt", map_location="cpu").to(DEV, dtype=torch.float32)
train, val, test, vocab = load_all(DataConfig(domain=dom, recent_len=a.R, bank_max=a.B), seed=0)
m = MemorySASRecV2(vocab, strategy=a.strategy, bank_max=a.B, temperature=a.T,
                   content_features=basis, gate_init=a.g, retriever_tau=0.2,
                   mem_alpha=a.alpha).to(DEV)
with torch.no_grad():
    m.embedding.weight.normal_(0, a.init); m.embedding.weight[0].zero_()
opt = torch.optim.Adam(m.parameters(), lr=5e-4)
print(f"[{a.tag}] v2 strategy={a.strategy} T={a.T} g={a.g} alpha={a.alpha} "
      f"init={a.init}", flush=True)
best=0.0; best_ep=0
for ep in range(1, a.epochs+1):
    m.train(); rng=np.random.default_rng(ep); idx=list(range(len(train))); rng.shuffle(idx); t0=time.time()
    for i in range(0, len(idx), 1024):
        b=[train[j] for j in idx[i:i+1024]]
        ctx=torch.stack([s.context for s in b]).to(DEV); bank=torch.stack([s.bank for s in b]).to(DEV)
        bm=torch.stack([s.bank_mask for s in b]).to(DEV); tgt=torch.tensor([s.target for s in b],dtype=torch.long).to(DEV)
        opt.zero_grad(); m.next_item_loss(ctx,bank,bm,tgt).backward(); opt.step()
    v=multi_k_metrics(m,val,DEV,ks=(10,),batch_size=512)["hr@10"]
    if v>best: best, best_ep = v, ep
    if ep % 5 == 0:
        extra = ""
        if a.strategy == "content":
            extra = (f" g={torch.sigmoid(m.mem_gate).item():.2f}"
                     f" alpha={m.log_alpha.exp().item():.2f}")
        print(f"  ep{ep} val={v:.4f} best={best:.4f}@{best_ep}{extra} "
              f"({time.time()-t0:.0f}s)", flush=True)
out = Path("results/focused_internal/probe_v2.json")
rows = json.load(open(out)) if out.exists() else []
rows = [r for r in rows if r["tag"] != a.tag] + [{
    "tag": a.tag, "strategy": a.strategy, "T": a.T, "g": a.g,
    "alpha_init": a.alpha, "init": a.init, "epochs": a.epochs,
    "val_best": round(best,4), "val_best_ep": best_ep}]
out.write_text(json.dumps(rows, indent=2))
print(f"[{a.tag}] BEST val={best:.4f} @ep{best_ep}")

"""Diagnostic: CMR (content-i2i) trained with the standard 0.02 embedding
init instead of the codebase default N(0,1).  Books H base, 40 epochs."""
from __future__ import annotations
import argparse, time
from pathlib import Path
import numpy as np
import torch
from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from scripts.focused_run import DEV

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--init", type=float, default=0.02)
a = ap.parse_args()
dom = "amazon_books"
torch.manual_seed(0); np.random.seed(0)
basis = torch.load(Path("data")/dom/"content_i2i.pt", map_location="cpu").to(DEV, dtype=torch.float32)
train, val, test, vocab = load_all(DataConfig(domain=dom, recent_len=10, bank_max=256), seed=0)
m = MemorySASRec(vocab, d_model=128, n_heads=2, n_layers=2, ffn_dim=256,
                 dropout=0.1, strategy="content", bank_max=256, temperature=0.3,
                 content_features=basis, gate_init=0.9, retriever_tau=0.2).to(DEV)
with torch.no_grad():
    m.embedding.weight.normal_(0, a.init); m.embedding.weight[0].zero_()
opt = torch.optim.Adam(m.parameters(), lr=5e-4)
print(f"CMR i2i books init_std={a.init}", flush=True)
best=0.0
for ep in range(1, a.epochs+1):
    m.train(); rng=np.random.default_rng(ep); idx=list(range(len(train))); rng.shuffle(idx); t0=time.time()
    for i in range(0, len(idx), 1024):
        b=[train[j] for j in idx[i:i+1024]]
        ctx=torch.stack([s.context for s in b]).to(DEV); bank=torch.stack([s.bank for s in b]).to(DEV)
        bm=torch.stack([s.bank_mask for s in b]).to(DEV); tgt=torch.tensor([s.target for s in b],dtype=torch.long).to(DEV)
        opt.zero_grad(); m.next_item_loss(ctx,bank,bm,tgt).backward(); opt.step()
    v=multi_k_metrics(m,val,DEV,ks=(10,),batch_size=512)["hr@10"]; best=max(best,v)
    print(f"  ep{ep} val={v:.4f} best={best:.4f} ({time.time()-t0:.0f}s)", flush=True)

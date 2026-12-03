"""Probe CMR v3 (selective retrieval, scoring in ID space) at R=3."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model_v2 import MemorySASRecV3
from scripts.focused_run import DEV

ap = argparse.ArgumentParser()
ap.add_argument("--strategy", default="content", choices=["content","none"])
ap.add_argument("--T", type=float, default=0.3)
ap.add_argument("--g", type=float, default=0.9)
ap.add_argument("--R", type=int, default=3)
ap.add_argument("--B", type=int, default=256)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--init", type=float, default=0.02)
ap.add_argument("--uniform_w", action="store_true")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--tag", required=True)
a=ap.parse_args()
dom="amazon_books"
torch.manual_seed(a.seed); np.random.seed(a.seed)
basis=torch.load(Path("data")/dom/"content_i2i.pt", map_location="cpu").to(DEV,dtype=torch.float32)
train,val,test,vocab=load_all(DataConfig(domain=dom,recent_len=a.R,bank_max=a.B),seed=0)
m=MemorySASRecV3(vocab,strategy=a.strategy,bank_max=a.B,temperature=a.T,
                 content_features=basis,gate_init=a.g,retriever_tau=0.2,
                 uniform_w=a.uniform_w).to(DEV)
with torch.no_grad():
    m.embedding.weight.normal_(0,a.init); m.embedding.weight[0].zero_()
opt=torch.optim.Adam(m.parameters(),lr=5e-4)
print(f"[{a.tag}] v3 strategy={a.strategy} T={a.T} g={a.g} R={a.R} "
      f"uniform_w={a.uniform_w} init={a.init}",flush=True)
best=0.0; best_ep=0
for ep in range(1,a.epochs+1):
    m.train(); rng=np.random.default_rng(a.seed+ep); idx=list(range(len(train))); rng.shuffle(idx); t0=time.time()
    for i in range(0,len(idx),1024):
        b=[train[j] for j in idx[i:i+1024]]
        ctx=torch.stack([s.context for s in b]).to(DEV); bank=torch.stack([s.bank for s in b]).to(DEV)
        bm=torch.stack([s.bank_mask for s in b]).to(DEV); tgt=torch.tensor([s.target for s in b],dtype=torch.long).to(DEV)
        opt.zero_grad(); m.next_item_loss(ctx,bank,bm,tgt).backward(); opt.step()
    v=multi_k_metrics(m,val,DEV,ks=(10,),batch_size=512)["hr@10"]
    if v>best: best,best_ep=v,ep
    if ep%5==0:
        extra=f" g={torch.sigmoid(m.mem_gate).item():.2f}" if a.strategy=="content" else ""
        print(f"  ep{ep} val={v:.4f} best={best:.4f}@{best_ep}{extra} ({time.time()-t0:.0f}s)",flush=True)
out=Path("results/focused_internal/probe_v3.json")
rows=json.load(open(out)) if out.exists() else []
rows=[r for r in rows if r["tag"]!=a.tag]+[{"tag":a.tag,"strategy":a.strategy,"T":a.T,"g":a.g,
      "R":a.R,"seed":a.seed,"uniform_w":a.uniform_w,"init":a.init,"epochs":a.epochs,
      "val_best":round(best,4),"val_best_ep":best_ep}]
out.write_text(json.dumps(rows,indent=2))
print(f"[{a.tag}] BEST val={best:.4f} @ep{best_ep}")

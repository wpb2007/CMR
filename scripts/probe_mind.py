"""Decision probe: is content-selective retrieval identifiable on NEWS (MIND)?

News = MIND-small, content basis = frozen LLM2Vec (data/mind/content.pt),
the one domain where the real basis is expected to beat a random basis
(prior: real 0.0019 vs random 0.0010, +90%).  40-ep, standard init, 3 arms:
  full   content (LLM2Vec) selective retrieval + gate
  crand  random basis, same selection size (content signal destroyed)
  none   no memory term
If full > crand > none, the news domain is iron-rule-clean -> move the
parameter + ablation experiments there.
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
ap.add_argument("--arm", required=True, choices=["full", "crand", "none"])
ap.add_argument("--T", type=float, default=0.15)
ap.add_argument("--B", type=int, default=256)
ap.add_argument("--R", type=int, default=2)
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--init", type=float, default=0.02)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
dom = "mind"
torch.manual_seed(a.seed); np.random.seed(a.seed)
train, val, test, vocab = load_all(
    DataConfig(domain=dom, recent_len=a.R, bank_max=a.B), seed=0)
basis = torch.load(Path("data") / dom / "content.pt",
                   map_location="cpu").to(DEV, dtype=torch.float32)
strategy = "none" if a.arm == "none" else "content"
feat = basis if a.arm != "crand" else random_content_basis(
    vocab, c_dim=basis.shape[-1], seed=0).to(DEV, dtype=torch.float32)
m = MemorySASRecV3(vocab, strategy=strategy, bank_max=a.B, temperature=a.T,
                   content_features=feat, gate_init=0.9, retriever_tau=0.2,
                   n_layers=2, dropout=0.1).to(DEV)
with torch.no_grad():
    m.embedding.weight.normal_(0, a.init); m.embedding.weight[0].zero_()
opt = torch.optim.Adam(m.parameters(), lr=0.0005)
print(f"[{a.arm}] R={a.R} T={a.T} B={a.B} strategy={strategy} "
      f"feat={'LLM2Vec' if a.arm=='full' else ('random' if a.arm=='crand' else 'none')}",
      flush=True)
best, best_ep = -1.0, -1
t0 = time.time()
for ep in range(1, a.epochs + 1):
    m.train(); rng = np.random.default_rng(a.seed + ep)
    idx = list(range(len(train))); rng.shuffle(idx)
    for i in range(0, len(idx), 256):
        b = [train[j] for j in idx[i:i + 256]]
        ctx = torch.stack([s.context for s in b]).to(DEV)
        bank = torch.stack([s.bank for s in b]).to(DEV)
        bm = torch.stack([s.bank_mask for s in b]).to(DEV)
        tgt = torch.tensor([s.target for s in b], dtype=torch.long).to(DEV)
        opt.zero_grad(); m.next_item_loss(ctx, bank, bm, tgt).backward(); opt.step()
    vhr = multi_k_metrics(m, val, DEV, ks=(10,), batch_size=512)["hr@10"]
    if vhr > best:
        best, best_ep = vhr, ep
    if ep % 10 == 0:
        print(f"  ep{ep} val={vhr:.4f} best={best:.4f}@{best_ep} "
              f"({time.time()-t0:.0f}s)", flush=True)
r = multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512)
rec = {"arm": a.arm, "R": a.R, "T": a.T, "B": a.B, "seed": a.seed,
       "val_best_ep": best_ep, "hr@10": round(r["hr@10"], 4),
       "ndcg@10": round(r["ndcg@10"], 4), "mrr@10": round(r["mrr@10"], 4)}
out = Path("results/focused_internal/probe_mind.json")
rows = json.load(open(out)) if out.exists() else []
rows = [x for x in rows if x["arm"] != a.arm] + [rec]
out.write_text(json.dumps(rows, indent=2))
print(f"[{a.arm}] HR@10={rec['hr@10']:.4f} NDCG@10={rec['ndcg@10']:.4f} "
      f"MRR@10={rec['mrr@10']:.4f} (val ep {best_ep})")

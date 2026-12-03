"""Quick 10-epoch directional check: does content_i2i beat content_rand and
the uniform control early in training?  Run before committing to full 40-ep
grids."""
from __future__ import annotations
import numpy as np, torch, time
from mlmemory.data import DataConfig, load_all, domain_vocab
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from mlmemory.content import random_content_basis

DEV = "cuda"
JOBS = [
    ("ml-1m",  dict(recent_len=10, bank_max=512, lr=0.002, temperature=0.1, bs=512)),
    ("yelp18", dict(recent_len=10, bank_max=512, lr=0.0005, temperature=0.2, bs=1024)),
]


def run(dom, g, variant, content, strat, seed=0, epochs=10):
    cfg = DataConfig(domain=dom, recent_len=g["recent_len"], bank_max=g["bank_max"])
    train, val, test, vocab = load_all(cfg, seed=seed)
    torch.manual_seed(seed); np.random.seed(seed)
    m = MemorySASRec(vocab, strategy=strat, bank_max=g["bank_max"],
                     temperature=g["temperature"],
                     content_features=content).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=g["lr"])
    best, bm = -1.0, None
    for ep in range(1, epochs + 1):
        m.train()
        rng = np.random.default_rng(ep)
        idx = list(range(len(train))); rng.shuffle(idx)
        for i in range(0, len(idx), g["bs"]):
            b = [train[j] for j in idx[i:i + g["bs"]]]
            ctx = torch.stack([s.context for s in b]).to(DEV)
            bank = torch.stack([s.bank for s in b]).to(DEV)
            bm_ = torch.stack([s.bank_mask for s in b]).to(DEV)
            tgt = torch.tensor([s.target for s in b], dtype=torch.long).to(DEV)
            opt.zero_grad()
            loss = m.next_item_loss(ctx, bank, bm_, tgt)
            loss.backward(); opt.step()
        vhr = multi_k_metrics(m, val, DEV, ks=(10,), batch_size=512)["hr@10"]
        if vhr > best:
            best, bm = vhr, {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(bm, strict=False)
    t10 = multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512)["hr@10"]
    gate = float(m.mem_gate.sigmoid().item()) if getattr(m, "mem_gate", None) is not None else 0.0
    return t10, best, gate


for dom, g in JOBS:
    print(f"\n=== {dom} (10-epoch quick check) ===")
    ci2i = torch.load(f"data/{dom}/content_i2i.pt").to(DEV)
    crand = random_content_basis(domain_vocab(dom), c_dim=128, seed=0).to(DEV)
    for variant, content, strat in [
        ("none", None, "none"),
        ("random", None, "random"),
        ("content_rand", crand, "content"),
        ("content_i2i", ci2i, "content"),
    ]:
        t10, best, gate = run(dom, g, variant, content, strat)
        print(f"  {variant:13s} test HR@10={t10:.4f}  val_best={best:.4f}  gate={gate:.2f}")

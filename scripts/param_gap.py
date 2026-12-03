"""Fill the parameter grid gaps (40ep s0, i2i basis, G73 unless noted):
  books/yelp : B=256 (bank capacity grid 64/128/256/512)
  yelp18     : G9 (gate_init=1.3 -> g0=0.79, gate-init grid 0.5/0.73/0.79)
  yelp18     : 80ep (epoch grid 40/80/160; P160=160ep already exists)
Output: results/focused_internal/param_gap.json
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from scripts.focused_run import GEO, DEV

def build(vocab, g, ci2i, bank_max, gate_init, temp):
    return MemorySASRec(vocab, d_model=128, n_heads=2, n_layers=2, ffn_dim=256,
        dropout=0.1, strategy="content", bank_max=bank_max, temperature=temp,
        content_features=ci2i, gate_init=gate_init,
        retriever_tau=temp).to(DEV)

def train_eval(tag, dom, g, bank_max, ci2i, train, val, test, vocab, seed=0,
               epochs=40, gate_init=0.9, temp=None, patience=5):
    temp = g["temperature"] if temp is None else temp
    torch.manual_seed(seed); np.random.seed(seed)
    m = build(vocab, g, ci2i, bank_max, gate_init, temp)
    opt = torch.optim.Adam(m.parameters(), lr=g["lr"])
    ckdir = Path(f"results/focused_internal/ck/paramgap_{dom}_{tag}"); ckdir.mkdir(parents=True, exist_ok=True)
    best, best_ep = -1.0, -1
    for ep in range(1, epochs+1):
        m.train(); rng = np.random.default_rng(seed+ep)
        idx = list(range(len(train))); rng.shuffle(idx)
        for i in range(0, len(idx), g["batch_size"]):
            b = [train[j] for j in idx[i:i+g["batch_size"]]]
            ctx = torch.stack([s.context for s in b]).to(DEV)
            bank = torch.stack([s.bank for s in b]).to(DEV)
            bm = torch.stack([s.bank_mask for s in b]).to(DEV)
            tgt = torch.tensor([s.target for s in b], dtype=torch.long).to(DEV)
            opt.zero_grad(); m.next_item_loss(ctx, bank, bm, tgt).backward(); opt.step()
        vhr = multi_k_metrics(m, val, DEV, ks=(10,), batch_size=512)["hr@10"]
        if vhr > best:
            best, best_ep = vhr, ep
            torch.save(m.state_dict(), ckdir/"best.pt")
        if ep - best_ep >= patience and ep > 8:
            break
    m.load_state_dict(torch.load(ckdir/"best.pt", map_location=DEV, weights_only=False))
    hr = multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512)["hr@10"]
    print(f"  [{dom}/{tag}] HR@10={hr:.4f} (bep={best_ep}) {time.strftime('%H:%M:%S')}", flush=True)
    return {"tag": tag, "domain": dom, "bank_max": bank_max, "gate_init": gate_init,
            "temperature": temp, "epochs": epochs, "seed": seed, "test_hr10": hr,
            "val_best_ep": best_ep}

def main():
    out = Path("results/focused_internal"); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for dom in ["amazon_books", "yelp18"]:
        g = dict(GEO[dom])
        train, val, test, vocab = load_all(DataConfig(domain=dom,
            recent_len=g["recent_len"], bank_max=g["bank_max"]), seed=0)
        ci2i = torch.load(Path("data")/dom/"content_i2i.pt").to(DEV, dtype=torch.float32)
        print(f"\n##### {dom}", flush=True)
        rows.append(train_eval("B256", dom, g, 256, ci2i, train, val, test, vocab))
        if dom == "yelp18":
            rows.append(train_eval("G9", dom, g, g["bank_max"], ci2i, train, val, test, vocab,
                                   gate_init=1.3))
            rows.append(train_eval("E80", dom, g, g["bank_max"], ci2i, train, val, test, vocab,
                                   epochs=80, patience=10))
    (out/"param_gap.json").write_text(json.dumps(rows, indent=2))
    print("\nPARAM GAP DONE")

if __name__ == "__main__":
    main()

"""Module ablation (advisor's iron rule: removing any of our own modules
must LOWER performance).  Per domain, train the FULL model and each
ablated variant on the same seed / same config, compare i2i HR@10.

Ablations (all on content_i2i, G73 gate unless stated):
  full        learnable gate g, mem_proj on, learnable tau   (CMR-full)
  gate_f05    gate PINNED at 0.5 (no learned trust)
  mm1         gate PINNED at 1.0  (original code: hard full-weight injection)
  no_proj     use_mem_proj=False (raw weighted sum, no learned memory proj)
  fix_tau     fixed_temperature=True (retrieval tau frozen at init)
  crand       same model, content basis swapped to random degraded basis
Extra param-grid points (books/yelp, 40ep): temperature T in {0.1, 0.3}

Output: results/focused_internal/ablation_<dom>.json
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from mlmemory.content import random_content_basis
from scripts.focused_run import GEO, DEV

ABL = {
    "full":    dict(gate_frozen=False, gate_init=0.9, use_mem_proj=True,
                    fixed_temperature=False, crand=False),
    "gate_f05": dict(gate_frozen=True,  gate_init=0.0, use_mem_proj=True,
                     fixed_temperature=False, crand=False),
    "mm1":     dict(gate_frozen=True,  gate_init=10.0, use_mem_proj=True,
                    fixed_temperature=False, crand=False),
    "no_proj": dict(gate_frozen=False, gate_init=0.9, use_mem_proj=False,
                    fixed_temperature=False, crand=False),
    "fix_tau": dict(gate_frozen=False, gate_init=0.9, use_mem_proj=True,
                    fixed_temperature=True, crand=False),
    "crand":   dict(gate_frozen=False, gate_init=0.9, use_mem_proj=True,
                    fixed_temperature=False, crand=True),
}


def build(vocab, g, a, ci2i, crand, temp=None):
    basis = crand if a["crand"] else ci2i
    return MemorySASRec(
        vocab, d_model=128, n_heads=2, n_layers=2, ffn_dim=256,
        dropout=0.1, strategy="content", bank_max=g["bank_max"],
        temperature=temp if temp is not None else g["temperature"],
        content_features=basis, gate_init=a["gate_init"],
        gate_frozen=a["gate_frozen"], use_mem_proj=a["use_mem_proj"],
        fixed_temperature=a["fixed_temperature"],
        retriever_tau=g["temperature"]).to(DEV)


def train_one(dom, tag, a, g, train, val, vocab, ci2i, crand, seed,
              epochs, temp=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = build(vocab, g, a, ci2i, crand, temp)
    opt = torch.optim.Adam(m.parameters(), lr=g["lr"])
    ckdir = Path(f"results/focused_internal/ck/ablate_{dom}_{tag}_s{seed}")
    ckdir.mkdir(parents=True, exist_ok=True)
    best, best_ep = -1.0, -1
    for epoch in range(1, epochs + 1):
        m.train()
        rng = np.random.default_rng(seed + epoch)
        idx = list(range(len(train)))
        rng.shuffle(idx)
        for i in range(0, len(idx), g["batch_size"]):
            b = [train[j] for j in idx[i:i + g["batch_size"]]]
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
            best, best_ep = vhr, epoch
            torch.save(m.state_dict(), ckdir / "best.pt")
        if epoch - best_ep >= 5 and epoch > 8:
            break
    m.load_state_dict(torch.load(ckdir / "best.pt", map_location=DEV,
                                 weights_only=False))
    gate = float(m.mem_gate.sigmoid().item()) \
        if getattr(m, "mem_gate", None) is not None else 0.0
    return m, gate, best_ep


def main():
    out = Path("results/focused_internal")
    out.mkdir(parents=True, exist_ok=True)
    for dom in ["amazon_books", "yelp18"]:
        g = dict(GEO[dom])
        train, val, test, vocab = load_all(DataConfig(
            domain=dom, recent_len=g["recent_len"], bank_max=g["bank_max"]),
            seed=0)
        ci2i = torch.load(Path("data") / dom / "content_i2i.pt",
                          map_location="cpu").to(DEV, dtype=torch.float32)
        crand = random_content_basis(vocab, c_dim=128,
                                     seed=0).to(DEV, dtype=torch.float32)
        print(f"\n##### ABLATION {dom} 40ep s0", flush=True)
        rows = {}
        t0 = time.time()
        for tag, a in ABL.items():
            m, gate, bep = train_one(dom, tag, a, g, train, val, vocab,
                                     ci2i, crand, seed=0, epochs=g["epochs"])
            hr = multi_k_metrics(m, test, DEV, ks=(10,),
                                 batch_size=512)["hr@10"]
            rows[tag] = {"hr10_i2i": hr, "gate": gate, "best_ep": bep}
            print(f"  {tag:8s} i2i HR@10={hr:.4f} gate={gate:.3f} "
                  f"bep={bep} ({time.time()-t0:.0f}s cum)", flush=True)
            del m
        # temperature grid points (param table gap)
        for tv in [0.1, 0.3]:
            tag = f"T{tv}"
            a = dict(ABL["full"], gate_frozen=False)
            m, gate, bep = train_one(dom, tag, a, g, train, val, vocab,
                                     ci2i, crand, seed=0,
                                     epochs=g["epochs"], temp=tv)
            hr = multi_k_metrics(m, test, DEV, ks=(10,),
                                 batch_size=512)["hr@10"]
            rows[tag] = {"hr10_i2i": hr, "gate": gate, "best_ep": bep,
                          "temperature": tv}
            print(f"  {tag:8s} i2i HR@10={hr:.4f} (T={tv})", flush=True)
            del m
        full = rows["full"]["hr10_i2i"]
        print(f"  -- {dom}: CMR-full={full:.4f}; "
              + "  ".join(f"{k}:{v['hr10_i2i']:.4f}{'OK' if v['hr10_i2i'] <= full else '!!RISE'}"
                          for k, v in rows.items() if k != "full"))
        (out / f"ablation_{dom}.json").write_text(json.dumps(
            rows, indent=2, default=float))
    print("\nABLATION DONE")


if __name__ == "__main__":
    main()

"""B/C axis supplementary experiments (2026-10-30 TODO: 补 B/C 轴各档).

B axis: memory-bank capacity B in {64, 128, 512}   (R=10, G73 gate_init=0.9, 40ep, s0)
C axis: context window R in {20, 50}              (B=512, G73, 40ep, s0)
Domains: amazon_books, yelp18  (content_i2i variant; the paper's real mechanism).
Mind B/C already exists in 原始数据/results/ablation/mind/ (sim 20ep) -> audit sheet only.

Output: results/focused_internal/axis_<dom>_B.json / axis_<dom>_C.json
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

def build(vocab, bank_max, g, ci2i, temp=None):
    return MemorySASRec(
        vocab, d_model=128, n_heads=2, n_layers=2, ffn_dim=256,
        dropout=0.1, strategy="content", bank_max=bank_max,
        temperature=temp if temp is not None else g["temperature"],
        content_features=ci2i, gate_init=0.9,
        retriever_tau=g["temperature"]).to(DEV)

def run_one(tag, domain, bank_max, recent_len, g, train_users_seeded, ci2i,
            test, vocab, seed=0, epochs=40):
    cfg = DataConfig(domain=domain, recent_len=recent_len, bank_max=bank_max)
    train, val, _, _ = load_all(cfg, seed=0)
    del train_users_seeded
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = build(vocab, bank_max, g, ci2i)
    opt = torch.optim.Adam(m.parameters(), lr=g["lr"])
    ckdir = Path(f"results/focused_internal/ck/axis_{domain}_{tag}")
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
            tgt = torch.tensor([s.target for s in b], dtype=torch.long).to(DEV)
            opt.zero_grad()
            m.next_item_loss(ctx, bank, bm, tgt).backward()
            opt.step()
        vhr = multi_k_metrics(m, val, DEV, ks=(10,), batch_size=512)["hr@10"]
        if vhr > best:
            best, best_ep = vhr, epoch
            torch.save(m.state_dict(), ckdir / "best.pt")
        if epoch - best_ep >= 5 and epoch > 8:
            break
    m.load_state_dict(torch.load(ckdir / "best.pt", map_location=DEV,
                                 weights_only=False))
    arr = np.asarray(multi_k_metrics(m, test, DEV, ks=(10,),
                                     batch_size=512,
                                     return_arrays=True)["hr@10_arr"],
                     dtype=float)
    gate = float(m.mem_gate.sigmoid().item())
    out = {"tag": tag, "domain": domain, "bank_max": bank_max,
           "recent_len": recent_len, "seed": seed,
           "val_best_ep": best_ep, "test_hr10": float(arr.mean()),
           "gate": gate}
    print(f"  [{domain}/{tag}] B={bank_max} R={recent_len} "
          f"i2i HR@10={arr.mean():.4f} (val ep {best_ep}, gate {gate:.2f})",
          flush=True)
    return out

def main():
    out = Path("results/focused_internal")
    out.mkdir(parents=True, exist_ok=True)
    for dom in ["amazon_books", "yelp18"]:
        g = dict(GEO[dom])
        cfg = DataConfig(domain=dom, recent_len=g["recent_len"],
                         bank_max=g["bank_max"])
        _, _, test, vocab = load_all(cfg, seed=0)
        ci2i = torch.load(Path("data") / dom / "content_i2i.pt",
                           map_location="cpu").to(DEV, dtype=torch.float32)
        print(f"\n##### AXIS {dom} (G73 gate, 40ep, s0)", flush=True)
        brows, crows = [], []
        for tag, B, R in [("B64", 64, 10), ("B128", 128, 10),
                          ("B512", 512, 10), ("C20", 512, 20),
                          ("C50", 512, 50)]:
            t0 = time.time()
            r = run_one(tag, dom, B, R, g, None, ci2i, test, vocab)
            r["seconds"] = round(time.time() - t0)
            (brows if tag.startswith("B") else crows).append(r)
        (out / f"axis_{dom}_B.json").write_text(
            json.dumps(brows, indent=2, default=float))
        (out / f"axis_{dom}_C.json").write_text(
            json.dumps(crows, indent=2, default=float))
    print("\nAXIS DONE")

if __name__ == "__main__":
    main()

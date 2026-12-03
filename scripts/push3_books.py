"""P160 protocol, CLEAN version (push3): both seeds trained FRESH for
160 epochs, patience 10, val-HR@10 early-stop, per-sample paired tests.

    G73 (gate_init=0.9) + 160 epochs; variants content_i2i / random / none
    seeds: s0, s1 (same protocol, both from scratch -> comparable)

Output: results/focused_internal/p160_amazon_books.json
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
from scripts.focused_run import GEO, DEV

EPOCHS, PATIENCE = 160, 10
CFG = dict(n_layers=2, dropout=0.1, gate_init=0.9)
VARIANTS = ["content_i2i", "random", "none"]
STRAT = {"content_i2i": "content", "random": "random", "none": "none"}


def build(vocab, variant, g, ci2i):
    return MemorySASRec(
        vocab, d_model=128, n_heads=2, n_layers=CFG["n_layers"],
        ffn_dim=256, dropout=CFG["dropout"], strategy=STRAT[variant],
        bank_max=g["bank_max"], temperature=g["temperature"],
        content_features=ci2i if variant == "content_i2i" else None,
        gate_init=CFG["gate_init"], retriever_tau=g["temperature"]).to(DEV)


def train_model(tag, variant, seed, g, ci2i, tr, val, vocab):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = build(vocab, variant, g, ci2i)
    opt = torch.optim.Adam(m.parameters(), lr=g["lr"])
    ckdir = Path(f"results/focused_internal/ck/p160_{tag}")
    ckdir.mkdir(parents=True, exist_ok=True)
    best, best_ep = -1.0, -1
    for epoch in range(1, EPOCHS + 1):
        m.train()
        rng = np.random.default_rng(seed + epoch)
        idx = list(range(len(tr)))
        rng.shuffle(idx)
        for i in range(0, len(idx), g["batch_size"]):
            b = [tr[j] for j in idx[i:i + g["batch_size"]]]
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
            torch.save(m.state_dict(), ckdir / f"best_{variant}_s{seed}.pt")
        if epoch - best_ep >= PATIENCE and epoch > 8:
            break
        if epoch % 20 == 0:
            print(f"    [{tag}] {variant} ep{epoch} val={vhr:.4f} "
                  f"best_ep={best_ep}", flush=True)
    m.load_state_dict(torch.load(ckdir / f"best_{variant}_s{seed}.pt",
                                 map_location=DEV, weights_only=False))
    gate = float(m.mem_gate.sigmoid().item()) \
        if getattr(m, "mem_gate", None) is not None else 0.0
    return m, gate, best_ep


def hr10_arr(model, test):
    return np.asarray(multi_k_metrics(model, test, DEV, ks=(10,),
                                      batch_size=512,
                                      return_arrays=True)["hr@10_arr"],
                      dtype=float)


def paired(a, b):
    diff = b - a
    p = float(stats.ttest_rel(b, a)[1])
    nz = diff != 0
    wp = float(stats.wilcoxon(b[nz], a[nz])[1]) if int(nz.sum()) > 1 else 1.0
    return {"base": float(a.mean()), "chall": float(b.mean()), "p": p,
            "wp": wp, "win": int((diff > 0).sum()),
            "lose": int((diff < 0).sum())}


def main():
    out = Path("results/focused_internal")
    out.mkdir(parents=True, exist_ok=True)
    dom = "amazon_books"
    g = dict(GEO[dom])
    train, val, test, vocab = load_all(DataConfig(
        domain=dom, recent_len=g["recent_len"], bank_max=g["bank_max"]),
        seed=0)
    ci2i = torch.load(Path("data") / dom / "content_i2i.pt",
                      map_location="cpu").to(DEV, dtype=torch.float32)
    print(f"\n##### P160-CLEAN {dom} G73 {EPOCHS}ep patience{PATIENCE} "
          f"train={len(train)} test={len(test)}", flush=True)
    rows = {}
    for seed in [0, 1]:
        tag = f"s{seed}"
        t0 = time.time()
        models, gates, beps = {}, {}, {}
        for v in VARIANTS:
            m, gate, bep = train_model(tag, v, seed, g, ci2i, train, val, vocab)
            models[v], gates[v], beps[v] = m, gate, bep
        arr = {v: hr10_arr(models[v], test) for v in VARIANTS}
        rows[tag] = {
            "seed": seed, "gate": gates, "best_ep_val": beps,
            "hr10": {v: float(arr[v].mean()) for v in VARIANTS},
            "paired": {"i2i_vs_random": paired(arr["random"], arr["content_i2i"]),
                        "i2i_vs_none": paired(arr["none"], arr["content_i2i"]),
                        "random_vs_none": paired(arr["none"], arr["random"])},
        }
        print(f"  [{tag}] " + "  ".join(
            f"{v}={arr[v].mean():.4f}" for v in VARIANTS)
            + f"  (i2i>rnd p={rows[tag]['paired']['i2i_vs_random']['p']:.1e})"
            + f"  ({time.time()-t0:.0f}s)", flush=True)
        del models, arr
    (out / "p160_amazon_books.json").write_text(
        json.dumps(rows, indent=2, default=float))
    print("\n-- P160-CLEAN summary --")
    for k, r in rows.items():
        print(f"  {k}: i2i={r['hr10']['content_i2i']:.4f} "
              f"random={r['hr10']['random']:.4f} "
              f"none={r['hr10']['none']:.4f} "
              f"(i2i>rnd p={r['paired']['i2i_vs_random']['p']:.1e}, "
              f"i2i>none p={r['paired']['i2i_vs_none']['p']:.1e})")
    print("\nP160 DONE")


if __name__ == "__main__":
    main()

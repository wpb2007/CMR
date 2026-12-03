"""Focused optimized experiment (代码_优化版).

Per LCF domain, trains 4 variants and runs PAIRED significance:

  none           -- plain SASRec (memory off)
  random         -- UniformRetriever (whole bank, no selectivity)
  content_i2i    -- ContentRetriever over the DATA-DERIVED i2i basis  (new)
  content_rand   -- ContentRetriever over the original random basis   (control)

Geometry = tuned per-domain protocol (R=10 B=512; books/yelp lr=0.0005 T=0.2,
ml-1m lr=0.002 T=0.1; 40 ep).  Reports the learned memory gate per variant.

Goal: content_i2i > random > none (paired p<0.05), and content_i2i >
content_rand (real content signal beats a random basis).

Usage:  python -m scripts.focused_run --domains amazon_books,yelp18,ml-1m
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from mlmemory.content import random_content_basis

# per-domain tuned geometry (final protocol from MEMORY.md)
GEO = {
    "amazon_books": dict(recent_len=10, bank_max=512, epochs=40, lr=0.0005,
                         temperature=0.2, batch_size=1024),
    "yelp18":       dict(recent_len=10, bank_max=512, epochs=40, lr=0.0005,
                         temperature=0.2, batch_size=1024),
    "ml-1m":        dict(recent_len=10, bank_max=512, epochs=40, lr=0.002,
                         temperature=0.1, batch_size=512),
}
VARIANTS = ["none", "random", "content_i2i", "content_i2v", "content_rand"]
STRAT = {"none": "none", "random": "random",
         "content_i2i": "content", "content_i2v": "content",
         "content_rand": "content"}
SEEDS = [0, 1, 2]
DEV = "cuda"


def make_model(vocab, variant, g, ci2i, ci2v, crand):
    content = None
    if variant == "content_i2i":
        content = ci2i
    elif variant == "content_i2v":
        content = ci2v
    elif variant == "content_rand":
        content = crand
    return MemorySASRec(vocab, d_model=128, n_heads=2, n_layers=2, ffn_dim=256,
                        dropout=0.1, strategy=STRAT[variant],
                        bank_max=g["bank_max"], temperature=g["temperature"],
                        content_features=content).to(DEV)


def train_one(domain, variant, g, train, val, vocab, ci2i, ci2v, crand, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = make_model(vocab, variant, g, ci2i, ci2v, crand)
    opt = torch.optim.Adam(m.parameters(), lr=g["lr"])
    best, best_ep, epoch = -1.0, -1, 0
    for epoch in range(1, g["epochs"] + 1):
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
            loss = m.next_item_loss(ctx, bank, bm, tgt)
            loss.backward()
            opt.step()
        vhr = multi_k_metrics(m, val, DEV, ks=(10,), batch_size=512)["hr@10"]
        if vhr > best:
            best, best_ep = vhr, epoch
            Path("results/focused").mkdir(parents=True, exist_ok=True)
            ck = f"results/focused/ck_{domain}_{variant}_s{seed}.pt"
            torch.save(m.state_dict(), ck)
        if epoch - best_ep >= 5 and epoch > 8:
            break
    m.load_state_dict(torch.load(
        f"results/focused/ck_{domain}_{variant}_s{seed}.pt",
        map_location=DEV, weights_only=False))
    gate = float(m.mem_gate.sigmoid().item()) \
        if getattr(m, "mem_gate", None) is not None else 0.0
    return m, gate, best_ep


def hr10_arr(model, test):
    return np.asarray(
        multi_k_metrics(model, test, DEV, ks=(10,), batch_size=512,
                        return_arrays=True)["hr@10_arr"], dtype=float)


def paired(a, b):
    """Per-sample HR@10 arrays -> paired t-test on (b - a)."""
    diff = b - a
    p = float(stats.ttest_rel(b, a)[1])
    nz = diff != 0
    wp = float(stats.wilcoxon(b[nz], a[nz])[1]) if int(nz.sum()) > 1 else 1.0
    return {"base": float(a.mean()), "chall": float(b.mean()), "p": p, "wp": wp,
            "win": int((diff > 0).sum()), "lose": int((diff < 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="amazon_books,yelp18,ml-1m")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    out = Path("results/focused")
    out.mkdir(parents=True, exist_ok=True)

    for dom in args.domains.split(","):
        g = GEO[dom]
        cfg = DataConfig(domain=dom, recent_len=g["recent_len"],
                         bank_max=g["bank_max"])
        train, val, test, vocab = load_all(cfg, seed=0)
        ci2i = torch.load(Path("data") / dom / "content_i2i.pt",
                          map_location="cpu").to(DEV, dtype=torch.float32)
        i2v_path = Path("data") / dom / "content_i2v.pt"
        ci2v = torch.load(i2v_path, map_location="cpu").to(
            DEV, dtype=torch.float32) if i2v_path.exists() else None
        crand = random_content_basis(vocab, c_dim=128, seed=0).to(
            DEV, dtype=torch.float32)
        if ci2v is None:
            run_variants = [v for v in VARIANTS if v != "content_i2v"]
        else:
            run_variants = VARIANTS
        print(f"\n########## {dom}  (R={g['recent_len']} B={g['bank_max']} "
              f"{g['epochs']}ep lr={g['lr']} T={g['temperature']}) "
              f"train={len(train)} test={len(test)} "
              f"i2v={'yes' if ci2v is not None else 'NO'} ##########", flush=True)
        per_seed = []
        for seed in seeds:
            models, gates = {}, {}
            for v in run_variants:
                t0 = time.time()
                m, gate, bep = train_one(dom, v, g, train, val, vocab, ci2i,
                                          ci2v, crand, seed)
                models[v], gates[v] = m, gate
                t10 = multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512)["hr@10"]
                print(f"  [s{seed}] {v:12s} HR@10={t10:.4f} gate={gate:.2f} "
                      f"best_ep={bep} ({time.time()-t0:.0f}s)", flush=True)
            arr = {v: hr10_arr(models[v], test) for v in run_variants}
            per_seed.append({
                "seed": seed,
                "hr10": {v: float(arr[v].mean()) for v in run_variants},
                "gate": gates,
                "paired": {
                    "content_i2i_vs_random": paired(arr["random"], arr["content_i2i"]),
                    "content_i2v_vs_random":
                        (paired(arr["random"], arr["content_i2v"])
                         if ci2v is not None else None),
                    "random_vs_none":        paired(arr["none"], arr["random"]),
                    "content_i2i_vs_none":   paired(arr["none"], arr["content_i2i"]),
                    "content_i2v_vs_none":
                        (paired(arr["none"], arr["content_i2v"])
                         if ci2v is not None else None),
                    "content_i2i_vs_crand":  paired(arr["content_rand"], arr["content_i2i"]),
                    "content_i2v_vs_crand":
                        (paired(arr["content_rand"], arr["content_i2v"])
                         if ci2v is not None else None),
                }})
            del models, arr
        (out / f"{dom}.json").write_text(json.dumps(per_seed, indent=2,
                                                     default=float))
        print(f"  -- {dom} mean HR@10 --")
        for v in run_variants:
            vals = [s["hr10"][v] for s in per_seed]
            print(f"     {v:12s} {np.mean(vals):.4f} ± {np.std(vals):.4f}")
        for nm in ["content_i2i_vs_random", "content_i2v_vs_random",
                   "random_vs_none", "content_i2i_vs_crand",
                   "content_i2v_vs_crand", "content_i2i_vs_none",
                   "content_i2v_vs_none"]:
            p = [s["paired"][nm]["p"] for s in per_seed
                 if s["paired"].get(nm) is not None]
            if not p:
                continue
            sig = sum(1 for x in p if x < 0.05)
            print(f"     {nm:22s} sig {sig}/{len(seeds)}   "
                  f"p={['%.1e' % x for x in p]}")
        print("\nFOCUSED DONE")
    print("\nFOCUSED DONE")


if __name__ == "__main__":
    main()

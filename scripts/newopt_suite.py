"""NEW_OPT combo re-run (advisor point 3/4): baselines + module ablations
must sit on the TRUE optimal hyperparameter combo (per-factor optima from
the OFAT pass), 3 seeds, P160 geometry for the headline + 40ep for ablation.

NEW_OPT (locked from OFAT per-factor optima):
  BOOKS : gate_init=1.3 (g0=0.79), 4 layers, T=0.2, B=512, R=10, d=0.1,
          scalar gate, i2i basis
  YELP  : gate_init=0.9 (g0=0.73), 4 layers, T=0.3, B=512, R=10, d=0.1,
          scalar gate, i2i basis

On NEW_OPT, per domain:
  P160 (160ep patience10, 3 seeds): i2i / random / none  -> main chain
  40ep (patience5, 3 seeds): full(i2i) + ablations
      mm1 (gate pinned 1.0) / gate_f05 (gate frozen 0.5) /
      no_proj (drop mem proj) / fix_tau (freeze tau) / crand (random basis)
  Iron rule check: every ablation must be < full.

Output: results/focused_internal/newopt_<dom>.json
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
from scripts.focused_run import DEV

NEWOPT = {
    "amazon_books": dict(gate_init=1.3, n_layers=4, temperature=0.2,
                         bank_max=512, recent_len=10, dropout=0.1,
                         adaptive_gate=False, basis="i2i", lr=0.0005,
                         batch_size=1024),
    "yelp18":       dict(gate_init=0.9, n_layers=4, temperature=0.3,
                         bank_max=512, recent_len=10, dropout=0.1,
                         adaptive_gate=False, basis="i2i", lr=0.0005,
                         batch_size=1024),
}
STRAT = {"content_i2i": "content", "random": "random", "none": "none"}
P160_VARIANTS = ["content_i2i", "random", "none"]
ABL = {  # tag -> kwargs overrides on NEW_OPT full model
    "full":       dict(gate_frozen=False, use_mem_proj=True,
                       fixed_temp=False, crand=False),
    "mm1":        dict(gate_frozen=True,  gate_init=10.0, use_mem_proj=True,
                       fixed_temp=False, crand=False),
    "gate_f05":   dict(gate_frozen=True,  gate_init=0.0, use_mem_proj=True,
                       fixed_temp=False, crand=False),
    "no_proj":    dict(gate_frozen=False, use_mem_proj=False,
                       fixed_temp=False, crand=False),
    "fix_tau":    dict(gate_frozen=False, use_mem_proj=True,
                       fixed_temp=True, crand=False),
    "crand":      dict(gate_frozen=False, use_mem_proj=True,
                       fixed_temp=False, crand=True),
}


def build(vocab, variant, base, a, ci2i, crand):
    strat = STRAT[variant] if variant in STRAT else "content"
    content = None
    if variant == "content_i2i":
        content = (crand if a["crand"] else ci2i)
    return MemorySASRec(
        vocab, d_model=128, n_heads=2, n_layers=base["n_layers"],
        ffn_dim=256, dropout=base["dropout"], strategy=strat,
        bank_max=base["bank_max"], temperature=base["temperature"],
        content_features=content,
        gate_init=a.get("gate_init", base["gate_init"]),
        gate_frozen=a.get("gate_frozen", False),
        use_mem_proj=a.get("use_mem_proj", True),
        fixed_temperature=a.get("fixed_temp", False),
        adaptive_gate=base["adaptive_gate"],
        retriever_tau=base["temperature"]).to(DEV)


def train_one(tag, variant, base, a, ci2i, crand, train, val, vocab,
              seed, epochs, patience):
    torch.manual_seed(seed); np.random.seed(seed)
    m = build(vocab, variant, base, a, ci2i, crand)
    opt = torch.optim.Adam(m.parameters(), lr=base["lr"])
    ckdir = Path(f"results/focused_internal/ck/newopt_{base['domain']}_{tag}_s{seed}")
    ckdir.mkdir(parents=True, exist_ok=True)
    best, best_ep = -1.0, -1
    for ep in range(1, epochs + 1):
        m.train()
        rng = np.random.default_rng(seed + ep)
        idx = list(range(len(train))); rng.shuffle(idx)
        for i in range(0, len(idx), base["batch_size"]):
            b = [train[j] for j in idx[i:i + base["batch_size"]]]
            ctx = torch.stack([s.context for s in b]).to(DEV)
            bank = torch.stack([s.bank for s in b]).to(DEV)
            bm = torch.stack([s.bank_mask for s in b]).to(DEV)
            tgt = torch.tensor([s.target for s in b], dtype=torch.long).to(DEV)
            opt.zero_grad()
            m.next_item_loss(ctx, bank, bm, tgt).backward()
            opt.step()
        vhr = multi_k_metrics(m, val, DEV, ks=(10,), batch_size=512)["hr@10"]
        if vhr > best:
            best, best_ep = vhr, ep
            torch.save(m.state_dict(), ckdir / "best.pt")
        if ep - best_ep >= patience and ep > 8:
            break
    m.load_state_dict(torch.load(ckdir / "best.pt",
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
    return {"p": p, "wp": wp, "win": int((diff > 0).sum()),
            "lose": int((diff < 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=list(NEWOPT))
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    dom = args.domain
    base = dict(NEWOPT[dom]); base["domain"] = dom
    out = Path(f"results/focused_internal/newopt_{dom}.json")
    out.parent.mkdir(parents=True, exist_ok=True)

    # load data at the P160 geometry (R=10 B=512)
    cfg = DataConfig(domain=dom, recent_len=base["recent_len"],
                     bank_max=base["bank_max"])
    train, val, test, vocab = load_all(cfg, seed=0)
    ci2i = torch.load(Path("data") / dom / "content_i2i.pt",
                      map_location="cpu").to(DEV, dtype=torch.float32)
    crand = random_content_basis(vocab, c_dim=128, seed=0).to(DEV,
                                                              dtype=torch.float32)
    print(f"\n##### NEWOPT {dom} {base} train={len(train)} test={len(test)}"
          f" seeds={seeds}", flush=True)
    rows = {}
    t0 = time.time()
    # ---- P160 headline chain (i2i/random/none), 3 seeds ----
    p160 = {}
    p160_arr = {}   # per-sample arrays for the paired chain
    for v in P160_VARIANTS:
        p160[v] = {}
        p160_arr[v] = {}
        for s in seeds:
            a = ABL["full"]
            m, gate, bep = train_one(f"p160_{v}", v, base, a, ci2i, crand,
                                     train, val, vocab, s, 160, 10)
            arr = hr10_arr(m, test)
            p160[v][s] = {"hr10": float(arr.mean()), "gate": gate,
                          "best_ep": bep}
            p160_arr[v][s] = arr
            print(f"  [P160 {dom}] {v:12s} s{s} HR@10={arr.mean():.4f} "
                  f"(val ep {bep}, {time.time()-t0:.0f}s)", flush=True)
            del m, arr
    rows["P160"] = p160
    # paired chain on P160 (same test set, per seed)
    chain = {}
    for s in seeds:
        chain[str(s)] = {
            "i2i_vs_random": paired(p160_arr["random"][s],
                                    p160_arr["content_i2i"][s]),
            "i2i_vs_none":   paired(p160_arr["none"][s],
                                    p160_arr["content_i2i"][s]),
            "random_vs_none": paired(p160_arr["none"][s],
                                     p160_arr["random"][s]),
        }
    rows["paired_P160"] = chain
    # ---- 40ep ablation grid, 3 seeds ----
    ab = {}
    for tag, a in ABL.items():
        ab[tag] = {}
        for s in seeds:
            m, gate, bep = train_one(f"abl40_{tag}", "content_i2i", base, a,
                                     ci2i, crand, train, val, vocab, s,
                                     40, 5)
            arr = hr10_arr(m, test)
            ab[tag][s] = {"hr10": float(arr.mean()), "gate": gate,
                          "best_ep": bep}
            print(f"  [ABL40 {dom}] {tag:9s} s{s} HR@10={arr.mean():.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            del m, arr
    rows["ablation40"] = ab
    # ---- paired chain on P160 (per seed, same test) ----
    chain = {}
    for s in seeds:
        chain[str(s)] = {
            "i2i_vs_random": paired(p160_arr["random"][s],
                                    p160_arr["content_i2i"][s]),
            "i2i_vs_none":   paired(p160_arr["none"][s],
                                    p160_arr["content_i2i"][s]),
            "random_vs_none": paired(p160_arr["none"][s],
                                     p160_arr["random"][s]),
        }
    # ablation iron-rule check (40ep grid)
    out.write_text(json.dumps(rows, indent=2, default=float))
    full = [ab["full"][s]["hr10"] for s in seeds]
    print(f"\n  NEWOPT {dom} ablation40 (3-seed mean): full={np.mean(full):.4f}; "
          + "  ".join(f"{k}={np.mean([ab[k][s]['hr10'] for s in seeds]):.4f}"
                      for k in ABL if k != "full"))
    # P160 chain
    print(f"  NEWOPT {dom} P160 chain: " + "  ".join(
        f"{v}={np.mean([p160[v][s]['hr10'] for s in seeds]):.4f}"
        for v in P160_VARIANTS))
    for s in seeds:
        c = chain[str(s)]
        print(f"    s{s}: i2i>rnd p={c['i2i_vs_random']['p']:.1e} "
              f"i2i>none p={c['i2i_vs_none']['p']:.1e}")
    print(f"\nNEWOPT {dom} DONE", flush=True)


if __name__ == "__main__":
    main()

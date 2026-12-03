"""NEW_OPT finalize: re-score existing checkpoints (fast) + train any that
are missing, then merge into newopt_<dom>.json and emit an extend-verdict.

Usage:
  python -m scripts.newopt_finalize --domain amazon_books --seeds 0
  python -m scripts.newopt_finalize --domain yelp18 --seeds 1,2

Reuses ck/newopt_<dom>_<kind>_<key>_s<seed>/best.pt when present (re-score
only, no retrain); trains fresh when absent.  Merges per-seed P160 +
ablation40 + paired chain, writes seeds_run, prints a machine-readable
verdict line:  VERDICT_JSON={"extend":bool,"reasons":[...]}
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.content import random_content_basis
from scripts.focused_run import DEV
from scripts.newopt_suite import (NEWOPT, STRAT, P160_VARIANTS, ABL,
                                  build, train_one, hr10_arr, paired)


def verdict(dom, d):
    """Judge whether this domain's NEW_OPT result 'needs more seeds'."""
    thr = 0.030 if dom == "amazon_books" else 0.017
    p160 = d["P160"]
    i2i = [p160["content_i2i"][s]["hr10"] for s in p160["content_i2i"]]
    i2i_mean = float(np.mean(i2i))
    # per-seed paired p (worst case = the least significant seed)
    worst_rnd = max(d["paired_P160"][s]["i2i_vs_random"]["p"]
                    for s in d["paired_P160"])
    worst_none = max(d["paired_P160"][s]["i2i_vs_none"]["p"]
                     for s in d["paired_P160"])
    # iron rule on the ablation mean across seeds present
    ab = d["ablation40"]
    full = float(np.mean([ab["full"][s]["hr10"]
                           for s in ab["full"]]))
    rises = [k for k in ab if k != "full"
             and float(np.mean([ab[k][s]["hr10"] for s in ab[k]])) > full]
    reasons = []
    if i2i_mean < thr:
        reasons.append(f"i2i mean {i2i_mean:.4f} < {thr}")
    if worst_rnd >= 0.05:
        reasons.append(f"i2i>random worst p={worst_rnd:.3g}")
    if worst_none >= 0.05:
        reasons.append(f"i2i>none worst p={worst_none:.3g}")
    if rises:
        reasons.append(f"ablation rising: {rises}")
    return {"domain": dom, "extend": bool(reasons), "reasons": reasons,
            "i2i_mean": round(i2i_mean, 4),
            "worst_rnd_p": worst_rnd, "worst_none_p": worst_none,
            "ablation_rising": rises}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=list(NEWOPT))
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", default="160",
                    help="epochs for P160 (ablation always 40)")
    args = ap.parse_args()
    dom = args.domain
    seeds = [int(s) for s in args.seeds.split(",")]
    epochs = int(args.epochs)
    base = dict(NEWOPT[dom]); base["domain"] = dom
    patience = 10

    out = Path(f"results/focused_internal/newopt_{dom}.json")
    existing = json.load(open(out)) if out.exists() else {}
    P160 = existing.get("P160", {})
    ABL40 = existing.get("ablation40", {})
    for v in P160_VARIANTS:
        P160.setdefault(v, {})
    for t in ABL:
        ABL40.setdefault(t, {})

    cfg = DataConfig(domain=dom, recent_len=base["recent_len"],
                     bank_max=base["bank_max"])
    train, val, test, vocab = load_all(cfg, seed=0)
    ci2i = torch.load(Path("data") / dom / "content_i2i.pt",
                      map_location="cpu").to(DEV, dtype=torch.float32)
    crand = random_content_basis(vocab, c_dim=128, seed=0).to(DEV,
                                                               dtype=torch.float32)
    # per-seed arrays for the paired chain (only for the seeds we (re)score)
    arrs = {s: {} for s in seeds}

    def score(vtag, variant, a, seed):
        ck = (Path("results/focused_internal/ck")
              / f"newopt_{dom}_{vtag}_s{seed}" / "best.pt")
        m = build(vocab, variant, base, a, ci2i, crand)
        if ck.exists():
            m.load_state_dict(torch.load(ck, map_location=DEV,
                                         weights_only=False))
            note = "re-score"
        else:
            m, _, _ = train_one(vtag, variant, base, a, ci2i, crand,
                                train, val, vocab, seed, epochs, patience)
            note = f"trained({epochs}ep)"
        arr = hr10_arr(m, test)
        gate = (float(m.mem_gate.sigmoid().item())
                if getattr(m, "mem_gate", None) is not None else 0.0)
        return arr, gate, note

    t0 = time.time()
    for v in P160_VARIANTS:
        for s in seeds:
            arr, gate, note = score(f"p160_{v}", v, ABL["full"], s)
            P160[v][str(s)] = {"hr10": float(arr.mean()), "gate": gate,
                                "note": note}
            arrs[s][v] = arr
            print(f"  [{dom} P160] {v:12s} s{s} HR={arr.mean():.4f} "
                  f"({note}, {time.time()-t0:.0f}s)", flush=True)
    for tag in ABL:
        for s in seeds:
            arr, gate, note = score(f"abl40_{tag}", "content_i2i",
                                    ABL[tag], s)
            ABL40[tag][str(s)] = {"hr10": float(arr.mean()), "gate": gate,
                                   "note": note}
            print(f"  [{dom} ABL40] {tag:9s} s{s} HR={arr.mean():.4f} "
                  f"({note}, {time.time()-t0:.0f}s)", flush=True)

    # merge existing + new seeds, recompute paired for the seeds we (re)scored
    existing["P160"] = P160
    existing["ablation40"] = ABL40
    existing["paired_P160"] = existing.get("paired_P160", {})
    for s in seeds:
        if "content_i2i" in arrs[s] and "random" in arrs[s] and "none" in arrs[s]:
            existing["paired_P160"][str(s)] = {
                "i2i_vs_random": paired(arrs[s]["random"], arrs[s]["content_i2i"]),
                "i2i_vs_none": paired(arrs[s]["none"], arrs[s]["content_i2i"]),
                "random_vs_none": paired(arrs[s]["none"], arrs[s]["random"])}
    existing["seeds_run"] = sorted({s for v in P160.values() for s in v},
                                    key=int)
    out.write_text(json.dumps(existing, indent=2, default=float))

    v = verdict(dom, existing)
    print(f"VERDICT_JSON={json.dumps(v)}")
    print(f"\nNEWOPT {dom} FINALIZE DONE ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

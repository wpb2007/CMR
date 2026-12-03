"""Merge per-model extra baseline JSONs into the canonical bas_ref_<dom>.json.

The parallel runs write one file per (model, domain) to avoid the
concurrent-write clobbering that hit us on 11-05; this script folds them
back in, keyed by model, keeping every existing row untouched.
"""
from __future__ import annotations
import json
from pathlib import Path

R = Path("results/focused_internal")
MODELS = ["FMLPRec", "FDSA", "CL4SRec", "STOSA", "SINE", "DuoRec",
          "SRGNN", "SimGCL", "TiSASRec", "M2LR", "TiRec"]
DOMS = ["amazon_books", "yelp18"]

for dom in DOMS:
    dst = R / f"bas_ref_{dom}.json"
    rows = {r["model"]: r for r in json.load(open(dst))} if dst.exists() else {}
    for m in MODELS:
        p = R / f"extra_{m}_{dom}.json"
        if not p.exists():
            print(f"  missing {p}")
            continue
        for r in json.load(open(p)):
            if r["model"] != m:
                continue
            rows[m] = r
            print(f"  [{dom}] {m}: HR@10={r['hr@10']:.4f} "
                  f"NDCG={r['ndcg@10']:.4f} MRR={r['mrr@10']:.4f} "
                  f"(ep {r['val_best_ep']})")
    dst.write_text(json.dumps(list(rows.values()), indent=2, default=float))
    print(f"WROTE {dst} ({len(rows)} rows)")

"""Holm step-down correction for the main-table significance claims.

Families (alpha=0.05):
  * per-metric family: 12 table rows x 2 domains = 24 p-values each
    (HR@5, HR@10, NDCG@10, MRR@10)
  * global family: all 96 cells at once

Input:  verify_sig_B.json (checkpoint re-evaluation, paired t per cell)
Output: verify_sig_B_holm.json  (corrected verdicts, unchanged p-values)

Holm rule: sort p_(1)<=...<=p_(m); p_(i) is significant if
p_(i) <= (m-i+1)/m * alpha; once one fails, all larger ones fail.
"""
from __future__ import annotations
import json
from pathlib import Path

R = Path("results/focused_internal")
ALPHA = 0.05
ORDER = ["SASRec", "GRU4Rec", "BERT4Rec", "STAMP",
         "TALE", "TASIF", "SDA", "StreamSR", "SINE", "STOSA",
         "SRGNN", "SimGCL"]
DOMS = ["amazon_books", "yelp18"]
COLS = ["hr@5", "hr@10", "ndcg@10", "mrr@10"]


def holm(ps):
    """Return (kept_flags, adjusted_p).  p_adj = max of the stepwise
    thresholds (standard Holm adjusted p), capped at 1."""
    n = len(ps)
    order = sorted(range(n), key=lambda i: ps[i])
    kept = [False] * n
    p_adj = [0.0] * n
    running = 0.0
    for rank, i in enumerate(order, start=1):
        thr = (n - rank + 1) / n * ALPHA
        p_adj[i] = max(running, min(ps[i] * (n - rank + 1), 1.0))
        running = p_adj[i]
        if ps[i] <= thr:
            kept[i] = True
        # else: all remaining (larger p) fail; keep running threshold
    return kept, p_adj


def main():
    d = json.load(open(R / "verify_sig_B.json"))
    out = {"alpha": ALPHA, "family_rows": ORDER,
           "note": "Holm step-down on per-metric families (24 cells) "
                   "and one global family (96 cells); p-values "
                   "unchanged, verdicts adjusted",
           "families": {}}
    for k in COLS:
        fam = []
        for m in ORDER:
            for dom in DOMS:
                fam.append((m, dom, d["sig"][m][dom][k]["p_t"]))
        kept, padj = holm([p for _, _, p in fam])
        n_sig = sum(kept)
        out["families"][k] = {
            "n_significant": n_sig, "n_cells": len(fam),
            "cells": [{"model": m, "domain": dom, "p": p,
                       "p_holm_adjusted": round(padj[i], 6),
                       "significant_after_holm": bool(kept[i])}
                      for i, (m, dom, p) in enumerate(fam)]}
        print(f"{k:8s} Holm({len(fam)}): significant {n_sig}/{len(fam)}")
    # global family
    fam = [(m, dom, k, d["sig"][m][dom][k]["p_t"])
           for m in ORDER for dom in DOMS for k in COLS]
    kept, _ = holm([p for *_, p in fam])
    out["families"]["global"] = {"n_significant": sum(kept),
                                 "n_cells": len(fam)}
    print(f"global  Holm({len(fam)}): significant {sum(kept)}/{len(fam)}")
    (R / "verify_sig_B_holm.json").write_text(
        json.dumps(out, indent=2, default=float))
    print("WROTE verify_sig_B_holm.json")


if __name__ == "__main__":
    main()

"""Cross-domain unified-recipe check: per factor, is the argmax tier the
SAME across all three domains (books/yelp/mind) on the shared recipe R*?

R* = 160ep / B256 / R10 / g0~0.73(g_init0.9) / T0.2 / 2 layers / d0.1 / scalar gate.
Every row in closure_{dom}.json was trained at R* with exactly that one
factor moved, so the argmax tier per domain is directly comparable.
"""
from __future__ import annotations
import json
from pathlib import Path

DOMS = ["amazon_books", "yelp18", "mind"]
FACTORS = {
    "epochs":  ["E40", "E80", "REF"],
    "B":       ["B64", "B128", "B256", "B512", "REF"],
    "R":       ["R20", "R50", "REF"],
    "g0":      ["G05", "G79", "REF"],
    "T":       ["T01", "T03", "REF"],
    "layers":  ["L4", "REF"],
    "dropout": ["D30", "REF"],
    "gate":    ["AGitem", "REF"],
}
TIER = {"E40": "40", "E80": "80", "B64": "64", "B128": "128", "B256": "256",
        "B512": "512", "R20": "20", "R50": "50", "G05": "0.5", "G79": "0.79",
        "T01": "0.1", "T03": "0.3", "L4": "4", "D30": "0.3", "AGitem": "item"}
BASE_TIER = {"REF": {"epochs": "160", "B": "256", "R": "10", "g0": "0.73",
                     "T": "0.2", "layers": "2", "dropout": "0.1", "gate": "scalar"}}


def main():
    data = {}
    for dom in DOMS:
        p = Path(f"results/focused_internal/closure_{dom}.json")
        data[dom] = {r["tag"]: r for r in json.load(open(p))} \
            if p.exists() else {}
    print("| 因素 | 各域 argmax 档 | 一致? | (图书 / 签到 / 新闻 值) |")
    print("|---|---|---|---|")
    for fac, tags in FACTORS.items():
        argmaxes, vals = {}, {}
        for dom in DOMS:
            rows = data[dom]
            cand = [t for t in tags if t in rows]
            if not cand:
                argmaxes[dom] = "?"
                vals[dom] = "?"
                continue
            best = max(cand, key=lambda t: rows[t]["test_hr10"])
            argmaxes[dom] = TIER.get(best, BASE_TIER["REF"][fac])
            vals[dom] = f"{rows[best]['test_hr10']:.4f}"
        same = len(set(argmaxes.values())) == 1
        tiers = " / ".join(f"{d}={argmaxes[d]}" for d in DOMS)
        vv = " / ".join(vals.values())
        print(f"| {fac} | {tiers} | {'SAME' if same else 'DIFF'} | {vv} |")
    print("\n(REF tier per factor = the shared-recipe value: "
          f"{BASE_TIER['REF']})")


if __name__ == "__main__":
    main()

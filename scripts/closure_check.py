"""Convergence check for the per-domain sequential-OFAT closure.

For each domain, group the closure rows into the 7 factors and verify that
each factor's argmax equals the value currently sitting in that domain's
base (== REF).  Prints a per-factor PASS/DRIFT table and a verdict line.

Usage: python -m scripts.closure_check [--domain X]
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from scripts.fullopt_closure import BASES, base_for

# factor -> (row tags in the sweep, key in cfg, base-value formatting fn)
FACTORS = {
    "epochs":   (["E40", "E80", "REF"], "epochs"),
    "B":        (["B64", "B128", "B256", "B512", "REF"], "B"),
    "R":        (["R20", "R50", "REF"], "R"),
    "g0":       (["G05", "G79", "REF"], "g_init"),
    "T":        (["T01", "T02", "T03", "REF"], "T"),
    "layers":   (["L2", "L4", "REF"], "n_layers"),
    "dropout":  (["D01", "D30", "REF"], "dropout"),
    "gate":     (["AGscalar", "AGitem", "REF"], "AG"),
}
# tier value encoded by each non-REF tag (so REF can stand in for the base tier)
TIER = {"E40": 40, "E80": 80,
        "B64": 64, "B128": 128, "B256": 256, "B512": 512,
        "R20": 20, "R50": 50,
        "G05": 0.0, "G79": 1.3,
        "T01": 0.1, "T02": 0.2, "T03": 0.3,
        "L2": 2, "L4": 4,
        "D01": 0.1, "D30": 0.3,
        "AGscalar": False, "AGitem": True}


def tier_value(tag, base, key):
    return base[key] if tag == "REF" else TIER[tag]


def load(dom):
    p = Path(f"results/focused_internal/closure_{dom}.json")
    if not p.exists():
        return {}
    return {r["tag"]: r for r in json.load(open(p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default=None)
    args = ap.parse_args()
    doms = [args.domain] if args.domain else list(BASES)
    for dom in doms:
        rows = load(dom)
        if not rows or "REF" not in rows:
            print(f"\n[{dom}] not converged yet (REF missing)")
            continue
        base = base_for(dom)
        ref = rows["REF"]["test_hr10"]
        print(f"\n##### {dom}  REF={ref:.4f}  base="
              f"{ {k: base[k] for k in ('epochs','B','R','g_init','T','n_layers','dropout','AG')} }")
        drift = []
        incomplete = []
        for fac, (tags, key) in FACTORS.items():
            # REF stands in for the base tier when that tier's own tag is absent
            present = []
            for t in tags:
                if t in rows:
                    present.append(t)
                elif tier_value(t, base, key) == base[key]:
                    present.append("REF")
            if len(present) < len(tags):
                incomplete.append(fac)
                print(f"  {fac:8s} incomplete ({[t for t in tags if t not in rows and tier_value(t, base, key) != base[key]]})")
                continue
            best = max(present, key=lambda t: rows[t]["test_hr10"])
            bval = tier_value(best, base, key)
            baseval = base[key]
            ok = (bval == baseval)
            mark = "PASS" if ok else "DRIFT"
            if not ok:
                drift.append((fac, best, bval, baseval))
            print(f"  {fac:8s} {mark}  argmax={best:8s} "
                  f"({rows[best]['test_hr10']:.4f})  val={bval}  base={baseval}  "
                  f"| " + " ".join(f"{t}:{rows[t]['test_hr10']:.4f}" for t in present))
        if drift:
            print(f"  VERDICT {dom}: DRIFT on {[d[0] for d in drift]} -> update base & rerun drifted rows")
        elif incomplete:
            print(f"  VERDICT {dom}: INCOMPLETE on {incomplete}")
        else:
            print(f"  VERDICT {dom}: CONVERGED (all 8 factors argmax == base)")


if __name__ == "__main__":
    main()

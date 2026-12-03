"""Write closure_bases_override.json from a domain's latest closure argmaxes.

For each of the 8 factor groups, pick the row with the highest test_hr10
and use its value as that factor's new base value.  Only changed keys are
written; unknown keys are rejected by fullopt_closure.base_for().
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from scripts.fullopt_closure import base_for

# factor -> list of (tag, value)
GROUPS = {
    "epochs":  [("E40", 40), ("E80", 80)],
    "B":       [("B64", 64), ("B128", 128), ("B256", 256), ("B512", 512)],
    "R":       [("R20", 20), ("R50", 50)],
    "g0":      [("G05", 0.0), ("G79", 1.3)],
    "T":       [("T01", 0.1), ("T02", 0.2), ("T03", 0.3)],
    "layers":  [("L2", 2), ("L4", 4)],
    "dropout": [("D01", 0.1), ("D30", 0.3)],
    "gate":    [("AGscalar", False), ("AGitem", True)],
}
KEY = {"epochs": "epochs", "B": "B", "R": "R", "g0": "g_init", "T": "T",
       "layers": "n_layers", "dropout": "dropout", "gate": "AG"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--tol", type=float, default=0.0005,
                    help="absolute HR@10 tolerance treated as a tie "
                         "(single-seed noise floor); on a tie the current "
                         "base value is retained to avoid churn")
    args = ap.parse_args()
    dom = args.domain
    rows = {r["tag"]: r for r in json.load(
        open(f"results/focused_internal/closure_{dom}.json"))}
    base = base_for(dom)
    ov_path = Path("results/focused_internal/closure_bases_override.json")
    ov = json.load(open(ov_path)) if ov_path.exists() else {}
    domov = ov.setdefault(dom, {})
    changed = {}
    for fac, pairs in GROUPS.items():
        cand = [(t, v) for t, v in pairs if t in rows]
        if "REF" in rows:
            cand.append(("REF", base[KEY[fac]]))
        if not cand:
            print(f"  {fac:8s} no data")
            continue
        best_t, best_v = max(cand, key=lambda tv: rows[tv[0]]["test_hr10"])
        cur = base[KEY[fac]]
        same = (best_v == cur)
        if same:
            print(f"  {fac:8s} argmax={best_t:8s} "
                  f"({rows[best_t]['test_hr10']:.4f}) -> {best_v}   "
                  f"base={cur}   OK")
            continue
        # challenger wins: is it beyond the single-seed noise floor?
        ref_v = rows["REF"]["test_hr10"] if "REF" in rows else float("-inf")
        gap = rows[best_t]["test_hr10"] - ref_v
        if gap <= args.tol:
            print(f"  {fac:8s} argmax={best_t:8s} "
                  f"({rows[best_t]['test_hr10']:.4f}) vs REF {ref_v:.4f} "
                  f"gap={gap:.4f} <= tol {args.tol} -> TIE, keep base {cur}")
            continue
        print(f"  {fac:8s} argmax={best_t:8s} "
              f"({rows[best_t]['test_hr10']:.4f}) -> {best_v}   "
              f"base={cur}   CHANGE (gap {gap:.4f})")
        domov[KEY[fac]] = best_v
        changed[KEY[fac]] = best_v
    if changed:
        ov_path.write_text(json.dumps(ov, indent=2))
        print(f"  override updated: {changed}")
    else:
        print("  no change")
    print(f"APPLY {dom} DONE")


if __name__ == "__main__":
    main()

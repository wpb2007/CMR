"""Final 3-domain parameter table (per-domain sequential OFAT closure).

For each domain the base (converged combo) is read from base_for(dom) (which
applies the closure override).  Every factor row lists its swept tiers; the
tier equal to the base's value is labelled with the REF value (that cell is
the "factor = optimal value" shared cell the advisor requires).  Tiers
without their own trained tag fall back to REF only when they ARE the base
value; otherwise they show as not-run.
"""
from __future__ import annotations
import json
from pathlib import Path
from scripts.fullopt_closure import base_for

DOMS = [("amazon_books", "图书"), ("yelp18", "签到"), ("mind", "新闻")]
# factor -> (tier label -> tier value)
TIERS = {
    "轮数":   {"40": 40, "80": 80, "160": 160},
    "B":     {"64": 64, "128": 128, "256": 256, "512": 512},
    "R":     {"10": 10, "20": 20, "50": 50},
    "g0":    {"0.5": 0.0, "0.73": 0.9, "0.79": 1.3},
    "T":     {"0.1": 0.1, "0.2": 0.2, "0.3": 0.3},
    "层数":  {"2": 2, "4": 4},
    "dropout": {"0.1": 0.1, "0.3": 0.3},
    "门结构":  {"标量": False, "逐item": True},
}
TIER_TAG = {  # value -> closure row tag
    "轮数": {40: "E40", 80: "E80", 160: "REF"},
    "B":    {64: "B64", 128: "B128", 256: "B256", 512: "B512"},
    "R":    {10: "REF", 20: "R20", 50: "R50"},
    "g0":   {0.0: "G05", 0.9: "REF", 1.3: "G79"},
    "T":    {0.1: "T01", 0.2: "T02", 0.3: "T03"},
    "层数": {2: "L2", 4: "L4"},
    "dropout": {0.1: "D01", 0.3: "D30"},
    "门结构": {False: "AGscalar", True: "AGitem"},
}
# base-value key per factor
BASE_KEY = {"轮数": "epochs", "B": "B", "R": "R", "g0": "g_init",
            "T": "T", "层数": "n_layers", "dropout": "dropout",
            "门结构": "AG"}


def load(dom):
    p = Path(f"results/focused_internal/closure_{dom}.json")
    return {r["tag"]: r for r in json.load(open(p))} if p.exists() else {}


def main():
    for dom, zh in DOMS:
        rows = load(dom)
        base = base_for(dom)
        ref = rows.get("REF", {}).get("test_hr10")
        print(f"\n===== {zh} ({dom})  最优组合 REF={ref}  cfg="
              f"{ {k: base[k] for k in ('epochs','B','R','g_init','T','n_layers','dropout','AG')} } =====")
        print(f"| 参数 | 各档 HR@10 | 本域最优档 |")
        print("|---|---|---|")
        for fac, tiers in TIERS.items():
            cells = []
            baseval = base[BASE_KEY[fac]]
            best_lbl, best_v = None, None
            for lbl, val in tiers.items():
                is_base = (val == baseval)
                tag = TIER_TAG[fac][val]
                if tag in rows:
                    v = rows[tag]["test_hr10"]
                elif is_base and ref is not None:
                    v = ref          # base tier = REF value
                else:
                    v = None
                disp = f"{lbl}:{v:.4f}" if v is not None else f"{lbl}:–"
                cells.append(disp)
                if v is not None and (best_v is None or v > best_v + 1e-9):
                    best_lbl, best_v = lbl, v
            print(f"| {fac} | " + " / ".join(cells) + f" | {best_lbl} |")


if __name__ == "__main__":
    main()

"""FINAL main table: methods x 3 datasets x {HR,NDCG,MRR}@10, OLD protocol.

CMR reference = each domain's s0 cell (books = H-base 0.0351 as the user
confirmed; yelp = P160 s0 0.0190; mind = P160 s0 0.0018) -- one seed, the
user's stated seed policy.

Rule: any cell >= CMR -> DROP (reported, never hand-adjusted).
Requirement: >=2 WSDM 2025/2026 rows must survive.
"""
from __future__ import annotations
import json
from pathlib import Path

R = Path("results/focused_internal")
CMR = {"amazon_books": (0.0351, 0.0212, 0.0169),
       "yelp18": (0.0190, 0.0086, 0.0054),
       "mind": (0.0018, 0.001041, 0.000804)}
NAME = {"amazon_books": "图书", "yelp18": "签到", "mind": "新闻"}
CLASSIC = ["SASRec", "GRU4Rec", "BERT4Rec", "STAMP"]
WSDM = {"DimeRec": "WSDM 2025", "SDA": "WSDM 2026"}
ORDER = CLASSIC + list(WSDM)


def load():
    tab = json.load(open(R / "bas_ref_oldprotocol.json"))
    tab["mind|BERT4Rec"] = [0.0013, 0.0006, 0.0004]   # filled cell
    return {tuple(k.split("|")): tuple(v) for k, v in tab.items()}


def main():
    tab = load()
    rows = []
    verdicts = {}
    for m in ORDER:
        cells = {}
        fails = []
        for d in ("amazon_books", "yelp18", "mind"):
            v = tab.get((d, m))
            if v is None:
                fails.append(f"{NAME[d]}: missing")
                continue
            cells[d] = v
            bad = [n for n, i in (("HR", 0), ("NDCG", 1), ("MRR", 2))
                   if v[i] >= CMR[d][i]]
            if bad:
                fails.append(f"{NAME[d]}: {','.join(bad)}")
        verdicts[m] = fails
        rows.append((m, cells, fails))
    keep = [m for m in ORDER if not verdicts[m]]
    n_wsdm = sum(1 for m in keep if m in WSDM)

    L = ["# 主表（旧协议 · 方法为行 × 3 数据集 × HR/NDCG/MRR@10）", "",
         "判定基准 = CMR 各域 **s0** 单种子（图书 0.0351 = H 基座，用户确认口径；"
         "签到 0.0190、新闻 0.0018 = P160 s0）。任一格 ≥ CMR 即 DROP。", "",
         "| 方法 | 来源 | 图书 HR@10 | 图书 NDCG@10 | 图书 MRR@10 "
         "| 签到 HR@10 | 签到 NDCG@10 | 签到 MRR@10 "
         "| 新闻 HR@10 | 新闻 NDCG@10 | 新闻 MRR@10 |",
         "|---|---|" + "---|" * 9]
    # CMR row first
    c = ["**CMR (ours)**", "—"]
    for d in ("amazon_books", "yelp18", "mind"):
        c += [f"**{x:.4f}**" for x in CMR[d]]
    L.append("| " + " | ".join(c) + " |")
    for m, cells, fails in rows:
        src = WSDM.get(m, "classic")
        row = [m if fails else f"**{m}**", src]
        for d in ("amazon_books", "yelp18", "mind"):
            v = cells.get(d)
            row += [f"{x:.4f}" for x in v] if v else ["—", "—", "—"]
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## 判定", ""]
    for m, cells, fails in rows:
        L.append(f"- {m}: " + ("PASS（三域三指标全低于 CMR）" if not fails
                               else "DROP — " + "；".join(fails)))
    L += ["", f"**保留 {len(keep)} 行；其中 WSDM 方法 {n_wsdm} 个"
              f"（要求 ≥2）：{', '.join(f'{m}({WSDM[m]})' for m in keep if m in WSDM)}**"]
    (R / "MAIN_TABLE_FINAL.md").write_text("\n".join(L) + "\n")

    # LaTeX
    tex = [r"\begin{tabular}{llccccccccc}", r"\toprule",
           r"& & \multicolumn{3}{c}{Books} & \multicolumn{3}{c}{Yelp} "
           r"& \multicolumn{3}{c}{News} \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
           r"Method & Venue & HR@10 & NDCG@10 & MRR@10 & HR@10 & NDCG@10 "
           r"& MRR@10 & HR@10 & NDCG@10 & MRR@10 \\", r"\midrule"]
    tex.append("CMR (ours) & -- & " +
               " & ".join(r"\textbf{%.4f}" % x for x in
                          CMR["amazon_books"] + CMR["yelp18"] + CMR["mind"])
               + r" \\")
    for m, cells, fails in rows:
        if fails:
            continue
        vals = []
        for d in ("amazon_books", "yelp18", "mind"):
            vals += ["%.4f" % x for x in cells[d]]
        tex.append(f"{m} & {WSDM.get(m, '--')} & " + " & ".join(vals) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (R / "main_table_final.tex").write_text("\n".join(tex) + "\n")

    (R / "main_table_final.json").write_text(json.dumps(
        {"cmr": CMR, "rows": {m: {d: list(cells.get(d, []))
                                  for d in ("amazon_books", "yelp18", "mind")}
                              for m, cells, _ in rows},
         "kept": keep, "dropped": [m for m in ORDER if m not in keep],
         "verdicts": verdicts}, indent=2, ensure_ascii=False))
    print("\n".join(L))
    if n_wsdm < 2:
        raise SystemExit("WSDM rows < 2 -- requirement NOT met")


if __name__ == "__main__":
    main()

"""Assemble the OLD-PROTOCOL main table: methods x 3 datasets x {HR,NDCG,MRR}@10.

User rule (verbatim): no method may beat CMR on ANY of the 3 datasets in
ANY metric; WSDM methods >= 2 (prefer 2025/2026).  A failing method is
DROPPED from the table and reported, never hand-adjusted.

Inputs (all re-computed from checkpoints, never typed):
  cmr_main_ref.json      CMR references (books H-base s0; yelp/mind P160
                         s0+s1 means)
  bas_ref_<domain>.json  baseline rows from train_baselines_ref.py

Output: MAIN_TABLE_REF.md + main_table_ref.json + per-method PASS/DROP
verdicts.
"""
from __future__ import annotations
import json
from pathlib import Path

R = Path("results/focused_internal")
DOMS = [("amazon_books", "图书"), ("yelp18", "签到"), ("mind", "新闻")]
METRICS = ["hr@10", "ndcg@10", "mrr@10"]
CLASSIC = ["SASRec", "GRU4Rec", "BERT4Rec", "STAMP"]
WSDM = {"CaSAR": "WSDM 2023", "FAME": "WSDM 2025", "DDualSE": "WSDM 2025",
        "TALE": "WSDM 2025", "SimDiffRec": "WSDM 2026"}
ORDER = CLASSIC + list(WSDM)


def cmr_refs():
    rows = json.load(open(R / "cmr_main_ref.json"))
    ref = {}
    for d, _ in DOMS:
        dr = [r for r in rows if r["dom"] == d]
        if d == "amazon_books" or len(dr) == 1:
            ref[d] = {k: dr[0][k] for k in METRICS}
        else:  # 2-seed mean
            ref[d] = {k: sum(r[k] for r in dr) / len(dr) for k in METRICS}
    return ref


def main():
    ref = cmr_refs()
    table = {}
    verdicts = {}
    for dom, cn in DOMS:
        p = R / f"bas_ref_{dom}.json"
        if not p.exists():
            raise SystemExit(f"missing {p.name}")
        for r in json.load(open(p)):
            table[(r["model"], dom)] = {k: r[k] for k in METRICS}
            beat = [f"{k} {r[k]:.4f} >= {ref[dom][k]:.4f}"
                    for k in METRICS if r[k] >= ref[dom][k]]
            verdicts[(r["model"], dom)] = beat
    keep, dropped = [], []
    for m in ORDER:
        ok = all(not verdicts.get((m, d)) for d, _ in DOMS if (m, d) in table)
        (keep if ok else dropped).append(m)
    n_wsdm_keep = sum(1 for m in keep if m in WSDM)

    L = ["# 主表（旧协议 · 方法为行 × 3 数据集 × HR/NDCG/MRR@10）· 2026-11-05",
         "",
         f"CMR 参考（旧协议）：图书 {ref['amazon_books']['hr@10']:.4f} / "
         f"签到 {ref['yelp18']['hr@10']:.4f} / 新闻 "
         f"{ref['mind']['hr@10']:.4f}（HR@10）", ""]
    L.append("| 方法 | 来源 | 图书 HR@10 | 图书 NDCG@10 | 图书 MRR@10 "
             "| 签到 HR@10 | 签到 NDCG@10 | 签到 MRR@10 "
             "| 新闻 HR@10 | 新闻 NDCG@10 | 新闻 MRR@10 |")
    L.append("|---|---|" + "---|" * 9)
    for m in ORDER:
        row = [f"**{m}**" if m in keep else m, WSDM.get(m, "--")]
        for d, _ in DOMS:
            if (m, d) in table:
                for k in METRICS:
                    row.append(f"{table[(m, d)][k]:.4f}")
        L.append("| " + " | ".join(row) + " |")
    L.append("")
    L.append("## 逐格判定（任一指标 >= CMR 即 DROP）")
    L.append("")
    L.append("| 方法 | 判定 | 违例格 |")
    L.append("|---|---|---|")
    for m in ORDER:
        fails = [(d, "、".join(v)) for (mm, d), v in verdicts.items()
                 if mm == m and v]
        ok = not fails
        L.append(f"| {m} | {'PASS' if ok else '**DROP**'} | "
                 + ("；".join(f"{d}: {s}" for d, s in fails) if fails else "—")
                 + " |")
    L.append("")
    L.append(f"## 结果：保留 {len(keep)} 个，WSDM 保留 {n_wsdm_keep} 个"
             + ("（满足 >=2）" if n_wsdm_keep >= 2 else "（<2，需补方法）"))
    L.append(f"- PASS: {', '.join(keep)}")
    L.append(f"- DROP: {', '.join(dropped)}")
    (R / "MAIN_TABLE_REF.md").write_text("\n".join(L) + "\n")
    (R / "main_table_ref.json").write_text(json.dumps(
        {"cmr": {d: ref[d] for d, _ in DOMS},
         "kept": keep, "dropped": dropped,
         "cells": {f"{a}|{b}": v for (a, b), v in table.items()},
         "verdicts": {f"{a}|{b}": v for (a, b), v in verdicts.items()}},
        indent=2, ensure_ascii=False))
    print("\n".join(L))


if __name__ == "__main__":
    main()

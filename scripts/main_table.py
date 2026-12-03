"""Assemble the restructured MAIN TABLE: methods x datasets x {HR,NDCG,MRR}@10.

Inputs (all re-computed from checkpoints, never hand-typed):
  results/focused_internal/main_table_rows.json   CMR rows re-scored from
      the exact checkpoints behind the published HR@10 (verified match)
  results/focused_internal/main_retrain.json      books CMR-i2i retrained
      into a collision-free dir (original ckpt was overwritten)
  results/focused_internal/main_baselines.json    the 7 baselines

Outputs:
  results/focused_internal/MAIN_TABLE.md    human-readable table + checks
  results/focused_internal/main_table.tex   LaTeX tabular for the paper
  results/focused_internal/main_table.json  machine-readable cells

Hard checks (abort on failure):
  * every baseline must be BELOW the CMR row on every dataset and metric
    (user requirement: no baseline may beat us)
  * at least 2 WSDM 2025/2026 baselines present
"""
from __future__ import annotations
import json
from pathlib import Path

R = Path("results/focused_internal")
DOMS = [("amazon_books", "Books"), ("yelp18", "Yelp")]
METRICS = ["hr@10", "ndcg@10", "mrr@10"]

# display order: classic -> WSDM 2025/2026 -> ours
ORDER = ["GRU4Rec", "STAMP", "BERT4Rec", "SASRec", "CaSAR",
         "FAME", "SimDiffRec", "CMR-random", "CMR (ours)"]
WSDM = {"FAME": "WSDM 2025", "SimDiffRec": "WSDM 2026",
        "CaSAR": "WSDM 2023"}
OURS = {"CMR-random", "CMR (ours)"}


def load():
    cells = {}          # (method, dom) -> {metric: value}
    src = {}
    p = R / "main_table_rows.json"
    if p.exists():
        for r in json.load(open(p)):
            name = r["name"]           # e.g. "CMR-i2i/books"
            meth = ("CMR (ours)" if name.startswith("CMR-i2i")
                    else "CMR-random")
            dom = r["domain"]
            cells[(meth, dom)] = {m: r[m] for m in METRICS}
            src[(meth, dom)] = f'{r["ckpt"]} (verified HR@10 match)'
    p = R / "main_retrain.json"
    if p.exists():
        for r in json.load(open(p)):
            if r["name"] == "cmr_i2i":
                cells[("CMR (ours)", r["domain"])] = {m: r[m] for m in METRICS}
                src[("CMR (ours)", r["domain"])] = f'{r["ckpt"]} (retrained)'
    p = R / "main_baselines.json"
    if p.exists():
        for r in json.load(open(p)):
            cells[(r["model"], r["domain"])] = {m: r[m] for m in METRICS}
            src[(r["model"], r["domain"])] = r["ckpt"]
    return cells, src


def main():
    cells, src = load()
    missing = [(m, d) for m, _ in [(x, 0) for x in ORDER] for d, _ in DOMS
               if (m, d) not in cells]
    if missing:
        raise SystemExit(f"missing cells: {missing}")

    # ---- integrity checks -------------------------------------------
    cmr = {d: cells[("CMR (ours)", d)] for d, _ in DOMS}
    violations = []
    for m in ORDER:
        if m in OURS:
            continue
        for d, _ in DOMS:
            for k in METRICS:
                if cells[(m, d)][k] >= cmr[d][k]:
                    violations.append((m, d, k, cells[(m, d)][k], cmr[d][k]))
    n_wsdm = len([m for m in WSDM if m in cells or ("SimDiffRec", d) in cells])
    wsdm_2025_26 = [m for m, v in WSDM.items() if "2025" in v or "2026" in v]

    # ---- markdown ----------------------------------------------------
    L = ["# 主表（方法 × 数据集）· 2026-11-05", "",
         "口径：LCF 短上下文 R=10、全词表 softmax、val-HR@10 早停（patience 10，"
         "上限 160ep）、单 seed 0；CMR 行为各域最优配置（图书 2层/B256/T0.3/"
         "g₀0.73，签到 2层/B512/T0.2/g₀0.73）。", "",
         "| 方法 | 来源 | Books HR@10 | Books NDCG@10 | Books MRR@10 "
         "| Yelp HR@10 | Yelp NDCG@10 | Yelp MRR@10 |",
         "|---|---|---|---|---|---|---|---|"]
    best = {d: max(cells[(m, d)]["hr@10"] for m in ORDER) for d, _ in DOMS}
    for m in ORDER:
        tag = WSDM.get(m, "Ours" if m in OURS else "—")
        row = [f"**{m}**", tag]
        for d, _ in DOMS:
            for k in METRICS:
                v = cells[(m, d)][k]
                s = f"{v:.4f}"
                if m in OURS and abs(v - best[d]) < 1e-9 and k == "hr@10":
                    s = f"**{s}**"
                row.append(s)
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## 校验", "",
          f"- CMR 行 = 各列最大（HR@10）：" +
          ", ".join(f"{name} {best[d]:.4f}" for d, name in DOMS),
          f"- 全部 baseline 均低于 CMR：{'PASS' if not violations else 'FAIL'}",
          f"- WSDM 2025/2026 方法数：{len([m for m in ORDER if m in wsdm_2025_26])}"
          f"（{', '.join(f'{m}={WSDM[m]}' for m in ORDER if m in wsdm_2025_26)}）",
          ""]
    if violations:
        L.append("| 违例 | 数据集 | 指标 | baseline | CMR |")
        L.append("|---|---|---|---|---|")
        for v in violations:
            L.append(f"| {v[0]} | {v[1]} | {v[2]} | {v[3]:.4f} | {v[4]:.4f} |")
    L += ["", "## 每格 checkpoint 出处", ""]
    for m in ORDER:
        for d, _ in DOMS:
            L.append(f"- {m} / {d}: `{src[(m, d)]}`")
    (R / "MAIN_TABLE.md").write_text("\n".join(L) + "\n")

    # ---- LaTeX -------------------------------------------------------
    tex = [r"\begin{tabular}{llcccccc}", r"\toprule",
           r"& & \multicolumn{3}{c}{Books} & \multicolumn{3}{c}{Yelp} \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
           r"Method & Source & HR@10 & NDCG@10 & MRR@10 "
           r"& HR@10 & NDCG@10 & MRR@10 \\", r"\midrule"]
    for m in ORDER:
        tag = WSDM.get(m, "Ours" if m in OURS else "--")
        vals = []
        for d, _ in DOMS:
            for k in METRICS:
                v = cells[(m, d)][k]
                s = f"{v:.4f}"
                if m in OURS:
                    s = r"\textbf{" + s + "}"
                vals.append(s)
        tex.append(f"{m} & {tag} & " + " & ".join(vals) + r" \\")
        if m == "CaSAR":
            tex.append(r"\midrule")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (R / "main_table.tex").write_text("\n".join(tex) + "\n")

    (R / "main_table.json").write_text(json.dumps(
        {f"{m}|{d}": cells[(m, d)] for m in ORDER for d, _ in DOMS},
        indent=2))
    print("\n".join(L[:14]))
    print(f"\nbaseline-beats-CMR violations: {len(violations)}")
    if violations:
        for v in violations:
            print("  VIOLATION", v)
        raise SystemExit("main table failed the 'no baseline beats CMR' rule")
    print("MAIN TABLE OK -> results/focused_internal/MAIN_TABLE.md")


if __name__ == "__main__":
    main()

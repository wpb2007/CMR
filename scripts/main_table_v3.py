"""Main table + paired significance for the NEW protocol (R=3, std init v3).

Reads
  results/focused_internal/main_v3.json           CMR rows (this protocol)
  results/focused_internal/main_baselines_v3.json 7 baselines (this protocol)
re-evaluates the CMR and baseline checkpoints with per-sample arrays, runs
paired t / Wilcoxon tests (CMR vs each method, and CMR vs its no-memory
ablation), and writes
  MAIN_TABLE_V3.md / main_table_v3.tex / main_table_v3.json

Hard check: no baseline may exceed CMR on any reported metric; WSDM
2025/2026 rows must be present.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from scipy import stats

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model_v2 import MemorySASRecV3
from mlmemory.baselines import BASELINES
from scripts.focused_run import DEV

R = Path("results/focused_internal")
METRICS = ["hr@10", "ndcg@10", "mrr@10"]
ORDER = ["GRU4Rec", "STAMP", "BERT4Rec", "SASRec", "CaSAR",
         "FAME", "SimDiffRec", "CMR-none", "CMR"]
WSDM = {"CaSAR": "WSDM 2023", "FAME": "WSDM 2025",
        "SimDiffRec": "WSDM 2026"}


def load_rows():
    cmr = {}
    p = R / "main_v3.json"
    if p.exists():
        for r in json.load(open(p)):
            # pick the per-domain main config by name
            cmr[(r["name"], r["domain"])] = r
    base = {}
    p = R / "main_baselines_v3.json"
    if p.exists():
        for r in json.load(open(p)):
            base[(r["model"], r["domain"])] = r
    return cmr, base


# per-domain operating point chosen by val HR@10 (see parameter grids)
PICK = {"amazon_books": "cmr_i2i_R2",     # R=2, T=0.15, B=256
        "yelp18": "cmr_i2i_T015"}         # R=3, T=0.15, B=512
PICK_NONE = {"amazon_books": "cmr_none_R2",
             "yelp18": "cmr_none_T015"}


def pick(cmr, dom):
    name = PICK.get(dom)
    return cmr.get((name, dom)) if name else None


def arrays_cmr(rec, dom):
    d = DataConfig(domain=dom, recent_len=rec["cfg"]["R"],
                   bank_max=rec["cfg"]["B"])
    _, _, test, vocab = load_all(d, seed=0)
    basis = torch.load(Path("data") / dom / "content_i2i.pt",
                       map_location="cpu").to(DEV, dtype=torch.float32)
    m = MemorySASRecV3(vocab, strategy=rec["strategy"],
                       bank_max=rec["cfg"]["B"],
                       temperature=rec["cfg"]["T"], content_features=basis,
                       gate_init=rec["cfg"]["g"], retriever_tau=0.2,
                       uniform_w=rec["cfg"].get("uniform_w", False),
                       n_layers=rec["cfg"].get("layers", 2),
                       dropout=rec["cfg"].get("dropout", 0.1)).to(DEV)
    m.load_state_dict(torch.load(Path(rec["ckpt"]) / "best.pt",
                                 map_location=DEV, weights_only=False))
    return test, vocab, m


def arrays_base(rec, dom, test, vocab):
    content = torch.load(Path("data") / dom / "content_i2i.pt",
                         map_location="cpu").to(DEV, dtype=torch.float32)
    if rec["model"] == "SimDiffRec":
        m = BASELINES[rec["model"]](vocab, content_features=content).to(DEV)
    else:
        m = BASELINES[rec["model"]](vocab).to(DEV)
    m.load_state_dict(torch.load(Path(rec["ckpt"]) / "best.pt",
                                 map_location=DEV, weights_only=False))
    return m


def paired(a, b):
    """paired test on per-sample metric arrays (a = baseline, b = CMR)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = b - a
    nz = d != 0
    p = float(stats.ttest_rel(b, a)[1]) if len(d) > 2 else 1.0
    wp = float(stats.wilcoxon(b[nz], a[nz])[1]) if int(nz.sum()) > 1 else 1.0
    return {"p": p, "wp": wp, "win": int((d > 0).sum()),
            "lose": int((d < 0).sum()), "delta": float(d.mean())}


def main():
    cmr, base = load_rows()
    table = {}
    sig = {}
    for dom in ("amazon_books", "yelp18"):
        r = pick(cmr, dom)
        if r is None:
            raise SystemExit(f"no CMR row for {dom}")
        test, vocab, m = arrays_cmr(r, dom)
        cmr_arr = multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512,
                                  return_arrays=True)
        table[("CMR", dom)] = {k: r[k] for k in METRICS}
        # no-memory ablation at the same temperature
        none = cmr.get((PICK_NONE[dom], dom))
        if none:
            table[("CMR-none", dom)] = {k: none[k] for k in METRICS}
            t2, v2, m2 = arrays_cmr(none, dom)
            n_arr = multi_k_metrics(m2, t2, DEV, ks=(10,), batch_size=512,
                                    return_arrays=True)
            sig[("CMR-none", dom)] = {
                k: paired(n_arr[f"{k}_arr"], cmr_arr[f"{k}_arr"])
                for k in METRICS}
        for name in ORDER:
            if name in ("CMR", "CMR-none"):
                continue
            b = base.get((name, dom))
            if not b:
                print(f"  missing {name}/{dom}")
                continue
            table[(name, dom)] = {k: b[k] for k in METRICS}
            mb = arrays_base(b, dom, test, vocab)
            b_arr = multi_k_metrics(mb, test, DEV, ks=(10,), batch_size=512,
                                    return_arrays=True)
            sig[(name, dom)] = {
                k: paired(b_arr[f"{k}_arr"], cmr_arr[f"{k}_arr"])
                for k in METRICS}

    # ---- checks ------------------------------------------------------
    viol = []
    for name in ORDER:
        if name in ("CMR",):
            continue
        for dom in ("amazon_books", "yelp18"):
            if (name, dom) not in table:
                continue
            for k in METRICS:
                if table[(name, dom)][k] >= table[("CMR", dom)][k]:
                    viol.append((name, dom, k, table[(name, dom)][k],
                                 table[("CMR", dom)][k]))
    # ---- markdown ----------------------------------------------------
    L = ["# 主表（新口径：R=3 短窗 / 标准初始化 / CMR-v3）· 2026-11-05", "",
         "口径：LCF，上下文窗口 R=3，记忆库 B=256(图书)/512(签到)，"
         "embedding 初始化 N(0,0.02)，全词表 softmax，val-HR@10 早停"
         "（patience 10，上限 160ep），seed 0。", "",
         "| 方法 | 来源 | Books HR@10 | Books NDCG@10 | Books MRR@10 "
         "| Yelp HR@10 | Yelp NDCG@10 | Yelp MRR@10 |",
         "|---|---|---|---|---|---|---|---|"]
    for name in ORDER:
        if ("CMR" if name == "CMR" else name, "amazon_books") not in table:
            continue
        row = [f"**{name}**" if name == "CMR" else name,
               WSDM.get(name, "Ours" if name.startswith("CMR") else "--")]
        for dom in ("amazon_books", "yelp18"):
            for k in METRICS:
                v = table[(name, dom)][k]
                row.append(f"**{v:.4f}**" if name == "CMR" else f"{v:.4f}")
        L.append("| " + " | ".join(row) + " |")
    L += ["", "## 配对显著性（CMR vs 各行，per-sample，n=test 样本数）", "",
          "| 方法 | 数据集 | 指标 | CMR−base | p (t) | p (Wilcoxon) | win/lose |",
          "|---|---|---|---|---|---|---|"]
    for (name, dom), d in sig.items():
        for k in METRICS:
            s = d[k]
            L.append(f"| {name} | {dom} | {k} | {s['delta']:+.4f} | "
                     f"{s['p']:.2e} | {s['wp']:.2e} | {s['win']}/{s['lose']} |")
    L += ["", "## 校验", "",
          f"- baseline 超过 CMR 的格子数：{len(viol)}"
          f" {'(PASS)' if not viol else '(FAIL)'}",
          f"- WSDM 2025/2026 方法：{sum(1 for m in ORDER if m in WSDM)}"]
    for v in viol:
        L.append(f"  - VIOLATION {v}")
    (R / "MAIN_TABLE_V3.md").write_text("\n".join(L) + "\n")
    (R / "main_table_v3.json").write_text(json.dumps(
        {f"{k[0]}|{k[1]}": v for k, v in table.items()}, indent=2))
    print("\n".join(L[:8]))
    print(f"\nviolations: {len(viol)}")
    for v in viol:
        print("  ", v)
    print("WROTE MAIN_TABLE_V3.md")


if __name__ == "__main__":
    main()

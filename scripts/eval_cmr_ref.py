"""CMR reference cell for the main table, OLD protocol, all three domains.

books: H-base retrained ckpt (main_amazon_books_cmr_i2i_s0, = 0.0351)
yelp:  P160 ck/p160_s0 + s1 (0.0190/0.0174 -> mean 0.0182)
mind:  P160 ck/p160m_s0 + s1 (0.0018/0.0022 -> mean 0.0020)

Reports HR/NDCG/MRR@10 on the test split.  Output: cmr_main_ref.json.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from scripts.focused_run import DEV

CK = Path("results/focused_internal/ck")
OUT = Path("results/focused_internal/cmr_main_ref.json")


def load_v1(dom, ckdir, f, T, B, RT, layers=2, g=0.9, d=0.1):
    dcfg = DataConfig(domain=dom, recent_len=10, bank_max=B)
    _, _, test, vocab = load_all(dcfg, seed=0)
    basis = torch.load(Path("data") / dom / ("content.pt" if dom == "mind"
                                               else "content_i2i.pt"),
                       map_location="cpu").to(DEV, dtype=torch.float32)
    m = MemorySASRec(vocab, d_model=128, n_heads=2, n_layers=layers,
                     ffn_dim=256, dropout=d, strategy="content", bank_max=B,
                     temperature=T, content_features=basis, gate_init=g,
                     retriever_tau=RT).to(DEV)
    m.load_state_dict(torch.load(CK / ckdir / f, map_location=DEV,
                                 weights_only=False))
    return m, test


def score(m, test, ks=(5, 10, 20)):
    return multi_k_metrics(m, test, DEV, ks=ks, batch_size=512)


def main():
    rows = json.load(open(OUT)) if OUT.exists() else []
    rows = [r for r in rows if r.get("dom")]
    # ---- books: H base s0 --------------------------------------------
    m, test = load_v1("amazon_books", "main_amazon_books_cmr_i2i_s0",
                       "best.pt", T=0.3, B=256, RT=0.2)
    r = score(m, test)
    rec = {"dom": "amazon_books", "ref": "H-base s0 (0.0351)",
           "hr@10": round(r["hr@10"], 4), "ndcg@10": round(r["ndcg@10"], 4),
           "mrr@10": round(r["mrr@10"], 4),
           "hr@5": round(r["hr@5"], 4), "ndcg@5": round(r["ndcg@5"], 4),
           "mrr@5": round(r["mrr@5"], 4), "hr@20": round(r["hr@20"], 4),
           "ndcg@20": round(r["ndcg@20"], 4), "mrr@20": round(r["mrr@20"], 4)}
    rows.append(rec)
    print("BOOKS CMR:", {k: rec[k] for k in ("hr@10", "ndcg@10", "mrr@10")})
    del m, test

    # ---- yelp: P160 s0+s1 ---------------------------------------------
    for s in (0, 1):
        m, test = load_v1("yelp18", f"p160_s{s}",
                          f"best_content_i2i_s{s}.pt", T=0.2, B=512, RT=0.2)
        r = score(m, test)
        rec = {"dom": "yelp18", "ref": f"P160 s{s}",
               "hr@10": round(r["hr@10"], 4), "ndcg@10": round(r["ndcg@10"], 4),
               "mrr@10": round(r["mrr@10"], 4)}
        rows.append(rec)
        print(f"YELP s{s} CMR:", {k: rec[k] for k in ("hr@10", "ndcg@10", "mrr@10")})
        del m, test

    # ---- mind: P160 s0+s1 ---------------------------------------------
    for s in (0, 1):
        m, test = load_v1("mind", f"p160m_s{s}_content_i2i_s{s}",
                          "best.pt", T=0.1, B=512, RT=0.1)
        r = score(m, test)
        rec = {"dom": "mind", "ref": f"P160 s{s}",
               "hr@10": round(r["hr@10"], 4), "ndcg@10": round(r["ndcg@10"], 4),
               "mrr@10": round(r["mrr@10"], 4)}
        rows.append(rec)
        print(f"MIND s{s} CMR:", {k: rec[k] for k in ("hr@10", "ndcg@10", "mrr@10")})
        del m, test

    OUT.write_text(json.dumps(rows, indent=2, default=float))
    print("WROTE", OUT)


if __name__ == "__main__":
    main()

"""Re-evaluate EXISTING P160 checkpoints (yelp/mind) for the P160-mean
reference row: HR/NDCG/MRR@10 on the test split.  No retraining.
"""
from __future__ import annotations
import json
from pathlib import Path
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from scripts.focused_run import DEV

CK = Path("results/focused_internal/ck")
OUT = Path("results/focused_internal/cmr_main_ref_p160.json")

DOMCFG = [
    # dom, ckdir, file, T, B, RT
    ("yelp18", "p160_s0", "best_content_i2i_s0.pt", 0.2, 512, 0.2),
    ("yelp18", "p160_s1", "best_content_i2i_s1.pt", 0.2, 512, 0.2),
    ("mind",   "p160m_s0_content_i2i_s0", "best.pt", 0.1, 512, 0.1),
    ("mind",   "p160m_s1_content_i2i_s1", "best.pt", 0.1, 512, 0.1),
]

rows = []
for dom, ckdir, f, T, B, RT in DOMCFG:
    dcfg = DataConfig(domain=dom, recent_len=10, bank_max=B)
    _, _, test, vocab = load_all(dcfg, seed=0)
    basis = torch.load(Path("data") / dom / ("content.pt" if dom == "mind"
                                              else "content_i2i.pt"),
                       map_location="cpu").to(DEV, dtype=torch.float32)
    m = MemorySASRec(vocab, d_model=128, n_heads=2, n_layers=2,
                     ffn_dim=256, dropout=0.1, strategy="content",
                     bank_max=B, temperature=T, content_features=basis,
                     gate_init=0.9, retriever_tau=RT).to(DEV)
    m.load_state_dict(torch.load(CK / ckdir / f, map_location=DEV,
                                 weights_only=False))
    r = multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512)
    rows.append({"dom": dom, "seed": ckdir[-1], "hr@10": round(r["hr@10"], 4),
                 "ndcg@10": round(r["ndcg@10"], 4),
                 "mrr@10": round(r["mrr@10"], 4)})
    print(f"{dom} s{ckdir[-1]}: HR={r['hr@10']:.4f} NDCG={r['ndcg@10']:.4f} "
          f"MRR={r['mrr@10']:.4f}", flush=True)
    del m
OUT.write_text(json.dumps(rows, indent=2))
print("WROTE", OUT)

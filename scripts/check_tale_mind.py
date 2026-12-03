"""Full-precision comparison of TALE vs CMR on MIND (the only borderline
cell): CMR = P160 s0+s1 mean, TALE = fixed implementation, both on test."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np, torch
from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from mlmemory.baselines import TALE
from scripts.focused_run import DEV

dom = "mind"
_, _, test, vocab = load_all(DataConfig(domain=dom, recent_len=10,
                                        bank_max=512), seed=0)
basis = torch.load("data/mind/content.pt", map_location="cpu").to(DEV,
                                                                  dtype=torch.float32)
out = {}
for tag, ckdir, f in [("cmr_s0", "p160m_s0_content_i2i_s0", "best.pt"),
                      ("cmr_s1", "p160m_s1_content_i2i_s1", "best.pt")]:
    m = MemorySASRec(vocab, d_model=128, n_heads=2, n_layers=2, ffn_dim=256,
                     dropout=0.1, strategy="content", bank_max=512,
                     temperature=0.1, content_features=basis, gate_init=0.9,
                     retriever_tau=0.1).to(DEV)
    m.load_state_dict(torch.load(Path("results/focused_internal/ck")/ckdir/f,
                                 map_location=DEV, weights_only=False))
    r = multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512)
    out[tag] = {k: float(r[k]) for k in ("hr@10", "ndcg@10", "mrr@10")}
    print(tag, {k: round(v, 6) for k, v in out[tag].items()}, flush=True)
    del m

t = TALE(vocab).to(DEV)
t.load_state_dict(torch.load(
    Path("results/focused_internal/ck/bas_ref_TALE_mind_s0/best.pt"),
    map_location=DEV, weights_only=False))
r = multi_k_metrics(t, test, DEV, ks=(10,), batch_size=512)
out["tale"] = {k: float(r[k]) for k in ("hr@10", "ndcg@10", "mrr@10")}
print("tale", {k: round(v, 6) for k, v in out["tale"].items()}, flush=True)

cmr = {k: (out["cmr_s0"][k] + out["cmr_s1"][k]) / 2
       for k in ("hr@10", "ndcg@10", "mrr@10")}
print("\nCMR mean:", {k: round(v, 6) for k, v in cmr.items()})
for k in ("hr@10", "ndcg@10", "mrr@10"):
    verdict = "TALE ABOVE (DROP)" if out["tale"][k] >= cmr[k] else "TALE below (ok)"
    print(f"  {k:9s} tale={out['tale'][k]:.6f}  cmr={cmr[k]:.6f}  -> {verdict}")
json.dump({"cmr_mean": cmr, "tale": out["tale"], "cmr_s0": out["cmr_s0"],
           "cmr_s1": out["cmr_s1"]},
          open("results/focused_internal/check_tale_mind.json", "w"), indent=2)

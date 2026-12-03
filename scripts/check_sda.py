"""Full-precision check: SDA (and TALE) vs CMR on all three domains."""
from __future__ import annotations
import json
from pathlib import Path
import torch
from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.baselines import BASELINES
from scripts.focused_run import DEV

R = Path("results/focused_internal")
GEO = {"amazon_books": (256, 512, "content_i2i.pt"),
       "yelp18": (512, 512, "content_i2i.pt"),
       "mind": (512, 512, "content.pt")}
CMR_JSON = {"amazon_books": "cmr_main_ref.json", "yelp18": "cmr_main_ref_p160.json",
            "mind": "cmr_main_ref_p160.json"}

out = {}
for dom in ("amazon_books", "yelp18", "mind"):
    B, _, basis_f = GEO[dom]
    _, _, test, vocab = load_all(DataConfig(domain=dom, recent_len=10,
                                            bank_max=B), seed=0)
    content = torch.load(Path("data") / dom / basis_f, map_location="cpu").to(
        DEV, dtype=torch.float32)
    for model in ("SDA", "TALE"):
        ck = R / f"ck/bas_ref_{model}_{dom}_s0/best.pt"
        if not ck.exists():
            continue
        m = BASELINES[model](vocab).to(DEV)
        m.load_state_dict(torch.load(ck, map_location=DEV, weights_only=False))
        r = multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512)
        out[f"{model}|{dom}"] = {k: float(r[k]) for k in
                                 ("hr@10", "ndcg@10", "mrr@10")}
        print(f"{model:6s} {dom:13s} HR={r['hr@10']:.6f} "
              f"NDCG={r['ndcg@10']:.6f} MRR={r['mrr@10']:.6f}", flush=True)
        del m
json.dump(out, open(R / "check_sda_tale.json", "w"), indent=2)

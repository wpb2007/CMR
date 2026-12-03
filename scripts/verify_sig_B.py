"""Option B verification: re-evaluate every checkpoint (books + yelp),
recompute HR/NDCG/MRR@10 from the test split, compare with the stored
JSON values, and run paired tests (CMR vs each method) on per-sample
arrays.

This is the ONLY source used for the final table numbers -- nothing is
copied from JSON without a checkpoint re-evaluation match.

Output: results/focused_internal/verify_sig_B.json
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from scipy import stats

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from mlmemory.baselines import BASELINES
from scripts.focused_run import DEV

R = Path("results/focused_internal")
CK = R / "ck"
METRICS = ["hr@10", "ndcg@10", "mrr@10"]
EXTRA = ["hr@5", "ndcg@5", "mrr@5"]
ALL = METRICS + EXTRA
GEO = {"amazon_books": dict(B=256), "yelp18": dict(B=512)}
BASES = ["SASRec", "GRU4Rec", "BERT4Rec", "STAMP",
         "TALE", "TASIF", "SDA", "StreamSR",
         "FDSA", "FMLPRec", "CL4SRec", "STOSA", "SINE", "DuoRec",
         "SRGNN", "SimGCL", "TiSASRec", "M2LR", "TiRec"]


def load_cmr(dom):
    if dom == "amazon_books":
        ckdir, f, T, RT, g = "main_amazon_books_cmr_i2i_s0", "best.pt", 0.3, 0.2, 0.9
    else:
        ckdir, f, T, RT, g = "p160_s0", "best_content_i2i_s0.pt", 0.2, 0.2, 0.9
    B = GEO[dom]["B"]
    d = DataConfig(domain=dom, recent_len=10, bank_max=B)
    _, _, test, vocab = load_all(d, seed=0)
    basis = torch.load(Path("data") / dom / "content_i2i.pt",
                       map_location="cpu").to(DEV, dtype=torch.float32)
    m = MemorySASRec(vocab, d_model=128, n_heads=2, n_layers=2, ffn_dim=256,
                     dropout=0.1, strategy="content", bank_max=B,
                     temperature=T, content_features=basis, gate_init=g,
                     retriever_tau=RT).to(DEV)
    m.load_state_dict(torch.load(CK / ckdir / f, map_location=DEV,
                                 weights_only=False))
    return m, test, vocab, f"{ckdir}/{f}"


def load_base(dom, name, vocab):
    p = CK / f"bas_ref_{name}_{dom}_s0" / "best.pt"
    if name in ("FDSA", "SimDiffRec"):
        content = torch.load(Path("data") / dom / "content_i2i.pt",
                             map_location="cpu").to(DEV, dtype=torch.float32)
        m = BASELINES[name](vocab, content_features=content).to(DEV)
    else:
        m = BASELINES[name](vocab).to(DEV)
    m.load_state_dict(torch.load(p, map_location=DEV, weights_only=False))
    return m, str(p)


def arrs(m, test):
    r = multi_k_metrics(m, test, DEV, ks=(5, 10), batch_size=512,
                        return_arrays=True)
    return {k: np.asarray(r[f"{k}_arr"], dtype=float) for k in ALL}


def paired(a, b):
    """a = baseline array, b = CMR array (paired per sample)."""
    d = b - a
    nz = d != 0
    p = float(stats.ttest_rel(b, a)[1])
    wp = (float(stats.wilcoxon(b[nz], a[nz])[1]) if int(nz.sum()) > 1
          else 1.0)
    return {"delta": float(d.mean()), "p_t": p, "p_w": wp,
            "win": int((d > 0).sum()), "lose": int((d < 0).sum()),
            "n": int(len(d))}


def stored(dom, name):
    p = R / f"bas_ref_{dom}.json"
    if p.exists():
        for r in json.load(open(p)):
            if r["model"] == name:
                return [r["hr@10"], r["ndcg@10"], r["mrr@10"]]
    return None


def main():
    out = {"cmr": {}, "rows": {}, "sig": {}, "mismatch": []}
    for dom in ("amazon_books", "yelp18"):
        print(f"\n===== {dom} =====", flush=True)
        m, test, vocab, src = load_cmr(dom)
        ca = arrs(m, test)
        cmr_mean = {k: float(ca[k].mean()) for k in ALL}
        out["cmr"][dom] = {"mean": cmr_mean, "n": len(ca["hr@10"]),
                           "ckpt": src}
        print(f"CMR  {cmr_mean}  (n={len(ca['hr@10'])})", flush=True)
        del m
        torch.cuda.empty_cache()
        for name in BASES:
            mb, src = load_base(dom, name, vocab)
            ba = arrs(mb, test)
            mean = {k: float(ba[k].mean()) for k in ALL}
            out["rows"].setdefault(name, {})[dom] = {
                "mean": mean, "ckpt": src}
            out["sig"].setdefault(name, {})[dom] = {
                k: paired(ba[k], ca[k]) for k in ALL}
            st = stored(dom, name)
            got = [round(mean[k], 4) for k in METRICS]
            tag = "OK"
            if st is not None and st != got:
                tag = f"MISMATCH json={st}"
                out["mismatch"].append({"dom": dom, "model": name,
                                        "json": st, "recomputed": got})
            print(f"  {name:9s} {got}  HR@5={mean['hr@5']:.4f}  {tag}",
                  flush=True)
            del mb, ba
            torch.cuda.empty_cache()
    (R / "verify_sig_B.json").write_text(
        json.dumps(out, indent=2, default=float))
    print("\nMISMATCHES:", len(out["mismatch"]))
    for x in out["mismatch"]:
        print("  ", x)
    print("WROTE verify_sig_B.json")


if __name__ == "__main__":
    main()

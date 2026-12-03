"""Re-score MAIN-TABLE checkpoints with HR@10 / NDCG@10 / MRR@10.

Why re-score instead of re-training: HR@10 was already produced by the
run scripts (and is quoted in the paper), but MRR@10 did not exist in
`multi_k_metrics` at the time.  Every row below points at the exact
checkpoint that produced the published HR@10, so the HR@10 recomputed
here must match the JSON value -- a mismatch aborts the run (no silent
drift).

Every row is (domain, ckpt, cfg) with cfg EXACTLY the training cfg.
Output: results/focused_internal/main_table_rows.json (append-safe).
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from scripts.focused_run import DEV

CK = "results/focused_internal/ck"
OUT = Path("results/focused_internal/main_table_rows.json")

# ---------------------------------------------------------------- books
BOOKS_H = dict(B=256, R=10, g_init=0.9, T=0.3, RT=0.2, n_layers=2,
               dropout=0.1, AG=False)
# ---------------------------------------------------------------- yelp
YELP_P160 = dict(B=512, R=10, g_init=0.9, T=0.2, RT=0.2, n_layers=2,
                 dropout=0.1, AG=False)

CMR_ROWS = {
    # name              domain          ckpt dir                                  cfg       strategy  expect_hr10
    "CMR-i2i/books":   ("amazon_books", f"{CK}/main_amazon_books_cmr_i2i_s0",      BOOKS_H, "content", 0.0351),
    "CMR-random/books":("amazon_books", f"{CK}/closure_abl_amazon_books_random_s0", BOOKS_H, "random",  0.0163),
    "CMR-none/books":  ("amazon_books", f"{CK}/closure_abl_amazon_books_none_s0",  BOOKS_H, "none",    0.0050),
    # yelp P160 models live in ck/p160_s0 (p160_yelp.py naming) -- the yelp
    # run overwrote the books models of the same dir, which is why books
    # needed a retrain into ck/main_*.
    "CMR-i2i/yelp":    ("yelp18",       f"{CK}/p160_s0",  YELP_P160, "content", 0.0190),
    "CMR-random/yelp": ("yelp18",       f"{CK}/p160_s0",  YELP_P160, "random",  0.0105),
    "CMR-none/yelp":   ("yelp18",       f"{CK}/p160_s0",  YELP_P160, "none",    0.0073),
}
# per-row checkpoint filename (default best.pt)
CKFILE = {"CMR-i2i/yelp": "best_content_i2i_s0.pt",
          "CMR-random/yelp": "best_random_s0.pt",
          "CMR-none/yelp": "best_none_s0.pt"}


def build(dom, cfg, strategy, vocab, basis_path):
    basis = None
    if strategy == "content":
        basis = torch.load(Path(basis_path), map_location="cpu").to(
            DEV, dtype=torch.float32)
    return MemorySASRec(
        vocab, d_model=128, n_heads=2, n_layers=cfg["n_layers"],
        ffn_dim=256, dropout=cfg["dropout"], strategy=strategy,
        bank_max=cfg["B"], temperature=cfg["T"],
        content_features=basis, gate_init=cfg["g_init"],
        adaptive_gate=cfg["AG"], retriever_tau=cfg["RT"]).to(DEV)


def eval_row(name, dom, ckdir, cfg, strategy, expect):
    dcfg = DataConfig(domain=dom, recent_len=cfg["R"], bank_max=cfg["B"])
    _, _, test, vocab = load_all(dcfg, seed=0)
    basis_path = Path("data") / dom / ("content_i2i.pt")
    m = build(dom, cfg, strategy, vocab, basis_path)
    state = torch.load(Path(ckdir) / CKFILE.get(name, "best.pt"),
                       map_location=DEV, weights_only=False)
    m.load_state_dict(state)
    r = multi_k_metrics(m, test, DEV, ks=(5, 10, 20), batch_size=512)
    hr = r["hr@10"]
    ok = abs(hr - expect) <= 1e-4
    rec = {"name": name, "domain": dom, "ckpt": ckdir,
           "strategy": strategy, "cfg": cfg,
           "hr@10": round(hr, 4), "ndcg@10": round(r["ndcg@10"], 4),
           "mrr@10": round(r["mrr@10"], 4),
           "hr@5": round(r["hr@5"], 4), "ndcg@5": round(r["ndcg@5"], 4),
           "mrr@5": round(r["mrr@5"], 4),
           "hr@20": round(r["hr@20"], 4), "ndcg@20": round(r["ndcg@20"], 4),
           "mrr@20": round(r["mrr@20"], 4),
           "expected_hr@10": expect, "hr_match": bool(ok)}
    print(f"  {name:18s} HR@10={hr:.4f} (expect {expect:.4f} "
          f"{'OK' if ok else 'MISMATCH'})  NDCG@10={r['ndcg@10']:.4f}  "
          f"MRR@10={r['mrr@10']:.4f}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=",".join(CMR_ROWS))
    args = ap.parse_args()
    done = {}
    if OUT.exists():
        for r in json.load(open(OUT)):
            done[r["name"]] = r
    bad = []
    for name in args.rows.split(","):
        if name in done:
            print(f"  {name:18s} already done")
            continue
        dom, ckdir, cfg, strategy, expect = CMR_ROWS[name]
        rec = eval_row(name, dom, ckdir, cfg, strategy, expect)
        if not rec["hr_match"]:
            bad.append(name)
        done[name] = rec
        OUT.write_text(json.dumps(list(done.values()), indent=2,
                                  default=float))
    if bad:
        raise SystemExit(f"HR@10 MISMATCH on {bad} -- checkpoint does not "
                         f"reproduce the published number, investigate.")
    print("MAIN EVAL DONE")


if __name__ == "__main__":
    main()

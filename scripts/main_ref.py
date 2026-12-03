"""Train one named MAIN-TABLE row to a collision-free checkpoint dir.

Needed because the books CMR-i2i checkpoint behind the published 0.0351
was overwritten by later sweeps (every closure run reused
ck/closure_amazon_books_<tag>_s0).  This script retrains the exact same
config with the exact same seed, saves under ck/main_<domain>_<name>_s<seed>
(never reused by the closure drivers), and reports HR@10/NDCG@10/MRR@10
plus a drift check against the published HR@10.

Usage:
  python -m scripts.main_ref --domain amazon_books --name cmr_i2i \
      --expect 0.0351
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from scripts.focused_run import DEV

# the exact H full-optimal base (closure_bases_override.json / joint_books_H)
BOOKS_H = dict(B=256, R=10, g_init=0.9, T=0.3, RT=0.2,
               n_layers=2, dropout=0.1, AG=False,
               epochs=160, patience=10, lr=0.0005, bs=1024)
YELP_P160 = dict(B=512, R=10, g_init=0.9, T=0.2, RT=0.2,
                 n_layers=2, dropout=0.1, AG=False,
                 epochs=160, patience=10, lr=0.0005, bs=1024)
BASES = {"amazon_books": BOOKS_H, "yelp18": YELP_P160}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=list(BASES))
    ap.add_argument("--name", required=True)
    ap.add_argument("--strategy", default="content")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expect", type=float, default=None,
                    help="published HR@10 for a drift check")
    args = ap.parse_args()
    dom, c = args.domain, BASES[args.domain]
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    basis = None
    if args.strategy == "content":
        basis = torch.load(Path("data") / dom / "content_i2i.pt",
                           map_location="cpu").to(DEV, dtype=torch.float32)
    dcfg = DataConfig(domain=dom, recent_len=c["R"], bank_max=c["B"])
    train, val, test, vocab = load_all(dcfg, seed=0)
    m = MemorySASRec(
        vocab, d_model=128, n_heads=2, n_layers=c["n_layers"],
        ffn_dim=256, dropout=c["dropout"], strategy=args.strategy,
        bank_max=c["B"], temperature=c["T"], content_features=basis,
        gate_init=c["g_init"], adaptive_gate=c["AG"],
        retriever_tau=c["RT"]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=c["lr"])
    ckdir = Path(f"results/focused_internal/ck/main_{dom}_{args.name}_s{args.seed}")
    ckdir.mkdir(parents=True, exist_ok=True)
    best, best_ep = -1.0, -1
    t0 = time.time()
    for ep in range(1, c["epochs"] + 1):
        m.train()
        rng = np.random.default_rng(args.seed + ep)
        idx = list(range(len(train))); rng.shuffle(idx)
        for i in range(0, len(idx), c["bs"]):
            b = [train[j] for j in idx[i:i + c["bs"]]]
            ctx = torch.stack([s.context for s in b]).to(DEV)
            bank = torch.stack([s.bank for s in b]).to(DEV)
            bm = torch.stack([s.bank_mask for s in b]).to(DEV)
            tgt = torch.tensor([s.target for s in b], dtype=torch.long).to(DEV)
            opt.zero_grad()
            m.next_item_loss(ctx, bank, bm, tgt).backward()
            opt.step()
        vhr = multi_k_metrics(m, val, DEV, ks=(10,), batch_size=512)["hr@10"]
        if vhr > best:
            best, best_ep = vhr, ep
            torch.save(m.state_dict(), ckdir / "best.pt")
        if ep - best_ep >= c["patience"] and ep > 8:
            break
        if ep % 20 == 0:
            print(f"  [{dom}/{args.name}] ep{ep} val={vhr:.4f} "
                  f"best_ep={best_ep} ({time.time()-t0:.0f}s)", flush=True)
    m.load_state_dict(torch.load(ckdir / "best.pt", map_location=DEV,
                                 weights_only=False))
    r = multi_k_metrics(m, test, DEV, ks=(5, 10, 20), batch_size=512)
    gate = float(m.mem_gate.sigmoid().item()) if m.mem_gate is not None else 0.0
    rec = {"name": args.name, "domain": dom, "ckpt": str(ckdir),
           "strategy": args.strategy, "cfg": c, "seed": args.seed,
           "val_best_ep": best_ep, "gate": round(gate, 3),
           "hr@10": round(r["hr@10"], 4), "ndcg@10": round(r["ndcg@10"], 4),
           "mrr@10": round(r["mrr@10"], 4), "hr@5": round(r["hr@5"], 4),
           "ndcg@5": round(r["ndcg@5"], 4), "mrr@5": round(r["mrr@5"], 4),
           "hr@20": round(r["hr@20"], 4), "ndcg@20": round(r["ndcg@20"], 4),
           "mrr@20": round(r["mrr@20"], 4),
           "expect_hr@10": args.expect, "secs": round(time.time() - t0)}
    out = Path("results/focused_internal/main_retrain.json")
    rows = json.load(open(out)) if out.exists() else []
    rows = [x for x in rows if not (x["name"] == args.name
                                    and x["domain"] == dom
                                    and x["seed"] == args.seed)] + [rec]
    out.write_text(json.dumps(rows, indent=2, default=float))
    print(f"\n{dom}/{args.name}: HR@10={r['hr@10']:.4f} "
          f"NDCG@10={r['ndcg@10']:.4f} MRR@10={r['mrr@10']:.4f} "
          f"(expect {args.expect}, val ep {best_ep}, gate {gate:.2f})")
    if args.expect is not None and abs(r["hr@10"] - args.expect) > 0.0005:
        print(f"WARNING: retrain drifted from published {args.expect} "
              f"by {r['hr@10']-args.expect:+.4f}")


if __name__ == "__main__":
    main()

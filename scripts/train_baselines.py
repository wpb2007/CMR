"""Train + evaluate every main-table baseline under the CMR protocol.

Same data (LCF, left-padded R-item context), same full-vocabulary
softmax, same val-HR@10 early stopping, same 160-epoch cap and patience
10 as the CMR P160/H runs, same seed.  Baselines do not use the memory
bank, but the loader is configured with the domain's B/R so the
evaluation sets are character-for-character the CMR ones.

Output: results/focused_internal/main_baselines.json (append-safe).
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.baselines import BASELINES
from scripts.focused_run import DEV

# protocol per domain = the CMR cell it is compared against
PROTO = {
    "amazon_books": dict(B=256, R=3, lr=0.0005, bs=1024,
                         content="data/amazon_books/content_i2i.pt"),
    "yelp18":       dict(B=512, R=3, lr=0.0005, bs=1024,
                         content="data/yelp18/content_i2i.pt"),
}
OUT = Path("results/focused_internal/main_baselines_v3.json")


def build(name, vocab, dom, content):
    if name == "SimDiffRec":
        return BASELINES[name](vocab, content_features=content).to(DEV)
    return BASELINES[name](vocab).to(DEV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=list(PROTO))
    ap.add_argument("--models", default=",".join(BASELINES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--init", type=float, default=0.02)
    ap.add_argument("--R", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dom, p = args.domain, dict(PROTO[args.domain])
    global OUT
    if args.out:
        OUT = Path(args.out)
    if args.R is not None:
        p["R"] = args.R
    content = torch.load(Path(p["content"]), map_location="cpu").to(
        DEV, dtype=torch.float32)
    dcfg = DataConfig(domain=dom, recent_len=p["R"], bank_max=p["B"])
    train, val, test, vocab = load_all(dcfg, seed=0)
    print(f"\n##### BASELINES {dom} train={len(train)} val={len(val)} "
          f"test={len(test)} vocab={vocab}", flush=True)
    done = {}
    if OUT.exists():
        for r in json.load(open(OUT)):
            done[(r["model"], r["domain"], r["seed"], r.get("R"))] = r
    for name in args.models.split(","):
        key = (name, dom, args.seed, p["R"])
        if key in done:
            print(f"  [{dom}] {name:11s} already done "
                  f"{done[key]['hr@10']}", flush=True)
            continue
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        m = build(name, vocab, dom, content)
        with torch.no_grad():                      # standard init (11-05)
            m.embedding.weight.normal_(0, args.init)
            m.embedding.weight[0].zero_()
        opt = torch.optim.Adam(m.parameters(), lr=p["lr"])
        ckdir = Path(f"results/focused_internal/ck/base_{name}_{dom}_s{args.seed}")
        ckdir.mkdir(parents=True, exist_ok=True)
        best, best_ep = -1.0, -1
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            m.train()
            rng = np.random.default_rng(args.seed + ep)
            idx = list(range(len(train))); rng.shuffle(idx)
            for i in range(0, len(idx), p["bs"]):
                b = [train[j] for j in idx[i:i + p["bs"]]]
                ctx = torch.stack([s.context for s in b]).to(DEV)
                bank = torch.stack([s.bank for s in b]).to(DEV)
                bm = torch.stack([s.bank_mask for s in b]).to(DEV)
                tgt = torch.tensor([s.target for s in b],
                                   dtype=torch.long).to(DEV)
                opt.zero_grad()
                m.next_item_loss(ctx, bank, bm, tgt).backward()
                opt.step()
            vhr = multi_k_metrics(m, val, DEV, ks=(10,),
                                  batch_size=512)["hr@10"]
            if vhr > best:
                best, best_ep = vhr, ep
                torch.save(m.state_dict(), ckdir / "best.pt")
            if ep - best_ep >= args.patience and ep > 8:
                break
            if ep % 20 == 0:
                print(f"    [{dom}/{name}] ep{ep} val={vhr:.4f} "
                      f"best_ep={best_ep} ({time.time()-t0:.0f}s)", flush=True)
        m.load_state_dict(torch.load(ckdir / "best.pt", map_location=DEV,
                                     weights_only=False))
        r = multi_k_metrics(m, test, DEV, ks=(5, 10, 20), batch_size=512)
        rec = {"model": name, "domain": dom, "seed": args.seed,
               "R": p["R"], "init": args.init,
               "ckpt": str(ckdir), "val_best_ep": best_ep,
               "hr@10": round(r["hr@10"], 4),
               "ndcg@10": round(r["ndcg@10"], 4),
               "mrr@10": round(r["mrr@10"], 4),
               "hr@5": round(r["hr@5"], 4),
               "ndcg@5": round(r["ndcg@5"], 4),
               "mrr@5": round(r["mrr@5"], 4),
               "hr@20": round(r["hr@20"], 4),
               "ndcg@20": round(r["ndcg@20"], 4),
               "mrr@20": round(r["mrr@20"], 4),
               "secs": round(time.time() - t0)}
        done[key] = rec
        OUT.write_text(json.dumps([v for v in done.values()], indent=2,
                                  default=float))
        print(f"  [{dom}] {name:11s} HR@10={rec['hr@10']:.4f} "
              f"NDCG@10={rec['ndcg@10']:.4f} MRR@10={rec['mrr@10']:.4f} "
              f"(val ep {best_ep}, {rec['secs']}s)", flush=True)
        del m
        torch.cuda.empty_cache()
    print(f"BASELINES {dom} DONE")


if __name__ == "__main__":
    main()

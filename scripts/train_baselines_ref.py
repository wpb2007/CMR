"""OLD-PROTOCOL baselines for the main table (all 3 datasets).

Frozen protocol (user: "定死旧协议"):
  * codebase-default embedding init (N(0,1)) -- no init patching
  * R=10 short window, per-domain geometry:
      amazon_books: B=512 lr=5e-4 bs=1024 i2i basis
      yelp18:       B=512 lr=5e-4 bs=1024 i2i basis
      mind:         B=512 lr=1e-3 bs=256  LLM2Vec basis
  * 160ep cap, patience 10, val-HR@10 early stop, seed 0
  * same LCF data / full-vocab softmax / test split as the CMR P160 runs
Checkpoints: ck/bas_ref_<Model>_<domain>_s0 (new dir, no collision).
Output: results/focused_internal/bas_ref_<domain>.json (append-safe).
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

GEO = {
    "amazon_books": dict(B=256, lr=0.0005, bs=1024, basis="content_i2i.pt"),
    "yelp18":       dict(B=512, lr=0.0005, bs=1024, basis="content_i2i.pt"),
    "mind":         dict(B=512, lr=0.001,  bs=256,  basis="content.pt"),
}
EPOCHS, PATIENCE, R = 160, 10, 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=list(GEO))
    ap.add_argument("--models", default=",".join(BASELINES))
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--out", default=None,
                    help="override output JSON (parallel runs: one file/model)")
    ap.add_argument("--skip-done", action="store_true")
    args = ap.parse_args()
    dom, g = args.domain, GEO[args.domain]
    content = torch.load(Path("data") / dom / g["basis"],
                         map_location="cpu").to(DEV, dtype=torch.float32)
    train, val, test, vocab = load_all(
        DataConfig(domain=dom, recent_len=R, bank_max=g["B"]), seed=0)
    out = Path(args.out or f"results/focused_internal/bas_ref_{dom}.json")
    done = {}
    if out.exists():
        for r in json.load(open(out)):
            done[r["model"]] = r
    print(f"\n##### BAS-REF {dom} R={R} B={g['B']} train={len(train)} "
          f"test={len(test)}", flush=True)
    for name in args.models.split(","):
        if args.skip_done and name in done:
            print(f"  [{dom}] {name:11s} already done {done[name]['hr@10']}",
                  flush=True)
            continue
        torch.manual_seed(0); np.random.seed(0)
        if name in ("SimDiffRec", "FDSA"):
            m = BASELINES[name](vocab, content_features=content).to(DEV)
        elif name == "SAPID":
            pop = torch.zeros(vocab)
            for s_ in train:
                for it in s_.context.tolist():
                    if it > 0:
                        pop[it] += 1
                for it in s_.bank[s_.bank_mask].tolist():
                    if it > 0:
                        pop[it] += 1
            m = BASELINES[name](vocab, item_pop=pop).to(DEV)
        else:
            m = BASELINES[name](vocab).to(DEV)
        opt = torch.optim.Adam(m.parameters(), lr=(args.lr or g["lr"]))
        ckdir = Path(f"results/focused_internal/ck/bas_ref_{name}_{dom}_s0")
        ckdir.mkdir(parents=True, exist_ok=True)
        best, best_ep = -1.0, -1
        t0 = time.time()
        for ep in range(1, EPOCHS + 1):
            m.train()
            rng = np.random.default_rng(ep)
            idx = list(range(len(train))); rng.shuffle(idx)
            for i in range(0, len(idx), g["bs"]):
                b = [train[j] for j in idx[i:i + g["bs"]]]
                ctx = torch.stack([s.context for s in b]).to(DEV)
                tgt = torch.tensor([s.target for s in b],
                                   dtype=torch.long).to(DEV)
                opt.zero_grad()
                m.next_item_loss(ctx, None, None, tgt).backward()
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
                      f"best_ep={best_ep} ({time.time()-t0:.0f}s)",
                      flush=True)
        m.load_state_dict(torch.load(ckdir / "best.pt", map_location=DEV,
                                     weights_only=False))
        r = multi_k_metrics(m, test, DEV, ks=(5, 10, 20), batch_size=512)
        rec = {"model": name, "domain": dom, "R": R, "B": g["B"], "patience": args.patience,
               "val_best_ep": best_ep, "ckpt": str(ckdir),
               "hr@10": round(r["hr@10"], 4),
               "ndcg@10": round(r["ndcg@10"], 4),
               "mrr@10": round(r["mrr@10"], 4)}
        done[name] = rec
        out.write_text(json.dumps(list(done.values()), indent=2,
                                  default=float))
        print(f"  [{dom}] {name:11s} HR@10={rec['hr@10']:.4f} "
              f"NDCG@10={rec['ndcg@10']:.4f} MRR@10={rec['mrr@10']:.4f} "
              f"(ep {best_ep}, {time.time()-t0:.0f}s)", flush=True)
        del m
        torch.cuda.empty_cache()
    print(f"BAS-REF {dom} DONE")


if __name__ == "__main__":
    main()

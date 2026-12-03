"""Train one row of the NEW main protocol (R=3 short window, standard init).

Protocol decided 2026-11-05 after the diagnostics:
  * embedding init N(0, 0.02)  (the codebase default N(0,1) cripples every
    plain-transformer baseline: SASRec 0.0052 -> 0.0422 on books)
  * context window R=3 (the memory bank only carries incremental signal
    when the window is short: R=2 +8.4%, R=3 +3.2%, R=5 +1.4%, R=10 -1.2%)
  * memory model v3 (content-based SELECTION over the bank, scoring in the
    learned ID space), 160 epochs, patience 10, val-HR@10 early stop

Writes to a collision-free checkpoint dir and an append-safe JSON.

  python -m scripts.train_main_v3 --domain amazon_books --name cmr_i2i \
      --strategy content --epochs 160
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model_v2 import MemorySASRecV3
from scripts.focused_run import DEV

PROTO = dict(B=256, T=0.3, g=0.9, R=3, lr=0.0005, bs=1024, RT=0.2)
OUT = Path("results/focused_internal/main_v3.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="amazon_books")
    ap.add_argument("--name", required=True)
    ap.add_argument("--strategy", default="content",
                    choices=["content", "none"])
    ap.add_argument("--T", type=float, default=PROTO["T"])
    ap.add_argument("--g", type=float, default=PROTO["g"])
    ap.add_argument("--R", type=int, default=PROTO["R"])
    ap.add_argument("--B", type=int, default=PROTO["B"])
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--init", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--uniform_w", action="store_true")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.1)
    args = ap.parse_args()
    dom = args.domain
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    basis = torch.load(Path("data") / dom / "content_i2i.pt",
                       map_location="cpu").to(DEV, dtype=torch.float32)
    train, val, test, vocab = load_all(
        DataConfig(domain=dom, recent_len=args.R, bank_max=args.B), seed=0)
    m = MemorySASRecV3(vocab, strategy=args.strategy, bank_max=args.B,
                       temperature=args.T, content_features=basis,
                       gate_init=args.g, retriever_tau=PROTO["RT"],
                       uniform_w=args.uniform_w,
                       n_layers=args.layers,
                       dropout=args.dropout).to(DEV)
    with torch.no_grad():
        m.embedding.weight.normal_(0, args.init)
        m.embedding.weight[0].zero_()
    opt = torch.optim.Adam(m.parameters(), lr=PROTO["lr"])
    ckdir = Path(f"results/focused_internal/ck/main3_{dom}_{args.name}"
                 f"_s{args.seed}")
    ckdir.mkdir(parents=True, exist_ok=True)
    best, best_ep = -1.0, -1
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        m.train()
        rng = np.random.default_rng(args.seed + ep)
        idx = list(range(len(train))); rng.shuffle(idx)
        for i in range(0, len(idx), PROTO["bs"]):
            b = [train[j] for j in idx[i:i + PROTO["bs"]]]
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
        if ep - best_ep >= args.patience and ep > 8:
            break
        if ep % 20 == 0:
            print(f"  [{args.name}] ep{ep} val={vhr:.4f} best_ep={best_ep} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    m.load_state_dict(torch.load(ckdir / "best.pt", map_location=DEV,
                                 weights_only=False))
    r = multi_k_metrics(m, test, DEV, ks=(5, 10, 20), batch_size=512)
    gate = (float(torch.sigmoid(m.mem_gate).item())
            if args.strategy == "content" else 0.0)
    rec = {"name": args.name, "domain": dom, "strategy": args.strategy,
           "cfg": {"T": args.T, "g": args.g, "R": args.R, "B": args.B,
                   "init": args.init, "uniform_w": args.uniform_w,
                   "layers": args.layers, "dropout": args.dropout,
                   "epochs": args.epochs},
           "seed": args.seed, "ckpt": str(ckdir), "val_best_ep": best_ep,
           "gate": round(gate, 3),
           "hr@10": round(r["hr@10"], 4), "ndcg@10": round(r["ndcg@10"], 4),
           "mrr@10": round(r["mrr@10"], 4), "hr@5": round(r["hr@5"], 4),
           "ndcg@5": round(r["ndcg@5"], 4), "mrr@5": round(r["mrr@5"], 4),
           "hr@20": round(r["hr@20"], 4), "ndcg@20": round(r["ndcg@20"], 4),
           "mrr@20": round(r["mrr@20"], 4), "secs": round(time.time() - t0)}
    rows = json.load(open(OUT)) if OUT.exists() else []
    rows = [x for x in rows if not (x["name"] == args.name
                                    and x["domain"] == dom
                                    and x["seed"] == args.seed)] + [rec]
    OUT.write_text(json.dumps(rows, indent=2, default=float))
    print(f"[{dom}/{args.name}/s{args.seed}] HR@10={rec['hr@10']:.4f} "
          f"NDCG@10={rec['ndcg@10']:.4f} MRR@10={rec['mrr@10']:.4f} "
          f"(val ep {best_ep}, gate {gate:.2f}, {rec['secs']}s)")


if __name__ == "__main__":
    main()

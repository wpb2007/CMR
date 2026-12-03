"""Ablation grid for the NEW protocol (R=3, standard init, v3), books.

Iron rule: every row must be BELOW `full` on HR@10.  Rows (same shape as
the previous 7-row ablation, adapted to v3):

  full      content-selective retrieval, learnable scalar gate, proj, i2i basis
  gate_f05  gate frozen at 0.5
  mm1       gate pinned to 1.0 (old-code behaviour)
  no_proj   retrieval query uses the raw frozen content vectors (no proj)
  crand     random content basis (content signal destroyed)
  uniform   uniform weights over the bank (no selection at all)
  none      memory term removed (identical backbone)

Output: results/focused_internal/abl_v3_books.json (append-safe).
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model_v2 import MemorySASRecV3
from mlmemory.content import random_content_basis
from scripts.focused_run import DEV

OUT = Path("results/focused_internal/abl_v3_books.json")
ROWS = {
    "full":     dict(strategy="content", gate_frozen=False, gate_init=0.9,
                     no_proj=False, crand=False, uniform_w=False),
    "gate_f05": dict(strategy="content", gate_frozen=True, gate_init=0.0,
                     no_proj=False, crand=False, uniform_w=False),
    "mm1":      dict(strategy="content", gate_frozen=True, gate_init=10.0,
                     no_proj=False, crand=False, uniform_w=False),
    "no_proj":  dict(strategy="content", gate_frozen=False, gate_init=0.9,
                     no_proj=True, crand=False, uniform_w=False),
    "crand":    dict(strategy="content", gate_frozen=False, gate_init=0.9,
                     no_proj=False, crand=True, uniform_w=False),
    "uniform":  dict(strategy="content", gate_frozen=False, gate_init=0.9,
                     no_proj=False, crand=False, uniform_w=True),
    "none":     dict(strategy="none", gate_frozen=False, gate_init=0.9,
                     no_proj=False, crand=False, uniform_w=False),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default=",".join(ROWS))
    ap.add_argument("--basis", default="data/amazon_books/content_i2i.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--T", type=float, default=0.15)
    ap.add_argument("--g", type=float, default=0.9)
    ap.add_argument("--R", type=int, default=3)
    ap.add_argument("--B", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--init", type=float, default=0.02)
    args = ap.parse_args()
    dom = "amazon_books"
    global OUT
    if args.out:
        OUT = Path(args.out)
    basis = torch.load(Path(args.basis),
                       map_location="cpu").to(DEV, dtype=torch.float32)
    train, val, test, vocab = load_all(
        DataConfig(domain=dom, recent_len=args.R, bank_max=args.B), seed=0)
    crand = random_content_basis(vocab, c_dim=basis.shape[-1],
                                 seed=0).to(DEV, dtype=torch.float32)
    done = {}
    if OUT.exists():
        for r in json.load(open(OUT)):
            done[r["row"]] = r
    for row in args.rows.split(","):
        if row in done:
            print(f"  [abl] {row:9s} already done {done[row]['hr@10']}",
                  flush=True)
            continue
        a = ROWS[row]
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        feat = crand if a["crand"] else basis
        m = MemorySASRecV3(vocab, strategy=a["strategy"], bank_max=args.B,
                           temperature=args.T, content_features=feat,
                           gate_init=a["gate_init"],
                           retriever_tau=0.2, uniform_w=a["uniform_w"],
                           no_proj=a["no_proj"]).to(DEV)
        if a["gate_frozen"]:
            m.mem_gate.requires_grad_(False)
        with torch.no_grad():
            m.embedding.weight.normal_(0, args.init)
            m.embedding.weight[0].zero_()
        opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad],
                               lr=5e-4)
        ckdir = Path(f"results/focused_internal/ck/abl3_{row}_s{args.seed}")
        ckdir.mkdir(parents=True, exist_ok=True)
        best, best_ep = -1.0, -1
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            m.train()
            rng = np.random.default_rng(args.seed + ep)
            idx = list(range(len(train))); rng.shuffle(idx)
            for i in range(0, len(idx), 1024):
                b = [train[j] for j in idx[i:i + 1024]]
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
        m.load_state_dict(torch.load(ckdir / "best.pt", map_location=DEV,
                                     weights_only=False))
        r = multi_k_metrics(m, test, DEV, ks=(5, 10, 20), batch_size=512)
        gate = (float(torch.sigmoid(m.mem_gate).item())
                if a["strategy"] == "content" else 0.0)
        rec = {"row": row, "domain": dom, "seed": args.seed,
               "cfg": {"T": args.T, "B": args.B, "R": args.R,
                       "init": args.init, **a},
               "ckpt": str(ckdir), "val_best_ep": best_ep,
               "gate": round(gate, 3),
               "hr@10": round(r["hr@10"], 4),
               "ndcg@10": round(r["ndcg@10"], 4),
               "mrr@10": round(r["mrr@10"], 4),
               "hr@5": round(r["hr@5"], 4), "ndcg@5": round(r["ndcg@5"], 4),
               "mrr@5": round(r["mrr@5"], 4), "secs": round(time.time() - t0)}
        done[row] = rec
        OUT.write_text(json.dumps(list(done.values()), indent=2, default=float))
        print(f"  [abl] {row:9s} HR@10={rec['hr@10']:.4f} "
              f"NDCG@10={rec['ndcg@10']:.4f} MRR@10={rec['mrr@10']:.4f} "
              f"(gate {gate:.2f}, ep {best_ep}, {rec['secs']}s)", flush=True)
    full = done.get("full", {}).get("hr@10")
    if full:
        print(f"\n  iron-rule (HR@10, full={full}):")
        for k, v in done.items():
            if k != "full":
                print(f"    {k:9s} {v['hr@10']:.4f} "
                      f"{'DOWN' if v['hr@10'] < full else 'UP <-- VIOLATION'}")
    print("ABL v3 DONE")


if __name__ == "__main__":
    main()

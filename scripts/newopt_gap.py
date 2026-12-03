"""G73-base re-scan of 层数(n_layers 2/4) and Dropout(0.1/0.3).

The table-3 "层数" and "dropout" rows were historically anchored on the
gate_init=0.0 (g0=0.5) base (0.0152 books / 0.0131 yelp), while the other
five factor rows are anchored on the G73 tuned base (0.0170 / 0.0128).
This runner re-scans those two factors ON the G73 tuned base so the whole
table shares one baseline.

G73 tuned base (fixed for every row below):
    i2i content basis, R=10, B=512, gate_init=0.9 (g0~0.73), T=0.2,
    lr=5e-4, bs=1024, 40ep patience5, seed s0.
Rows (only ONE factor moves; the other is held at base):
    G73_ref  : n_layers=2, dropout=0.1      <- baseline, must reproduce 0.0170/0.0128
    L4_G73   : n_layers=4, dropout=0.1      <- 层数=4 leg (dropout held 0.1)
    D30_G73  : n_layers=2, dropout=0.3      <- dropout=0.3 leg (layers held 2)
Output: results/focused_internal/gap_grid_<dom>.json (append-safe).
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from scripts.focused_run import GEO, DEV

# G73 tuned base, per domain (matches internal_sweep geometry + gate_init=0.9)
G73 = {
    "amazon_books": dict(recent_len=10, bank_max=512, epochs=40, lr=0.0005,
                         temperature=0.2, batch_size=1024, gate_init=0.9),
    "yelp18":       dict(recent_len=10, bank_max=512, epochs=40, lr=0.0005,
                         temperature=0.2, batch_size=1024, gate_init=0.9),
}
ROWS = {
    "G73_ref":  dict(n_layers=2, dropout=0.1),   # baseline
    "L4_G73":   dict(n_layers=4, dropout=0.1),   # 层数=4, dropout held 0.1
    "D30_G73":  dict(n_layers=2, dropout=0.3),   # dropout=0.3, layers held 2
}
OUT = "gap_grid"


def run_one(dom, tag, r, g, ci2i, train, val, test, vocab, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = MemorySASRec(
        vocab, d_model=128, n_heads=2, n_layers=r["n_layers"],
        ffn_dim=256, dropout=r["dropout"], strategy="content",
        bank_max=g["bank_max"], temperature=g["temperature"],
        content_features=ci2i, gate_init=g["gate_init"],
        retriever_tau=g["temperature"]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=g["lr"])
    ckdir = Path(f"results/focused_internal/ck/{OUT}_{dom}_{tag}_s{seed}")
    ckdir.mkdir(parents=True, exist_ok=True)
    best, best_ep = -1.0, -1
    for ep in range(1, g["epochs"] + 1):
        m.train()
        rng = np.random.default_rng(seed + ep)
        idx = list(range(len(train))); rng.shuffle(idx)
        for i in range(0, len(idx), g["batch_size"]):
            b = [train[j] for j in idx[i:i + g["batch_size"]]]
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
        if ep - best_ep >= 5 and ep > 8:
            break
    m.load_state_dict(torch.load(ckdir / "best.pt", map_location=DEV,
                                 weights_only=False))
    arr = np.asarray(multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512,
                                     return_arrays=True)["hr@10_arr"],
                     dtype=float)
    gate = float(m.mem_gate.sigmoid().item())
    return {"tag": tag, "domain": dom, "seed": seed, "config": r,
            "base": {k: g[k] for k in ["recent_len", "bank_max", "epochs",
                    "lr", "temperature", "batch_size", "gate_init"]},
            "test_hr10": round(float(arr.mean()), 4),
            "val_best_ep": best_ep, "gate": round(gate, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domains", default="amazon_books,yelp18")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--rows", default="G73_ref,L4_G73,D30_G73")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = args.rows.split(",")
    outdir = Path("results/focused_internal"); outdir.mkdir(parents=True, exist_ok=True)
    for dom in args.domains.split(","):
        g = dict(G73[dom])
        cfg = DataConfig(domain=dom, recent_len=g["recent_len"],
                         bank_max=g["bank_max"])
        train, val, test, vocab = load_all(cfg, seed=0)
        ci2i = torch.load(Path("data") / dom / "content_i2i.pt",
                          map_location="cpu").to(DEV, dtype=torch.float32)
        outf = outdir / f"{OUT}_{dom}.json"
        done = {}
        if outf.exists():
            for r in json.load(open(outf)):
                done[(r["tag"], str(r["seed"]))] = r
        print(f"\n##### GAP-GRID {dom}  G73 base {g}", flush=True)
        t0 = time.time()
        for tag in rows:
            for s in seeds:
                key = (tag, str(s))
                if key in done:
                    print(f"  [{dom}/{tag}_s{s}] already done "
                          f"{done[key]['test_hr10']}", flush=True)
                    continue
                rec = run_one(dom, tag, ROWS[tag], g, ci2i, train, val,
                              test, vocab, s)
                done[key] = rec
                outf.write_text(json.dumps(list(done.values()), indent=2,
                                            default=float))
                print(f"  [{dom}] {tag:8s} s{s} i2i HR@10={rec['test_hr10']:.4f} "
                      f"(val ep {rec['val_best_ep']}, gate {rec['gate']:.2f}, "
                      f"{time.time()-t0:.0f}s cum)", flush=True)
        # summary
        print(f"  -- {dom} gap-grid on G73 base --")
        for tag in rows:
            for s in seeds:
                if (tag, str(s)) in done:
                    print(f"     {tag:8s} s{s} = {done[(tag,str(s))]['test_hr10']:.4f}")
    print("\nGAP-GRID DONE")


if __name__ == "__main__":
    main()

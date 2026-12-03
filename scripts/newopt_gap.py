
















from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from scripts.focused_run import GEO, DEV


G73 = {
    "amazon_books": dict(recent_len=10, bank_max=512, epochs=40, lr=0.0005,
                         temperature=0.2, batch_size=1024, gate_init=0.9),
    "yelp18":       dict(recent_len=10, bank_max=512, epochs=40, lr=0.0005,
                         temperature=0.2, batch_size=1024, gate_init=0.9),
}
ROWS = {
    "base":  dict(n_layers=2, dropout=0.1),
    "L4":   dict(n_layers=4, dropout=0.1),
    "D30":  dict(n_layers=2, dropout=0.3),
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
    ap.add_argument("--rows", default="base,L4,D30")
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

        print(f"  -- {dom} gap-grid on G73 base --")
        for tag in rows:
            for s in seeds:
                if (tag, str(s)) in done:
                    print(f"     {tag:8s} s{s} = {done[(tag,str(s))]['test_hr10']:.4f}")
    print("\nGAP-GRID DONE")


if __name__ == "__main__":
    main()

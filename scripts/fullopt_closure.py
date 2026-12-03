"""Per-domain sequential-OFAT closure for the 7-row parameter table.

User requirement (11-01, final): within EACH domain independently, once a
factor's optimum is found it must be used as the base for the remaining
sweeps, until all 7 factors are finalised.  No cross-domain unification.
 => each domain converges to its own full-optimal combo (REF) and every
    row's "factor=optimal" cell must read as that same REF.

Factors (in the user's order): epochs, B, g0, T, layers, dropout, gate.
Because epochs is one of the 7, its per-domain argmax propagates:
    books: 160ep (0.0331) | yelp: 80ep (0.0190) | news: 160ep (0.0020)

Loss temperature T moves *only* `temperature`; `retriever_tau` is FIXED at
the tuned base (RT) -- moving both at once is a 2-variable change and was
the bug in fullopt_gap.py (books REF read 0.0138 vs true 0.0179).

Output: results/focused_internal/closure_<dom>.json (append-safe).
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

# ---------------- per-domain full-optimal (presumed) base ----------------
# An optional results/focused_internal/closure_bases_override.json can
# override any of these fields (used by the convergence iterator when a
# factor's argmax drifts to a different value).
BASES = {
    "amazon_books": dict(B=512, R=10, g_init=0.9, T=0.3, RT=0.2,
                         n_layers=2, dropout=0.1, AG=False,
                         epochs=160, patience=10, lr=0.0005, bs=1024,
                         basis="data/amazon_books/content_i2i.pt"),
    "yelp18":       dict(B=128, R=10, g_init=0.0, T=0.2, RT=0.2,
                         n_layers=2, dropout=0.1, AG=False,
                         epochs=80,  patience=10, lr=0.0005, bs=1024,
                         basis="data/yelp18/content_i2i.pt"),
    "mind":         dict(B=256, R=10, g_init=0.9, T=0.1, RT=0.1,
                         n_layers=4, dropout=0.1, AG=False,
                         epochs=160, patience=10, lr=0.001, bs=256,
                         basis="data/mind/content.pt"),
}


def base_for(dom):
    """Domain base with optional JSON override (convergence iteration)."""
    b = dict(BASES[dom])
    p = Path("results/focused_internal/closure_bases_override.json")
    if p.exists():
        ov = json.load(open(p)).get(dom, {})
        unknown = set(ov) - set(b)
        if unknown:
            raise SystemExit(f"override has unknown keys {unknown} for {dom}")
        b.update(ov)
    return b
# rows: tag -> overrides on that domain's base
ROWS = {
    # epochs row (keep the base's structural factors)
    "E40":  dict(epochs=40,  patience=5),
    "E80":  dict(epochs=80,  patience=10),
    # structural rows (swept AT the domain's optimal epochs)
    "B64":  dict(B=64),
    "B128": dict(B=128),
    "B256": dict(B=256),
    "B512": dict(B=512),
    "R10":  dict(R=10),
    "R20":  dict(R=20),
    "R50":  dict(R=50),
    "G05":  dict(g_init=0.0),
    "G73":  dict(g_init=0.9),
    "G79":  dict(g_init=1.3),
    "T01":  dict(T=0.1),
    "T02":  dict(T=0.2),
    "T03":  dict(T=0.3),
    "L2":   dict(n_layers=2),
    "L4":   dict(n_layers=4),
    "D01":  dict(dropout=0.1),
    "D30":  dict(dropout=0.3),
    "AGscalar": dict(AG=False),
    "AGitem":   dict(AG=True),
}


def cfg_of(base, tag):
    c = dict(base)
    if tag != "REF":
        c.update(ROWS[tag])
    return c


def run_cell(dom, tag, c, basis, train, val, test, vocab, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    m = MemorySASRec(
        vocab, d_model=128, n_heads=2, n_layers=c["n_layers"],
        ffn_dim=256, dropout=c["dropout"], strategy="content",
        bank_max=c["B"], temperature=c["T"], content_features=basis,
        gate_init=c["g_init"], adaptive_gate=c["AG"],
        retriever_tau=c["RT"]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=c["lr"])
    ckdir = Path(f"results/focused_internal/ck/closure_{dom}_{tag}_s{seed}")
    ckdir.mkdir(parents=True, exist_ok=True)
    best, best_ep = -1.0, -1
    for ep in range(1, c["epochs"] + 1):
        m.train()
        rng = np.random.default_rng(seed + ep)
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
            print(f"    [{dom}/{tag}] ep{ep} val={vhr:.4f} best_ep={best_ep}",
                  flush=True)
    m.load_state_dict(torch.load(ckdir / "best.pt", map_location=DEV,
                                 weights_only=False))
    arr = np.asarray(multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512,
                                     return_arrays=True)["hr@10_arr"],
                     dtype=float)
    gate = float(m.mem_gate.sigmoid().item()) if m.mem_gate is not None else 0.0
    return {"tag": tag, "domain": dom, "seed": seed,
            "cfg": {k: c[k] for k in ("B", "R", "g_init", "T", "RT",
                                      "n_layers", "dropout", "AG",
                                      "epochs", "patience")},
            "test_hr10": round(float(arr.mean()), 4),
            "val_best_ep": best_ep, "gate": round(gate, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=list(BASES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-file", default=None,
                    help="JSON with a base dict for this domain (overrides defaults)")
    ap.add_argument("--rows", default="REF,E40,E80",
                    help="comma list of row tags; REF = full base")
    ap.add_argument("--out", default=None,
                    help="override output JSON (default closure_<dom>.json / closure_abl_<dom>.json)")
    args = ap.parse_args()
    dom, seed = args.domain, args.seed
    base = base_for(dom)
    if args.base_file:
        base.update(json.load(open(args.base_file)))
    tags = args.rows.split(",")
    out = Path(args.out or f"results/focused_internal/closure_{dom}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for r in json.load(open(out)):
            done[r["tag"]] = r
    basis = torch.load(Path(base["basis"]), map_location="cpu").to(
        DEV, dtype=torch.float32)
    print(f"\n##### CLOSURE {dom} base={ {k:base[k] for k in ('B','R','g_init','T','n_layers','dropout','epochs')} }"
          f" rows={tags}", flush=True)
    t0 = time.time()
    for tag in tags:
        c = cfg_of(base, tag)
        want = {k: c[k] for k in ("B", "R", "g_init", "T", "RT",
                                  "n_layers", "dropout", "AG",
                                  "epochs", "patience")}
        if tag in done and done[tag].get("cfg") == want:
            print(f"  [{dom}] {tag:9s} already done {done[tag]['test_hr10']}",
                  flush=True)
            continue
        cfg = DataConfig(domain=dom, recent_len=c["R"], bank_max=c["B"])
        train, val, test, vocab = load_all(cfg, seed=0)
        rec = run_cell(dom, tag, c, basis, train, val, test, vocab, seed)
        done[tag] = rec
        out.write_text(json.dumps(list(done.values()), indent=2, default=float))
        print(f"  [{dom}] {tag:9s} i2i HR@10={rec['test_hr10']:.4f} "
              f"(val ep {rec['val_best_ep']}, gate {rec['gate']:.2f}, "
              f"{time.time()-t0:.0f}s cum)", flush=True)
        del train, val, test, vocab
    print(f"\nCLOSURE {dom} BATCH DONE ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

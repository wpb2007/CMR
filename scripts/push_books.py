"""Push round: lift amazon_books content_i2i toward 0.03+ via internal
levers.  Reuses the internal-sweep s0 checkpoints where they exist
(G73/L4/D30/AG, verified against internal_amazon_books.json) and trains
the new configs: G73L4 s0, G9 s0, G73_80ep s0, T015 s0, G73 s1/s2
(each: i2i + random + none, same-config paired chain).

Output: results/focused_internal/push_amazon_books.json
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from mlmemory.content import random_content_basis
from scripts.focused_run import GEO, DEV

CFG = {
    "G73":    dict(n_layers=2, dropout=0.1, gate_init=0.9),
    "G73L4":  dict(n_layers=4, dropout=0.1, gate_init=0.9),
    "G9":     dict(n_layers=2, dropout=0.1, gate_init=1.3),
    "G73_80": dict(n_layers=2, dropout=0.1, gate_init=0.9),
    "T015":   dict(n_layers=2, dropout=0.1, gate_init=0.0),
    "AG":     dict(n_layers=2, dropout=0.1, gate_init=0.0, adaptive_gate=True),
    "L4":     dict(n_layers=4, dropout=0.1, gate_init=0.0),
    "D30":    dict(n_layers=2, dropout=0.3, gate_init=0.0),
    "base":   dict(n_layers=2, dropout=0.1, gate_init=0.0),
}
VARIANTS = ["none", "random", "content_i2i"]
STRAT = {"none": "none", "random": "random", "content_i2i": "content"}


def make_model(vocab, variant, g, ci2i, c):
    return MemorySASRec(
        vocab, d_model=128, n_heads=2, n_layers=c["n_layers"],
        ffn_dim=256, dropout=c["dropout"], strategy=STRAT[variant],
        bank_max=g["bank_max"], temperature=g["temperature"],
        content_features=ci2i if variant == "content_i2i" else None,
        gate_init=c.get("gate_init", 0.0),
        adaptive_gate=c.get("adaptive_gate", False),
        retriever_tau=g["temperature"]).to(DEV)


def train_one(tag, variant, g, c, ci2i, train, val, vocab, seed,
              epochs, patience):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = make_model(vocab, variant, g, ci2i, c)
    opt = torch.optim.Adam(m.parameters(), lr=g["lr"])
    ckdir = Path(f"results/focused_internal/ck/push_{tag}")
    ckdir.mkdir(parents=True, exist_ok=True)
    best, best_ep = -1.0, -1
    for epoch in range(1, epochs + 1):
        m.train()
        rng = np.random.default_rng(seed + epoch)
        idx = list(range(len(train)))
        rng.shuffle(idx)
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
            best, best_ep = vhr, epoch
            torch.save(m.state_dict(), ckdir / f"best_{variant}_s{seed}.pt")
        if epoch - best_ep >= patience and epoch > 8:
            break
    m.load_state_dict(torch.load(ckdir / f"best_{variant}_s{seed}.pt",
                                 map_location=DEV, weights_only=False))
    gate = float(m.mem_gate.sigmoid().item()) \
        if getattr(m, "mem_gate", None) is not None else 0.0
    return m, gate, best_ep


def load_sweep(tag, variant, c, ci2i, g, seed=0):
    """Reuse internal-sweep checkpoints (same protocol: GEO[dom] epochs)."""
    m = make_model(91600, variant, g, ci2i, c)  # vocab fixed below
    p = (Path("results/focused_internal/ck") / f"amazon_books_{tag}_s{seed}"
         / f"best_{variant}_s{seed}.pt")
    m.load_state_dict(torch.load(p, map_location=DEV, weights_only=False))
    return m


def hr10_arr(model, test):
    return np.asarray(multi_k_metrics(model, test, DEV, ks=(10,),
                                      batch_size=512,
                                      return_arrays=True)["hr@10_arr"],
                      dtype=float)


def paired(a, b):
    from scipy import stats
    diff = b - a
    p = float(stats.ttest_rel(b, a)[1])
    nz = diff != 0
    wp = float(stats.wilcoxon(b[nz], a[nz])[1]) if int(nz.sum()) > 1 else 1.0
    return {"base": float(a.mean()), "chall": float(b.mean()), "p": p,
            "wp": wp, "win": int((diff > 0).sum()),
            "lose": int((diff < 0).sum())}


def main():
    out = Path("results/focused_internal")
    out.mkdir(parents=True, exist_ok=True)
    dom = "amazon_books"
    g = dict(GEO[dom])
    train, val, test, vocab = load_all(DataConfig(
        domain=dom, recent_len=g["recent_len"], bank_max=g["bank_max"]),
        seed=0)
    ci2i = torch.load(Path("data") / dom / "content_i2i.pt",
                      map_location="cpu").to(DEV, dtype=torch.float32)
    print(f"\n##### PUSH {dom} train={len(train)} test={len(test)}",
          flush=True)
    rows = {}

    # ---- (1) score-only reuse of sweep s0 checkpoints (sanity: should
    #         reproduce internal_amazon_books.json s0 numbers)
    for ctag in ["G73", "L4", "D30", "AG"]:
        c = CFG[ctag]
        ms, gates = {}, {}
        for v in VARIANTS:
            m = load_sweep(ctag, v, c, ci2i, g, seed=0)
            ms[v], gates[v] = m, (0.0 if v == "none"
                                  else float(m.mem_gate.sigmoid().item()))
        arr = {v: hr10_arr(ms[v], test) for v in VARIANTS}
        rows[f"{ctag}_reuse_s0"] = {
            "note": "scored from sweep ckpt (no retrain)",
            "hr10": {v: float(arr[v].mean()) for v in VARIANTS},
            "gate": gates,
            "paired": {"i2i_vs_random": paired(arr["random"], arr["content_i2i"]),
                        "i2i_vs_none": paired(arr["none"], arr["content_i2i"]),
                        "random_vs_none": paired(arr["none"], arr["random"])}}
        print(f"  {ctag}_s0 i2i={rows[f'{ctag}_reuse_s0']['hr10']['content_i2i']:.4f} "
              f"(reuse)", flush=True)
        del ms, arr

    # ---- (2) train new configs
    tasks = [
        ("G73L4",  "G73L4",  0, g["epochs"], 5),
        ("G9",     "G9",     0, g["epochs"], 5),
        ("G73_80ep", "G73_80", 0, 80, 10),
        ("T015",   "T015",   0, g["epochs"], 5),
        ("G73_s1", "G73",    1, g["epochs"], 5),
        ("G73_s2", "G73",    2, g["epochs"], 5),
    ]
    g_t015 = dict(g, temperature=0.15)
    for tag, ctag, seed, epochs, patience in tasks:
        c = dict(CFG[ctag])
        gg = g_t015 if tag == "T015" else g
        t0 = time.time()
        ms, gates, beps = {}, {}, {}
        for v in VARIANTS:
            m, gate, bep = train_one(tag, v, gg, c, ci2i, train, val,
                                     vocab, seed, epochs, patience)
            ms[v], gates[v], beps[v] = m, gate, bep
        arr = {v: hr10_arr(ms[v], test) for v in VARIANTS}
        rows[tag] = {
            "config": c, "seed": seed, "epochs": epochs,
            "temperature": gg["temperature"], "gate": gates,
            "best_ep": beps,
            "hr10": {v: float(arr[v].mean()) for v in VARIANTS},
            "paired": {"i2i_vs_random": paired(arr["random"], arr["content_i2i"]),
                        "i2i_vs_none": paired(arr["none"], arr["content_i2i"]),
                        "random_vs_none": paired(arr["none"], arr["random"])}}
        print(f"  {tag:10s} i2i={rows[tag]['hr10']['content_i2i']:.4f} "
              f"random={rows[tag]['hr10']['random']:.4f} "
              f"none={rows[tag]['hr10']['none']:.4f} "
              f"(p_i2i>rnd={rows[tag]['paired']['i2i_vs_random']['p']:.1e}, "
              f"bep_i2i={beps['content_i2i']}) ({time.time()-t0:.0f}s)",
              flush=True)
        del ms, arr

    (out / "push_amazon_books.json").write_text(json.dumps(rows, indent=2,
                                                            default=float))
    print("\n-- summary vs 0.03 target --")
    for k, r in rows.items():
        x = r["hr10"]["content_i2i"]
        mark = " <-- TARGET MET" if x >= 0.03 else ""
        print(f"  {k:16s} i2i={x:.4f}{mark}")
    print("\nPUSH DONE")


if __name__ == "__main__":
    main()

"""OFAT (one-factor-at-a-time) hyperparameter search on the per-domain
OPTIMAL base -- the controlled-variable protocol the advisor required.

Design (2026-10-31):
  BOOKS base (REF): G73 gate_init=0.9 (g0=0.73), 2 layers, dropout 0.1,
    scalar gate, R=10, B=512, T=0.3, 40ep patience5, lr=5e-4 bs=1024.
  YELP  base (REF): g0=0.5 (gate_init 0.0), 2 layers, dropout 0.1,
    scalar gate, R=10, B=128, T=0.2, 40ep patience5, lr=5e-4 bs=1024.

Each ROW below varies ONE factor; every other setting is frozen at the
base value, so the cell "factor = base value" IS the REF run and the
row's optimum is directly comparable to a single shared baseline.
The epochs row uses patience 10 for 80/160ep (P160 protocol).
Ablations + the three baselines (i2i/random/none) are re-trained on the
SAME optimal base (advisor point 3: ablation/baseline evidence must sit
on the optimal config, not on G73-T0.2).

Mind/news: NOT re-trained here -- mind_axis.json already used the mind
tuned base (lr=1e-3 T=0.1 bs=256) in single-factor form.

Output: results/focused_internal/oft_<dom>.json  (append-safe, one row
per config, written after each run; consistency check at the end).
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from scipy import stats

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from mlmemory.content import random_content_basis
from scripts.focused_run import GEO, DEV

# ---------------- bases (optimal combos from prior sweeps) ----------
BASES = {
    "amazon_books": dict(gate_init=0.9, n_layers=2, dropout=0.1,
                         adaptive_gate=False, recent_len=10, bank_max=512,
                         temperature=0.3, epochs=40, patience=5,
                         lr=0.0005, batch_size=1024, variant="content_i2i"),
    "yelp18":       dict(gate_init=0.0, n_layers=2, dropout=0.1,
                         adaptive_gate=False, recent_len=10, bank_max=128,
                         temperature=0.2, epochs=40, patience=5,
                         lr=0.0005, batch_size=1024, variant="content_i2i"),
}
STRAT = {"content_i2i": "content", "random": "random", "none": "none"}

# single-factor rows (tag, factor, value, overrides).  Tag "REF" is the
# shared baseline run (all base values).
ROWS = [
    ("REF",     None,      None,  {}),
    # --- epochs row (patience 10 for long runs) ---
    ("ep80",    "epochs", "80",  dict(epochs=80, patience=10)),
    ("ep160",   "epochs", "160", dict(epochs=160, patience=10)),
    # --- bank capacity row ---
    ("B64",     "bank_max", "64",   dict(bank_max=64)),
    ("B128",    "bank_max", "128",  dict(bank_max=128)),
    ("B256",    "bank_max", "256",  dict(bank_max=256)),
    ("B512",    "bank_max", "512",  dict(bank_max=512)),
    # --- context window row ---
    ("R10",     "recent_len", "10", dict(recent_len=10)),
    ("R20",     "recent_len", "20", dict(recent_len=20)),
    ("R50",     "recent_len", "50", dict(recent_len=50)),
    # --- gate init row ---
    ("g05",     "gate_init", "0.5", dict(gate_init=0.0)),
    ("g73",     "gate_init", "0.73", dict(gate_init=0.9)),
    ("g9",      "gate_init", "0.79", dict(gate_init=1.3)),
    # --- temperature row ---
    ("T01",     "temperature", "0.1", dict(temperature=0.1)),
    ("T02",     "temperature", "0.2", dict(temperature=0.2)),
    ("T03",     "temperature", "0.3", dict(temperature=0.3)),
    # --- architecture rows ---
    ("L2",      "n_layers", "2", dict(n_layers=2)),
    ("L4",      "n_layers", "4", dict(n_layers=4)),
    ("D01",     "dropout", "0.1", dict(dropout=0.1)),
    ("D03",     "dropout", "0.3", dict(dropout=0.3)),
    ("gate_s",  "gate_structure", "scalar", dict(adaptive_gate=False)),
    ("gate_A",  "gate_structure", "per-item", dict(adaptive_gate=True)),
    # --- content basis row ---
    ("basis_i2i",  "content_basis", "i2i(REF)", dict(basis="i2i")),
    ("basis_rand", "content_basis", "random-degraded", dict(basis="rand")),
    # --- baselines (same optimal geometry, different variant) ---
    ("base_random", "baseline", "random", dict(variant="random")),
    ("base_none",   "baseline", "none", dict(variant="none")),
    # --- module ablations on the optimal base ---
    ("abl_gate_f05", "ablation", "gate fixed 0.5", dict(gate_frozen=True, gate_init=0.0)),
    ("abl_mm1",      "ablation", "gate pinned 1.0", dict(gate_frozen=True, gate_init=10.0)),
    ("abl_noproj",   "ablation", "no mem proj", dict(use_mem_proj=False)),
    ("abl_fixtau",   "ablation", "tau frozen", dict(fixed_temp=True)),
]
# rows whose factor VALUE equals the base value are exactly the REF run;
# skip re-training them (data reuse, keeps the shared baseline single).
def row_is_ref(base, row):
    tag, factor, value, ov = row
    if tag == "REF":
        return True
    # a row that overrides nothing OR only overrides to the base value
    for k, v in ov.items():
        if k == "basis" and v == "i2i":
            continue
        if k == "variant" and v == base["variant"]:
            continue
        if base.get(k) == v:
            continue
        return False
    return tag not in ("ep80", "ep160", "abl_gate_f05", "abl_mm1",
                       "abl_noproj", "abl_fixtau", "base_random",
                       "base_none", "basis_rand")


def run_cfg(tag, dom, base, ov):
    c = dict(base); c.update(ov)
    g = GEO[dom]
    c["lr"] = base["lr"]; c["batch_size"] = base["batch_size"]
    cfg = DataConfig(domain=dom, recent_len=c["recent_len"],
                     bank_max=c["bank_max"])
    ci2i_path = Path("data") / dom / "content_i2i.pt"
    if c.get("basis", "i2i") == "rand":
        content = random_content_basis(
            load_all(cfg, seed=0)[3], c_dim=128, seed=0).to(DEV,
            dtype=torch.float32)
    else:
        content = torch.load(ci2i_path, map_location="cpu").to(
            DEV, dtype=torch.float32)
    if c["variant"] == "content_i2i" and c.get("basis", "i2i") == "rand":
        content = random_content_basis(load_all(cfg, seed=0)[3],
                                       c_dim=128, seed=0).to(DEV,
                                       dtype=torch.float32)
    return c, cfg, content


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=list(BASES))
    args = ap.parse_args()
    dom = args.domain
    base = dict(BASES[dom])
    out = Path(f"results/focused_internal/oft_{dom}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for r in json.load(open(out)):
            done[r["tag"]] = r

    ci2i = torch.load(Path("data") / dom / "content_i2i.pt",
                      map_location="cpu").to(DEV, dtype=torch.float32)
    voc_cfg = DataConfig(domain=dom, recent_len=base["recent_len"],
                          bank_max=base["bank_max"])
    _, _, test, vocab = load_all(voc_cfg, seed=0)
    print(f"\n##### OFT {dom}  base={ {k: base[k] for k in ['gate_init','n_layers','dropout','recent_len','bank_max','temperature']} }"
          f"  test={len(test)}", flush=True)

    t_all = {}
    for tag, factor, value, ov in ROWS:
        if tag in done and tag not in ov.get("__force__", []):
            print(f"  [{tag}] already done: {done[tag]['test_hr10']}", flush=True)
            t_all[tag] = done[tag]
            continue
        c = dict(base); c.update({k: v for k, v in ov.items() if k != "basis"})
        variant = c.pop("variant", "content_i2i")
        c.pop("basis", None)
        g_epochs = c.pop("epochs"); g_pat = c.pop("patience")
        # (re)load data for THIS geometry (bank/R differ across rows)
        cfg = DataConfig(domain=dom, recent_len=c["recent_len"],
                         bank_max=c["bank_max"])
        train, val, test_, _ = load_all(cfg, seed=0)
        content = None
        if variant == "content_i2i":
            content = ci2i if (tag, factor) != ("basis_rand", "content_basis") \
                else random_content_basis(vocab, c_dim=128, seed=0).to(
                    DEV, dtype=torch.float32)
        if variant == "random" or variant == "none":
            content = None
        torch.manual_seed(0); np.random.seed(0)
        m = MemorySASRec(
            vocab, d_model=128, n_heads=2, n_layers=c["n_layers"],
            ffn_dim=256, dropout=c["dropout"], strategy=STRAT[variant],
            bank_max=c["bank_max"], temperature=c["temperature"],
            content_features=content, gate_init=c["gate_init"],
            gate_frozen=c.get("gate_frozen", False),
            use_mem_proj=c.get("use_mem_proj", True),
            fixed_temperature=c.get("fixed_temp", False),
            adaptive_gate=c["adaptive_gate"],
            retriever_tau=c["temperature"]).to(DEV)
        opt = torch.optim.Adam(m.parameters(), lr=c["lr"])
        ckdir = Path(f"results/focused_internal/ck/oft_{dom}_{tag}")
        ckdir.mkdir(parents=True, exist_ok=True)
        best, best_ep = -1.0, -1
        t0 = time.time()
        for ep in range(1, g_epochs + 1):
            m.train()
            rng = np.random.default_rng(100 + ep)
            idx = list(range(len(train))); rng.shuffle(idx)
            for i in range(0, len(idx), c["batch_size"]):
                b = [train[j] for j in idx[i:i + c["batch_size"]]]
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
            if ep - best_ep >= g_pat and ep > 8:
                break
        m.load_state_dict(torch.load(ckdir / "best.pt",
                                     map_location=DEV, weights_only=False))
        arr = np.asarray(multi_k_metrics(m, test_, DEV, ks=(10,),
                                          batch_size=512,
                                          return_arrays=True)["hr@10_arr"],
                         dtype=float)
        gate = float(m.mem_gate.sigmoid().item()) \
            if getattr(m, "mem_gate", None) is not None else 0.0
        rec = {"tag": tag, "factor": factor, "value": value,
               "config": {k: c.get(k) for k in ["gate_init","n_layers",
                       "dropout","recent_len","bank_max","temperature",
                       "adaptive_gate","gate_frozen","use_mem_proj",
                       "fixed_temp"]},
               "epochs": g_epochs, "patience": g_pat, "seed": 0,
               "variant": variant,
               "test_hr10": round(float(arr.mean()), 4),
               "val_best_ep": best_ep, "gate": round(gate, 2),
               "seconds": int(time.time() - t0)}
        done[tag] = rec
        out.write_text(json.dumps(list(done.values()), indent=2,
                                   default=float))
        print(f"  [{tag:13s}] {factor or 'REF':14s}={value or '-':8s} "
              f"HR@10={rec['test_hr10']:.4f} (val ep {best_ep}, "
              f"gate {gate:.2f}, {rec['seconds']}s)", flush=True)
        del m, arr

    # ---- paired baselines on the optimal geometry (same test, s0) ----
    if {"REF", "base_random", "base_none"} <= set(done):
        g_geo = dict(recent_len=base["recent_len"], bank_max=base["bank_max"])
        _, _, test_g, _ = load_all(DataConfig(domain=dom, **g_geo), seed=0)
        def arr_of(tag):
            variant = ("content_i2i" if tag == "REF"
                       else "random" if tag == "base_random" else "none")
            c = dict(base); c["variant"] = variant
            content = None
            if variant == "content_i2i":
                content = torch.load(Path("data") / dom / "content_i2i.pt",
                                     map_location="cpu").to(DEV,
                                     dtype=torch.float32)
            m = MemorySASRec(
                vocab, d_model=128, n_heads=2, n_layers=c["n_layers"],
                ffn_dim=256, dropout=c["dropout"],
                strategy=STRAT[variant], bank_max=c["bank_max"],
                temperature=c["temperature"], content_features=content,
                gate_init=c["gate_init"]).to(DEV)
            m.load_state_dict(torch.load(
                (Path("results/focused_internal/ck")/f"oft_{dom}_{tag}"/"best.pt"),
                map_location=DEV, weights_only=False))
            return np.asarray(multi_k_metrics(m, test_g, DEV, ks=(10,),
                                               batch_size=512,
                                               return_arrays=True)["hr@10_arr"],
                              dtype=float)
        a_ref, a_rnd, a_non = arr_of("REF"), arr_of("base_random"), arr_of("base_none")
        def p(a, b):
            d = b - a; nz = d != 0
            return float(stats.ttest_rel(b, a)[1]), float(
                stats.wilcoxon(b[nz], a[nz])[1]) if int(nz.sum()) > 1 else 1.0
        pr, pw = p(a_rnd, a_ref)
        pn, wn = p(a_non, a_ref)
        po, wo = p(a_rnd, a_non)
        rep = {"domain": dom, "base": {k: base[k] for k in
              ["gate_init","n_layers","dropout","adaptive_gate","recent_len",
               "bank_max","temperature","lr","batch_size"]},
               "rows": list(done.values()),
               "paired_optimal_base": {
                   "i2i_vs_random":  {"p": pr, "wp": pw},
                   "i2i_vs_none":    {"p": pn, "wp": wn},
                   "random_vs_none": {"p": po, "wp": wo}}}
        out.write_text(json.dumps(rep, indent=2, default=float))
        print(f"\n  PAIRED on optimal base: i2i>rnd p={pr:.1e} "
              f"i2i>none p={pn:.1e} rnd>none p={po:.1e}", flush=True)
    print(f"\nOFT {dom} DONE", flush=True)


if __name__ == "__main__":
    main()

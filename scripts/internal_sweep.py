"""Internal-parameter sweep + time-drift experiment (teacher's 2026-10-29 brief).

Two experiments, both change only MODEL-INTERNAL parameters (no data /
geometry changes):

(A) internal sweep -- same tuned geometry as focused_run, 5 model-internal
configurations, 4 variants (none / random / content_i2i / content_rand):

  base   : n_layers=2, dropout=0.1, gate g0=0.5, scalar gate, tau=T
  L4     : n_layers=4,            everything else as base
  D30    : dropout=0.3,          everything else as base
  G73    : gate_init=0.9 (g0=0.71)
  AG     : adaptive (per-item) gate g_i = g * sigmoid(proj([h;m]))

books/yelp: 1 seed; ml-1m: 2 seeds (kept only for the honest-null
check, NOT a paper table).

(B) time-drift transfer -- teacher's alternative cross-domain point
("item representations drift over time").  Three i2v bases:
  full   : skip-gram over each user's FULL history (existing content_i2v)
  older  : skip-gram over the FIRST half of each user's history
  recent : skip-gram over the LAST half
Trains a content model on the 'older' basis and evaluates on the full LCF
test set (no retraining, no leakage: the basis is built from training-
only data before the LCF split), plus a basis-swap evaluation of the
'i2v(full)' model.  Small drop -> keep the drift point; large drop ->
the paper falls back to the i2i/i2v-as-two-transfer-modes framing.

Outputs: results/focused_internal/{internal_<dom>.json, drift_<dom>.json}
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

# ---------------- shared pieces (same protocol as focused_run) -------

VARIANTS = ["none", "random", "content_i2i", "content_rand"]
STRAT = {"none": "none", "random": "random",
         "content_i2i": "content", "content_rand": "content"}

CONFIGS = {
    "base": dict(n_layers=2, dropout=0.1, gate_init=0.0,
                 adaptive_gate=False, tau_scale=1.0),
    "L4":   dict(n_layers=4, dropout=0.1, gate_init=0.0,
                 adaptive_gate=False, tau_scale=1.0),
    "D30":  dict(n_layers=2, dropout=0.3, gate_init=0.0,
                 adaptive_gate=False, tau_scale=1.0),
    "G73":  dict(n_layers=2, dropout=0.1, gate_init=0.9,
                 adaptive_gate=False, tau_scale=1.0),
    "AG":   dict(n_layers=2, dropout=0.1, gate_init=0.0,
                 adaptive_gate=True, tau_scale=1.0),
}


def make_model(vocab, variant, g, ci2i, crand, ci2v, cfg):
    content = {"content_i2i": ci2i, "content_rand": crand,
               "content_i2v": ci2v}.get(variant, None)
    return MemorySASRec(
        vocab, d_model=128, n_heads=2, n_layers=cfg["n_layers"],
        ffn_dim=256, dropout=cfg["dropout"], strategy=STRAT[variant],
        bank_max=g["bank_max"], temperature=g["temperature"],
        content_features=content, gate_init=cfg["gate_init"],
        adaptive_gate=cfg["adaptive_gate"],
        retriever_tau=g["temperature"] * cfg["tau_scale"]).to(DEV)


def train_one(domain, variant, g, train, val, vocab, ci2i, crand, ci2v,
              seed, cfg, tag):
    torch.manual_seed(seed)
    np.random.seed(seed)
    m = make_model(vocab, variant, g, ci2i, crand, ci2v, cfg)
    opt = torch.optim.Adam(m.parameters(), lr=g["lr"])
    best, best_ep, epoch = -1.0, -1, 0
    ckdir = f"results/focused_internal/ck/{tag}"
    Path(ckdir).mkdir(parents=True, exist_ok=True)
    for epoch in range(1, g["epochs"] + 1):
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
            loss = m.next_item_loss(ctx, bank, bm, tgt)
            loss.backward()
            opt.step()
        vhr = multi_k_metrics(m, val, DEV, ks=(10,), batch_size=512)["hr@10"]
        if vhr > best:
            best, best_ep = vhr, epoch
            torch.save(m.state_dict(),
                       Path(ckdir) / f"best_{variant}_s{seed}.pt")
        if epoch - best_ep >= 5 and epoch > 8:
            break
    m.load_state_dict(torch.load(
        Path(ckdir) / f"best_{variant}_s{seed}.pt",
        map_location=DEV, weights_only=False))
    gate = float(m.mem_gate.sigmoid().item()) \
        if getattr(m, "mem_gate", None) is not None else 0.0
    return m, gate, best_ep


def hr10_arr(model, test):
    return np.asarray(
        multi_k_metrics(model, test, DEV, ks=(10,), batch_size=512,
                        return_arrays=True)["hr@10_arr"], dtype=float)


def paired(a, b):
    diff = b - a
    p = float(stats.ttest_rel(b, a)[1])
    nz = diff != 0
    wp = float(stats.wilcoxon(b[nz], a[nz])[1]) if int(nz.sum()) > 1 else 1.0
    return {"base": float(a.mean()), "chall": float(b.mean()), "p": p,
            "wp": wp, "win": int((diff > 0).sum()),
            "lose": int((diff < 0).sum())}


def load_bases(dom, vocab):
    ci2i = torch.load(Path("data") / dom / "content_i2i.pt",
                      map_location="cpu").to(DEV, dtype=torch.float32)
    crand = random_content_basis(vocab, c_dim=128,
                                 seed=0).to(DEV, dtype=torch.float32)
    return ci2i, crand


# ---------------- (A) internal sweep ----------------------------------

def run_internal(domains, seeds, configs):
    out = Path("results/focused_internal")
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for dom in domains:
        g = GEO[dom]
        cfg = DataConfig(domain=dom, recent_len=g["recent_len"],
                         bank_max=g["bank_max"])
        train, val, test, vocab = load_all(cfg, seed=0)
        ci2i, crand = load_bases(dom, vocab)
        print(f"\n##### INTERNAL {dom} R={g['recent_len']} B={g['bank_max']} "
              f"{g['epochs']}ep lr={g['lr']} T={g['temperature']} "
              f"test={len(test)} configs={list(configs)}", flush=True)
        dom_rows = {}
        for ctag in configs:
            c = CONFIGS[ctag]
            for seed in seeds:
                tag = f"{dom}_{ctag}_s{seed}"
                models, gates = {}, {}
                for v in VARIANTS:
                    t0 = time.time()
                    m, gate, bep = train_one(dom, v, g, train, val, vocab,
                                              ci2i, crand, None, seed, c, tag)
                    models[v], gates[v] = m, gate
                    t10 = multi_k_metrics(m, test, DEV, ks=(10,),
                                           batch_size=512)["hr@10"]
                    print(f"  [{tag}] {v:12s} HR@10={t10:.4f} gate={gate:.2f} "
                          f"best_ep={bep} ({time.time()-t0:.0f}s)", flush=True)
                arr = {v: hr10_arr(models[v], test) for v in VARIANTS}
                dom_rows[f"{ctag}_s{seed}"] = {
                    "config": ctag, "seed": seed, "model_kwargs": c,
                    "hr10": {v: float(arr[v].mean()) for v in VARIANTS},
                    "gate": gates,
                    "paired": {
                        "i2i_vs_random": paired(arr["random"], arr["content_i2i"]),
                        "i2i_vs_none":   paired(arr["none"], arr["content_i2i"]),
                        "random_vs_none": paired(arr["none"], arr["random"]),
                        "i2i_vs_crand":  paired(arr["content_rand"], arr["content_i2i"]),
                    },
                }
                del models, arr
        rep = {"domain": dom, "rows": dom_rows,
               "protocol": dict(GEO[dom], configs=list(configs))}
        (out / f"internal_{dom}.json").write_text(
            json.dumps(rep, indent=2, default=float))
        print(f"  -- {dom} means by config --")
        for key, r in dom_rows.items():
            print(f"   {key:14s} " + "  ".join(
                f"{v}:{r['hr10'][v]:.4f}" for v in VARIANTS)
                  + f"  i2i>rnd p={r['paired']['i2i_vs_random']['p']:.1e} "
                    f"i2i>none p={r['paired']['i2i_vs_none']['p']:.1e}")
        report[dom] = rep
    return report


# ---------------- (B) time-drift experiment --------------------------

def run_drift(domains, seed=0):
    """Train content on i2v bases {full, older}; evaluate on the full LCF
    test set.  Also basis-swap the full-basis model to the 'recent'
    basis and re-evaluate (no retrain).  Small degradation => the
    'item representations drift over time' transfer point survives."""
    out = Path("results/focused_internal")
    out.mkdir(parents=True, exist_ok=True)
    rep = {"seed": seed, "domains": {}}
    for dom in domains:
        g = GEO[dom]
        cfg = DataConfig(domain=dom, recent_len=g["recent_len"],
                         bank_max=g["bank_max"])
        train, val, test, vocab = load_all(cfg, seed=0)
        c_base = CONFIGS["base"]
        bases = {}
        for name in ["full", "older", "recent"]:
            p = Path("data") / dom / (
                "content_i2v.pt" if name == "full"
                else f"content_adaptive_{name}.pt")
            if not p.exists():
                print(f"  [drift:{dom}] missing {p}; building {name} now",
                      flush=True)
                from scripts.build_adaptive_i2v import build_adaptive_basis
                build_adaptive_basis(dom, data_root="data", split=name)
                p = Path("data") / dom / f"content_adaptive_{name}.pt"
            bases[name] = torch.load(p, map_location="cpu").to(
                DEV, dtype=torch.float32)
            print(f"  [drift:{dom}] basis {name} "
                  f"{tuple(bases[name].shape)}", flush=True)
        rep["domains"][dom] = {}
        dom_out = {"bases": sorted(bases)}
        # 1) train with the OLDER-half basis (representations learned from
        #    the first half of each user's history)
        torch.manual_seed(seed)
        np.random.seed(seed)
        m_old = MemorySASRec(
            vocab, d_model=128, n_heads=2, n_layers=c_base["n_layers"],
            ffn_dim=256, dropout=c_base["dropout"], strategy="content",
            bank_max=g["bank_max"], temperature=g["temperature"],
            content_features=bases["older"], gate_init=c_base["gate_init"],
            adaptive_gate=c_base["adaptive_gate"],
            retriever_tau=g["temperature"] * c_base["tau_scale"]).to(DEV)
        opt = torch.optim.Adam(m_old.parameters(), lr=g["lr"])
        ckdir = Path(f"results/focused_internal/ck/drift_{dom}_older")
        ckdir.mkdir(parents=True, exist_ok=True)
        best, best_ep, epoch = -1.0, -1, 0
        for epoch in range(1, g["epochs"] + 1):
            m_old.train()
            rng = np.random.default_rng(seed + epoch)
            idx = list(range(len(train)))
            rng.shuffle(idx)
            for i in range(0, len(idx), g["batch_size"]):
                b = [train[j] for j in idx[i:i + g["batch_size"]]]
                ctx = torch.stack([s.context for s in b]).to(DEV)
                bank = torch.stack([s.bank for s in b]).to(DEV)
                bm = torch.stack([s.bank_mask for s in b]).to(DEV)
                tgt = torch.tensor([s.target for s in b],
                                   dtype=torch.long).to(DEV)
                opt.zero_grad()
                m_old.next_item_loss(ctx, bank, bm, tgt).backward()
                opt.step()
            vhr = multi_k_metrics(m_old, val, DEV, ks=(10,),
                                 batch_size=512)["hr@10"]
            if vhr > best:
                best, best_ep = vhr, epoch
                torch.save(m_old.state_dict(),
                           ckdir / f"best_content_s{seed}.pt")
            if epoch - best_ep >= 5 and epoch > 8:
                break
        m_old.load_state_dict(torch.load(
            ckdir / f"best_content_s{seed}.pt",
            map_location=DEV, weights_only=False))
        gate = float(m_old.mem_gate.sigmoid().item())
        dom_out["train_older_eval_full"] = {
            "hr10": float(hr10_arr(m_old, test).mean()), "gate": gate,
            "best_ep": best_ep}
        # 2) train with FULL i2v (basis swappable to 'recent' post-hoc),
        #    then re-evaluate with the frozen table swapped
        m_full = MemorySASRec(
            vocab, d_model=128, n_heads=2, n_layers=c_base["n_layers"],
            ffn_dim=256, dropout=c_base["dropout"], strategy="content",
            bank_max=g["bank_max"], temperature=g["temperature"],
            content_features=bases["full"], gate_init=c_base["gate_init"],
            adaptive_gate=c_base["adaptive_gate"],
            retriever_tau=g["temperature"] * c_base["tau_scale"],
            adaptive_i2v={"recent": bases["recent"]}).to(DEV)
        opt = torch.optim.Adam(m_full.parameters(), lr=g["lr"])
        ckdir = Path(f"results/focused_internal/ck/drift_{dom}_full")
        ckdir.mkdir(parents=True, exist_ok=True)
        best, best_ep, epoch = -1.0, -1, 0
        for epoch in range(1, g["epochs"] + 1):
            m_full.train()
            rng = np.random.default_rng(seed + epoch)
            idx = list(range(len(train)))
            rng.shuffle(idx)
            for i in range(0, len(idx), g["batch_size"]):
                b = [train[j] for j in idx[i:i + g["batch_size"]]]
                ctx = torch.stack([s.context for s in b]).to(DEV)
                bank = torch.stack([s.bank for s in b]).to(DEV)
                bm = torch.stack([s.bank_mask for s in b]).to(DEV)
                tgt = torch.tensor([s.target for s in b],
                                   dtype=torch.long).to(DEV)
                opt.zero_grad()
                m_full.next_item_loss(ctx, bank, bm, tgt).backward()
                opt.step()
            vhr = multi_k_metrics(m_full, val, DEV, ks=(10,),
                                 batch_size=512)["hr@10"]
            if vhr > best:
                best, best_ep = vhr, epoch
                torch.save(m_full.state_dict(),
                           ckdir / f"best_content_s{seed}.pt")
            if epoch - best_ep >= 5 and epoch > 8:
                break
        m_full.load_state_dict(torch.load(
            ckdir / f"best_content_s{seed}.pt",
            map_location=DEV, weights_only=False))
        gate_f = float(m_full.mem_gate.sigmoid().item())
        a_full = hr10_arr(m_full, test)
        dom_out["train_full_eval_full"] = {
            "hr10": float(a_full.mean()), "gate": gate_f}
        m_full.select_i2v_basis("recent")
        a_swap = hr10_arr(m_full, test)
        dom_out["train_full_basis_recent"] = {"hr10": float(a_swap.mean())}
        a_old = hr10_arr(m_old, test)
        dom_out["paired"] = {
            "older_vs_full": paired(a_full, a_old),
            "recentswap_vs_full": paired(a_full, a_swap),
        }
        del m_full, m_old
        rep["domains"][dom] = dom_out
        print(f"  [drift:{dom}] older={dom_out['train_older_eval_full']['hr10']:.4f}"
              f" full={dom_out['train_full_eval_full']['hr10']:.4f}"
              f" recent-swap={dom_out['train_full_basis_recent']['hr10']:.4f}"
              f" (older vs full p={dom_out['paired']['older_vs_full']['p']:.2e})"
              , flush=True)
    (out / "drift.json").write_text(json.dumps(rep, indent=2, default=float))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["internal", "drift", "all"])
    ap.add_argument("--internal-domains", default="amazon_books,yelp18,ml-1m")
    ap.add_argument("--drift-domains", default="yelp18,ml-1m")
    ap.add_argument("--configs", default="base,L4,D30,G73,AG")
    args = ap.parse_args()
    if args.part in ("internal", "all"):
        run_internal(args.internal_domains.split(","), [0],
                     args.configs.split(","))
    if args.part in ("drift", "all"):
        run_drift(args.drift_domains.split(","))
    print("\nSWEEP DONE")


if __name__ == "__main__":
    main()

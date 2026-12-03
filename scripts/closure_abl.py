"""Ablation + baseline re-run on each domain's CONVERGED optimal combo.

Advisor rule: ablations and baselines must sit on the optimal combo (the
same base the parameter table converged to), not on an older tuned base.

Per domain (base = closure_<dom> REF cfg):
  full        : i2i content, learnable scalar gate, mem proj, learnable tau
  gate_f05    : gate frozen at 0.5
  mm1         : gate pinned ~1.0
  no_proj     : memory projection removed
  fix_tau     : retrieval tau frozen
  crand       : seeded random content basis (content signal ablated)
  random      : random-bank retrieval, no content
  none        : no memory at all (plain SASRec-ish)

Iron rule: every ablation must be < full (else report honestly).
Output: results/focused_internal/closure_abl_<dom>.json (append-safe).
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec
from mlmemory.content import random_content_basis
from scripts.focused_run import DEV
from scripts.fullopt_closure import BASES, base_for

# sibling-module import of the closure bases is fine; DeepSeek-safe.
ABL = {
    "full":     dict(gate_frozen=False, gate_init=None, use_mem_proj=True,
                     fixed_temp=False, crand=False, strat="content"),
    "gate_f05": dict(gate_frozen=True,  gate_init=0.0,  use_mem_proj=True,
                     fixed_temp=False, crand=False, strat="content"),
    "mm1":      dict(gate_frozen=True,  gate_init=10.0, use_mem_proj=True,
                     fixed_temp=False, crand=False, strat="content"),
    "no_proj":  dict(gate_frozen=False, gate_init=None, use_mem_proj=False,
                     fixed_temp=False, crand=False, strat="content"),
    "fix_tau":  dict(gate_frozen=False, gate_init=None, use_mem_proj=True,
                     fixed_temp=True,  crand=False, strat="content"),
    "crand":    dict(gate_frozen=False, gate_init=None, use_mem_proj=True,
                     fixed_temp=False, crand=True,  strat="content"),
    "random":   dict(gate_frozen=False, gate_init=None, use_mem_proj=True,
                     fixed_temp=False, crand=False, strat="random"),
    "none":     dict(gate_frozen=False, gate_init=None, use_mem_proj=True,
                     fixed_temp=False, crand=False, strat="none"),
}


def run_cell(dom, tag, c, a, basis, crand, train, val, test, vocab, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    gi = c["g_init"] if a["gate_init"] is None else a["gate_init"]
    content = None
    if a["strat"] == "content":
        content = crand if a["crand"] else basis
    m = MemorySASRec(
        vocab, d_model=128, n_heads=2, n_layers=c["n_layers"],
        ffn_dim=256, dropout=c["dropout"], strategy=a["strat"],
        bank_max=c["B"], temperature=c["T"], content_features=content,
        gate_init=gi, gate_frozen=a["gate_frozen"],
        use_mem_proj=a["use_mem_proj"],
        fixed_temperature=a["fixed_temp"], adaptive_gate=c["AG"],
        retriever_tau=c["RT"]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=c["lr"])
    ckdir = Path(f"results/focused_internal/ck/closure_abl_{dom}_{tag}_s{seed}")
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
    m.load_state_dict(torch.load(ckdir / "best.pt", map_location=DEV,
                                 weights_only=False))
    arr = np.asarray(multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512,
                                     return_arrays=True)["hr@10_arr"],
                     dtype=float)
    gate = float(m.mem_gate.sigmoid().item()) if m.mem_gate is not None else 0.0
    return {"tag": tag, "domain": dom, "seed": seed,
            "test_hr10": round(float(arr.mean()), 4),
            "val_best_ep": best_ep, "gate": round(gate, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=list(BASES))
    ap.add_argument("--rows", default="full,gate_f05,mm1,no_proj,fix_tau,"
                                     "crand,random,none")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-file", default=None,
                    help="closure JSON whose REF becomes full (default closure_<dom>.json)")
    ap.add_argument("--out", default=None,
                    help="override output JSON (default closure_<dom>.json / closure_abl_<dom>.json)")
    args = ap.parse_args()
    dom = args.domain
    base = base_for(dom)
    out = Path(args.out or f"results/focused_internal/closure_abl_{dom}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for r in json.load(open(out)):
            done[r["tag"]] = r
    # reuse the converged closure REF as the "full" row (same config, same seed)
    try:
        ff = args.full_file or f"results/focused_internal/closure_{dom}.json"
        cref = {r["tag"]: r for r in json.load(open(ff))}["REF"]
        done.setdefault("full", {
            "tag": "full", "domain": dom, "seed": cref.get("seed", 0),
            "test_hr10": cref["test_hr10"],
            "val_best_ep": cref.get("val_best_ep"),
            "gate": cref.get("gate"), "reused_from": "closure REF"})
        print(f"  [{dom}] full       reused closure REF "
              f"{cref['test_hr10']:.4f}", flush=True)
    except Exception:
        pass
    basis = torch.load(Path(base["basis"]), map_location="cpu").to(
        DEV, dtype=torch.float32)
    crand = random_content_basis(
        __import__("mlmemory.data", fromlist=["domain_vocab"]).domain_vocab(dom),
        c_dim=128, seed=0).to(DEV, dtype=torch.float32)
    print(f"\n##### CLOSURE-ABL {dom} on converged combo", flush=True)
    t0 = time.time()
    for tag in args.rows.split(","):
        if tag in done:
            print(f"  [{dom}] {tag:9s} already done {done[tag]['test_hr10']}",
                  flush=True)
            continue
        cfg = DataConfig(domain=dom, recent_len=base["R"], bank_max=base["B"])
        train, val, test, vocab = load_all(cfg, seed=0)
        rec = run_cell(dom, tag, base, ABL[tag], basis, crand,
                       train, val, test, vocab, args.seed)
        done[tag] = rec
        out.write_text(json.dumps(list(done.values()), indent=2, default=float))
        print(f"  [{dom}] {tag:9s} HR@10={rec['test_hr10']:.4f} "
              f"(val ep {rec['val_best_ep']}, gate {rec['gate']:.2f}, "
              f"{time.time()-t0:.0f}s cum)", flush=True)
        del train, val, test, vocab
    full = done.get("full", {}).get("test_hr10")
    print(f"\n  iron-rule check ({dom}, full={full}):")
    for t, r in done.items():
        if t != "full" and full:
            print(f"    {t:9s} {r['test_hr10']:.4f} "
                  f"{'DOWN' if r['test_hr10'] < full else 'UP  <-- VIOLATION'}")
    print(f"\nCLOSURE-ABL {dom} DONE")


if __name__ == "__main__":
    main()

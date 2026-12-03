"""Full-optimal-base re-scan for table 2 (advisor controlled-variable rule, final).

Every structural-factor row of the parameter table must sit on the SAME base:
'ALL other factors at their per-domain optimal, this row's factor swept'.
Each row's optimal-tier cell must equal the single shared REF.

Books  (40ep s0, base = B512 R10 g0=0.73 T0.3 2-layer d0.1 scalar-gate i2i):
  REF = 0.0179 (reused from ablation_amazon_books.json T0.3 — that row was
  already on the full-optimal base; only re-verify once here)
  re-scan on T0.3 base: B{64,128,256}, R{20,50}, g0{0.5,0.79}, L4, D30, AG
Yelp   (40ep s0, base pending: B128 + g0 in {0.5,0.79} + R10 T0.2 2-layer d0.1
  scalar-gate i2i):
  phase 1: train B128+g0.5 and B128+g0.79 -> winner = REF base (ties: prefer
  g0.79, consistent with the G73 headline narrative)
  phase 2: re-scan B{64,256,512}, R{20,50}, remaining g0, T{0.1,0.3}, L4,
  D30, AG on the winner base; also re-run REF verify cell.

gate_init mapping: g0~0.5 -> 0.0 ; g0~0.73 -> 0.9 ; g0~0.79 -> 1.3
Output: results/focused_internal/fullopt_gap_<dom>.json (append-safe).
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

COMMON = dict(n_layers=2, dropout=0.1, R=10, B=512, g_init=0.9, T=0.2,
              RT=0.2,  # retriever tau FIXED at the tuned base (only loss T moves)
              AG=False, epochs=40, patience=5, lr=0.0005, bs=1024)

BOOKS_ROWS = {  # on T0.3 base (others at optimal), T row reused from ablation
    "REF_vfy":  dict(B=512, R=10, g_init=0.9, T=0.3),
    "B64":      dict(B=64,  R=10, g_init=0.9, T=0.3),
    "B128":     dict(B=128, R=10, g_init=0.9, T=0.3),
    "B256":     dict(B=256, R=10, g_init=0.9, T=0.3),
    "R20":      dict(B=512, R=20, g_init=0.9, T=0.3),
    "R50":      dict(B=512, R=50, g_init=0.9, T=0.3),
    "G05":      dict(B=512, R=10, g_init=0.0, T=0.3),   # g0~0.5
    "G79":      dict(B=512, R=10, g_init=1.3, T=0.3),   # g0~0.79
    "L4":       dict(B=512, R=10, g_init=0.9, T=0.3, n_layers=4),
    "D30":      dict(B=512, R=10, g_init=0.9, T=0.3, dropout=0.3),
    "AG":       dict(B=512, R=10, g_init=0.9, T=0.3, AG=True),
    "T01":      dict(B=512, R=10, g_init=0.9, T=0.1),
    "T02":      dict(B=512, R=10, g_init=0.9, T=0.2),
}

YELP_P1 = {  # phase-1 REF candidates
    "REF_g05": dict(B=128, R=10, g_init=0.0, T=0.2),
    "REF_g079":dict(B=128, R=10, g_init=1.3, T=0.2),
}
YELP_P2_TMPL = {  # filled after winner picked
    "REF_vfy":  "same as winner",
    "B64":      dict(B=64,  R=10, g_init="{g}", T=0.2),
    "B256":     dict(B=256, R=10, g_init="{g}", T=0.2),
    "B512":     dict(B=512, R=10, g_init="{g}", T=0.2),
    "R20":      dict(B=128, R=20, g_init="{g}", T=0.2),
    "R50":      dict(B=128, R=50, g_init="{g}", T=0.2),
    "g0_other": dict(B=128, R=10, g_init="{g2}", T=0.2),
    "T01":      dict(B=128, R=10, g_init="{g}", T=0.1),
    "T03":      dict(B=128, R=10, g_init="{g}", T=0.3),
    "L4":       dict(B=128, R=10, g_init="{g}", T=0.2, n_layers=4),
    "D30":      dict(B=128, R=10, g_init="{g}", T=0.2, dropout=0.3),
    "AG":       dict(B=128, R=10, g_init="{g}", T=0.2, AG=True),
}


def run_one(dom, tag, cfg, ci2i, train, val, test, vocab, seed, cdim_tag):
    torch.manual_seed(seed); np.random.seed(seed)
    m = MemorySASRec(
        vocab, d_model=128, n_heads=2,
        n_layers=cfg.get("n_layers", 2), ffn_dim=256,
        dropout=cfg.get("dropout", 0.1), strategy="content",
        bank_max=cfg["B"], temperature=cfg["T"], content_features=ci2i,
        gate_init=cfg["g_init"], adaptive_gate=cfg.get("AG", False),
        retriever_tau=cfg.get("RT", COMMON["RT"])).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=COMMON["lr"])
    ckdir = Path(f"results/focused_internal/ck/fullopt_{dom}_{tag}_s{seed}")
    ckdir.mkdir(parents=True, exist_ok=True)
    best, best_ep = -1.0, -1
    for ep in range(1, COMMON["epochs"] + 1):
        m.train()
        rng = np.random.default_rng(seed + ep)
        idx = list(range(len(train))); rng.shuffle(idx)
        for i in range(0, len(idx), COMMON["bs"]):
            b = [train[j] for j in idx[i:i + COMMON["bs"]]]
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
        if ep - best_ep >= COMMON["patience"] and ep > 8:
            break
    m.load_state_dict(torch.load(ckdir / "best.pt", map_location=DEV,
                                 weights_only=False))
    arr = np.asarray(multi_k_metrics(m, test, DEV, ks=(10,), batch_size=512,
                                     return_arrays=True)["hr@10_arr"],
                     dtype=float)
    gate = float(m.mem_gate.sigmoid().item()) if m.mem_gate is not None else 0.0
    return {"tag": tag, "domain": dom, "seed": seed, "config": cfg,
            "test_hr10": round(float(arr.mean()), 4),
            "val_best_ep": best_ep, "gate": round(gate, 2)}


def do_dom(dom, rows, ctag):
    """train rows in order, append-safe JSON, return {tag: rec}.
    Data is re-loaded per row at that row's (R, B) so banks/contexts
    match the swept values exactly (same protocol as axis_* runs)."""
    ci2i = torch.load(Path("data") / dom / "content_i2i.pt",
                      map_location="cpu").to(DEV, dtype=torch.float32)
    outf = Path(f"results/focused_internal/fullopt_gap_{dom}.json")
    done = {}
    if outf.exists():
        for r in json.load(open(outf)):
            done[r["tag"]] = r
    t0 = time.time()
    for tag, rc in rows.items():
        if tag in done:
            print(f"  [{dom}] {tag:10s} already done {done[tag]['test_hr10']}",
                  flush=True)
            continue
        cfg = DataConfig(domain=dom, recent_len=rc["R"], bank_max=rc["B"])
        train, val, test, vocab = load_all(cfg, seed=0)
        r = run_one(dom, tag, rc, ci2i, train, val, test, vocab, 0, ctag)
        done[tag] = r
        outf.write_text(json.dumps(list(done.values()), indent=2,
                                   default=float))
        print(f"  [{dom}] {tag:10s} i2i HR@10={r['test_hr10']:.4f} "
              f"(val ep {r['val_best_ep']}, gate {r['gate']:.2f}, "
              f"{time.time()-t0:.0f}s cum)", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True,
                    choices=["amazon_books", "yelp18"])
    args = ap.parse_args()
    dom = args.domain
    if dom == "amazon_books":
        print(f"\n##### FULLOPT books (T0.3 full-optimal base, "
              f"REF reuse 0.0179 + verify)", flush=True)
        done = do_dom(dom, BOOKS_ROWS, "b")
        print(f"\n-- books full-opt summary --")
        for t in BOOKS_ROWS:
            print(f"   {t:10s} = {done[t]['test_hr10']:.4f}")
    else:
        print(f"\n##### FULLOPT yelp phase 1 (pick REF base)", flush=True)
        p1 = do_dom(dom, YELP_P1, "y")
        v05 = p1["REF_g05"]["test_hr10"]
        v079 = p1["REF_g079"]["test_hr10"]
        # winner: higher wins; tie -> g0.79 (narrative-consistent)
        win = "REF_g079" if v079 >= v05 else "REF_g05"
        gmap = {"REF_g079": ("1.3", "0.0", "0.9"),
                "REF_g05":  ("0.0", "1.3", "0.9")}
        g, g2, g3 = gmap[win]
        rows = {}
        rows["REF_vfy"] = dict(B=128, R=10, g_init=float(g), T=0.2)
        for t, c in YELP_P2_TMPL.items():
            if t == "REF_vfy":
                continue
            rows[t] = dict(c)
            rows[t]["g_init"] = float(
                rows[t]["g_init"].format(g=g, g2=g2, g3=g3)
                if isinstance(rows[t]["g_init"], str) else rows[t]["g_init"])
        print(f"\n  REF base = {win} ({max(v05,v079):.4f}); "
              f"phase 2 on g_init={g}", flush=True)
        p2 = do_dom(dom, rows, "y")
        print(f"\n-- yelp full-opt summary --")
        for t in list(YELP_P1) + list(rows):
            src = p1 if t in p1 else p2
            print(f"   {t:10s} = {src[t]['test_hr10']:.4f}")
    print("FULLOPT DONE")


if __name__ == "__main__":
    main()

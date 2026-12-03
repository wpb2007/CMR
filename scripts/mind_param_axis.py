"""Mind (news) parameter grid to fill the missing news column of the
parameter-comparison table.  G73 reference = gate_init=0.9 (g0=0.73),
2 layers, dropout 0.1, T=0.1, R=10, B=512, 40ep s0; content basis =
frozen LLM2Vec (data/mind/content.pt).  160ep (P160) already exists in
p160_mind.json.

Group A: epochs(80) + B(64/128/256) + R(20/50)        -> 6 configs
Group B: ref40(i2i/random/none) + g0(0.5/0.79) + T(0.2/0.3)
         + layers(4) + dropout(0.3) + per-item gate    -> 10 configs

Output: results/focused_internal/mind_axis.json (append-safe, one row
per config; 40ep configs use patience 5, 80ep uses patience 10).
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

GEO = dict(recent_len=10, bank_max=512, epochs=40, lr=0.001,
           temperature=0.1, batch_size=256)
REF = dict(n_layers=2, dropout=0.1, gate_init=0.9, adaptive_gate=False,
           temperature=GEO["temperature"])

CONFIGS = {
    # group A
    "ep80":  dict(n_layers=2, dropout=0.1, gate_init=0.9, adaptive_gate=False,
                  epochs=80, patience=10, bank_max=512, recent_len=10,
                  temperature=0.1, variant="content_i2i"),
    "B64":   dict(n_layers=2, dropout=0.1, gate_init=0.9, adaptive_gate=False,
                  epochs=40, patience=5, bank_max=64, recent_len=10,
                  temperature=0.1, variant="content_i2i"),
    "B128":  dict(n_layers=2, dropout=0.1, gate_init=0.9, adaptive_gate=False,
                  epochs=40, patience=5, bank_max=128, recent_len=10,
                  temperature=0.1, variant="content_i2i"),
    "B256":  dict(n_layers=2, dropout=0.1, gate_init=0.9, adaptive_gate=False,
                  epochs=40, patience=5, bank_max=256, recent_len=10,
                  temperature=0.1, variant="content_i2i"),
    "R20":   dict(n_layers=2, dropout=0.1, gate_init=0.9, adaptive_gate=False,
                  epochs=40, patience=5, bank_max=512, recent_len=20,
                  temperature=0.1, variant="content_i2i"),
    "R50":   dict(n_layers=2, dropout=0.1, gate_init=0.9, adaptive_gate=False,
                  epochs=40, patience=5, bank_max=512, recent_len=50,
                  temperature=0.1, variant="content_i2i"),
    # group B
    "ref40_i2i":   dict(n_layers=2, dropout=0.1, gate_init=0.9,
                        adaptive_gate=False, epochs=40, patience=5,
                        bank_max=512, recent_len=10, temperature=0.1,
                        variant="content_i2i"),
    "ref40_random":dict(n_layers=2, dropout=0.1, gate_init=0.9,
                        adaptive_gate=False, epochs=40, patience=5,
                        bank_max=512, recent_len=10, temperature=0.1,
                        variant="random"),
    "ref40_none":  dict(n_layers=2, dropout=0.1, gate_init=0.0,
                        adaptive_gate=False, epochs=40, patience=5,
                        bank_max=512, recent_len=10, temperature=0.1,
                        variant="none"),
    "g05": dict(n_layers=2, dropout=0.1, gate_init=0.0, adaptive_gate=False,
                epochs=40, patience=5, bank_max=512, recent_len=10,
                temperature=0.1, variant="content_i2i"),
    "g9":  dict(n_layers=2, dropout=0.1, gate_init=1.3, adaptive_gate=False,
                epochs=40, patience=5, bank_max=512, recent_len=10,
                temperature=0.1, variant="content_i2i"),
    "T02": dict(n_layers=2, dropout=0.1, gate_init=0.9, adaptive_gate=False,
                epochs=40, patience=5, bank_max=512, recent_len=10,
                temperature=0.2, variant="content_i2i"),
    "T03": dict(n_layers=2, dropout=0.1, gate_init=0.9, adaptive_gate=False,
                epochs=40, patience=5, bank_max=512, recent_len=10,
                temperature=0.3, variant="content_i2i"),
    "L4":  dict(n_layers=4, dropout=0.1, gate_init=0.9, adaptive_gate=False,
                epochs=40, patience=5, bank_max=512, recent_len=10,
                temperature=0.1, variant="content_i2i"),
    "D30": dict(n_layers=2, dropout=0.3, gate_init=0.9, adaptive_gate=False,
                epochs=40, patience=5, bank_max=512, recent_len=10,
                temperature=0.1, variant="content_i2i"),
    "AG":  dict(n_layers=2, dropout=0.1, gate_init=0.9, adaptive_gate=True,
                epochs=40, patience=5, bank_max=512, recent_len=10,
                temperature=0.1, variant="content_i2i"),
}
GROUPS = {"A": ["ep80","B64","B128","B256","R20","R50"],
          "B": ["ref40_i2i","ref40_random","ref40_none","g05","g9","T02",
                "T03","L4","D30","AG"]}


def run_one(tag, c, ci2i):
    g = dict(GEO)
    g["recent_len"] = c["recent_len"]; g["bank_max"] = c["bank_max"]
    train, val, test, vocab = load_all(DataConfig(
        domain="mind", recent_len=c["recent_len"], bank_max=c["bank_max"]),
        seed=0)
    torch.manual_seed(0); np.random.seed(0)
    m = MemorySASRec(
        vocab, d_model=128, n_heads=2, n_layers=c["n_layers"],
        ffn_dim=256, dropout=c["dropout"],
        strategy="content" if c["variant"] == "content_i2i"
                  else ("none" if c["variant"] == "none" else "random"),
        bank_max=c["bank_max"], temperature=c["temperature"],
        content_features=ci2i if c["variant"] == "content_i2i" else None,
        gate_init=c["gate_init"], adaptive_gate=c["adaptive_gate"],
        retriever_tau=c["temperature"]).to(DEV)
    opt = torch.optim.Adam(m.parameters(), lr=g["lr"])
    ckdir = Path(f"results/focused_internal/ck/mindx_{tag}")
    ckdir.mkdir(parents=True, exist_ok=True)
    best, best_ep = -1.0, -1
    for ep in range(1, c["epochs"] + 1):
        m.train()
        rng = np.random.default_rng(1000 + ep)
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
        vhr = multi_k_metrics(m, val, DEV, ks=(10,),
                              batch_size=512)["hr@10"]
        if vhr > best:
            best, best_ep = vhr, ep
            torch.save(m.state_dict(), ckdir / "best.pt")
        if ep - best_ep >= c["patience"] and ep > 8:
            break
    m.load_state_dict(torch.load(ckdir / "best.pt", map_location=DEV,
                                 weights_only=False))
    nonnull = np.array([s.bank_mask.any() for s in test])
    arr = np.asarray(multi_k_metrics(m, test, DEV, ks=(10,),
                                      batch_size=512,
                                      return_arrays=True)["hr@10_arr"],
                      dtype=float)
    gate = float(m.mem_gate.sigmoid().item()) \
        if getattr(m, "mem_gate", None) is not None else 0.0
    out = {"tag": tag, "config": c, "test_hr10": round(float(arr.mean()), 4),
           "test_hr10_nonnull": round(float(arr[nonnull].mean()), 4),
           "val_best_ep": best_ep, "gate": round(gate, 2),
           "seed": 0, "domain": "mind"}
    print(f"  [mind/{tag}] {c['variant']} HR@10={out['test_hr10']:.4f} "
          f"(nonnull {out['test_hr10_nonnull']:.4f}, val ep {best_ep}, "
          f"gate {gate:.2f}) {time.strftime('%H:%M:%S')}", flush=True)
    del m, arr
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=["A", "B"])
    args = ap.parse_args()
    ci2i = torch.load(Path("data/mind/content.pt"),
                      map_location="cpu").to(DEV, dtype=torch.float32)
    out_path = Path("results/focused_internal/mind_axis.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if out_path.exists():
        for r in json.load(open(out_path)):
            existing[r["tag"]] = r
    for tag in GROUPS[args.group]:
        if tag in existing:
            print(f"  [mind/{tag}] already done: {existing[tag]['test_hr10']}",
                  flush=True)
            continue
        existing[tag] = run_one(tag, CONFIGS[tag], ci2i)
    out_path.write_text(json.dumps(list(existing.values()), indent=2,
                                    default=float))
    print(f"\nGROUP {args.group} DONE")


if __name__ == "__main__":
    main()

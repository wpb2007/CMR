"""
Supplementary experiments (all single-domain, default amazon_books).

  S1. efficiency      params / forward FLOPs / inference latency per model
                      variant (none vs sim vs content), same architecture.
  S2. learnable tau   inspect the converged log-temperature of the sim /
                      content retrievers across seeds (is retrieval sharp
                      or diffuse?).
  S3. weight profile  on a fixed evaluation batch, report bank-weight
                      entropy and top-5 weight mass for each strategy,
                      to show *how* the module reads memory.
  S4. content basis   content vs null-basis (zero content): does the
                      content signal itself matter, or only the retrieval
                      structure?

Everything is read-only over already-trained best checkpoints; it does
NOT train.  Run AFTER main_experiment.py / ablation.py for the domain.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from mlmemory.data import DataConfig, load_all, DATASETS
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="amazon_books")
    p.add_argument("--strategy", default="sim")
    p.add_argument("--seeds", default="0")
    p.add_argument("--bank_max", type=int, default=256)
    p.add_argument("--recent_len", type=int, default=20)
    p.add_argument("--out", default="results/supplementary")
    p.add_argument("--ckdir", default="results")
    p.add_argument("--null_basis", default=None,
                   help="path to a zeroed content tensor for S4")
    return p.parse_args()


def _load(cfg, strat, seed, vocab, device, cdir, content=None):
    ck = Path(cdir) / f"best_{strat}_{cfg.domain}_s{seed}.pt"
    m = MemorySASRec(vocab, d_model=128, n_heads=2, n_layers=2,
                     ffn_dim=256, strategy=strat,
                     bank_max=cfg.bank_max, temperature=0.1,
                     content_features=content).to(device)
    m.load_state_dict(torch.load(ck, map_location=device,
                                 weights_only=False))
    return m


def _flops_forward(model, ctx, bank, bm):
    """Rough FLOPs of one forward (attention + FFN + scoring)."""
    B, L, D = ctx.shape[0], ctx.shape[1], 128
    n_layers = len(model.blocks)
    attn = 4 * n_layers * B * L * D * D
    ffn = 4 * n_layers * B * L * D * D   # 2 linear layers ~ 2*D*ffn*2
    emb = 2 * B * L * D
    total = attn + ffn + emb
    return int(total)


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = DataConfig(domain=args.domain, recent_len=args.recent_len,
                    bank_max=args.bank_max)
    train, val, test, vocab = load_all(cfg, seed=0)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    from mlmemory.content import content_basis_for_domain
    content = torch.load(content_basis_for_domain(args.domain, vocab, c_dim=128),
                         map_location="cpu") \
        if args.strategy == "content" else None

    # --- S1 efficiency + S2 tau + S3 weight profile ---------------------
    rows = []
    sample = test[:512]
    ctx = torch.stack([s.context for s in sample]).to(device)
    bank = torch.stack([s.bank for s in sample]).to(device)
    bm = torch.stack([s.bank_mask for s in sample]).to(device)
    for seed in [int(x) for x in args.seeds.split(",")]:
        for strat in ("none", args.strategy):
            m = _load(cfg, strat, seed, vocab, device, args.ckdir, content)
            n_params = sum(p.numel() for p in m.parameters())
            flops = _flops_forward(m, ctx, bank, bm)
            # latency
            with torch.no_grad():
                for _ in range(3):
                    m.topk_scores(ctx, bank, bm, k=20)
                import time
                t0 = time.time()
                reps = 20
                for _ in range(reps):
                    m.topk_scores(ctx, bank, bm, k=20)
                lat = (time.time() - t0) / reps
            # learnable temperature / lambda
            extra = {}
            if hasattr(m.strategy_module, "log_tau"):
                extra["tau"] = float(m.strategy_module.log_tau.exp())
            if hasattr(m.strategy_module, "log_lambda"):
                extra["lambda"] = float(m.strategy_module.log_lambda.exp())
            # weight profile on the eval batch.
            # forward returns (h, m, w); w is the (B, bank_max) bank-weight
            # matrix (m is the (B, D) aggregated memory token).  Rows whose
            # bank has no valid slot (MIND: ~half of impressions) carry all
            # zero weights and are excluded from the profile.
            with torch.no_grad():
                _, _, mw = m(ctx, bank, bm)
            wsum = mw.sum(dim=1, keepdim=True)
            has = (wsum.squeeze(1) > 0)
            if bool(has.any()):
                wsel = mw[has] / wsum[has].clamp_min(1e-9)
                ent = float(-(wsel.clamp_min(1e-9) *
                              wsel.clamp_min(1e-9).log()).sum(1).mean())
                top5 = float(wsel.topk(5, dim=1).values.sum(1).mean())
            else:
                # 'none': bank weights are all zero by design
                ent, top5 = 0.0, 0.0
            rows.append({
                "strategy": strat, "seed": seed, "domain": args.domain,
                "params_M": round(n_params / 1e6, 3),
                "flops_forward": flops,
                "latency_ms_per_batch": round(lat * 1000, 1),
                "bank_entropy_mean": round(float(ent), 4),
                "bank_top5_mass": round(float(top5), 4),
                **extra,
            })
    Path(out_dir / f"supplementary_{args.domain}.json").write_text(
        json.dumps(rows, indent=2))
    for r in rows:
        print(r)

    # --- S4 content vs null basis (needs a content-trained model) --------
    if args.strategy == "content" and args.null_basis:
        null = torch.load(args.null_basis, map_location="cpu")
        base = _load(cfg, "content",
                     int(args.seeds.split(",")[0]), vocab, device, args.ckdir,
                     content)
        # temporarily swap content basis to null and re-score test
        base.content_features.data.copy_(null.to(base.content_features.device))
        res = multi_k_metrics(base, test, device, ks=(10,),
                              batch_size=512)
        print(f"[S4] content->null-basis HR@10={res['hr@10']:.4f}")
        rows.append({"strategy": "content_null_basis",
                     "hr10": res["hr@10"], "domain": args.domain})
        Path(out_dir / f"supplementary_{args.domain}.json").write_text(
            json.dumps(rows, indent=2))

    print(f"\nwrote {out_dir}/supplementary_{args.domain}.json")


if __name__ == "__main__":
    main()

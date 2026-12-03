"""
Paired significance tests on the LCF test set.

For a given domain, loads two best-checkpoints (strategy X vs strategy Y,
same seed) and scores the *identical* per-user test samples with both.
Paired tests (per user):
    - paired t-test on per-user HR@10 and NDCG@10 differences
    - Wilcoxon signed-rank test on the same pairs (H0: median diff = 0)

Outputs results/<out_prefix>/significance.csv:
    domain, seed, metric, baseline, challenger, mean_base, mean_chall,
    paired_t_stat, paired_t_p, wilcoxon_stat, wilcoxon_p, n, win/lose/tie

Usage:
    python -m scripts.significance --domain amazon_books \
        --challengers sim,recency,content,random --baseline none \
        --seeds 0,1,2 --out results/main
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy import stats

from mlmemory.content import content_basis_for_domain
from mlmemory.data import DataConfig, load_all, domain_vocab, DATASETS
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="ml-1m", choices=sorted(DATASETS))
    p.add_argument("--challengers", default="sim,recency,content,random")
    p.add_argument("--baseline", default="none")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--bank_max", type=int, default=256)
    p.add_argument("--recent_len", type=int, default=20)
    p.add_argument("--out", default="results/main")
    p.add_argument("--ckdir", default="results",
                   help="directory holding best_<strategy>_<domain>_s<seed>.pt")
    return p.parse_args()


def load_model(strategy, domain, seed, cfg, vocab, device, cdir, content):
    ckpt = Path(cdir) / f"best_{strategy}_{domain}_s{seed}.pt"
    model = MemorySASRec(vocab, d_model=128, n_heads=2, n_layers=2,
                         ffn_dim=256, strategy=strategy,
                         bank_max=cfg.bank_max, temperature=0.1,
                         content_features=content).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    return model


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = DataConfig(domain=args.domain, recent_len=args.recent_len,
                     bank_max=args.bank_max)
    train, val, test, vocab = load_all(cfg, seed=0)
    seeds = [int(s) for s in args.seeds.split(",")]
    challengers = args.challengers.split(",")
    content = torch.load(content_basis_for_domain(args.domain, vocab, c_dim=128),
                          map_location="cpu")

    rows = []
    for seed in seeds:
        base = load_model(args.baseline, args.domain, seed, cfg, vocab,
                          device, args.ckdir, content)
        base_res = multi_k_metrics(base, test, device, ks=(10,),
                                   batch_size=512, return_arrays=True)
        base_hr, base_nd = base_res["hr@10_arr"], base_res["ndcg@10_arr"]
        for strat in challengers:
            ch = load_model(strat, args.domain, seed, cfg, vocab,
                            device, args.ckdir, content)
            ch_res = multi_k_metrics(ch, test, device, ks=(10,),
                                     batch_size=512, return_arrays=True)
            ch_hr, ch_nd = ch_res["hr@10_arr"], ch_res["ndcg@10_arr"]
            del ch
            for name, a, b in [("hr10", base_hr, ch_hr),
                                ("ndcg10", base_nd, ch_nd)]:
                diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
                n = len(diff)
                t_stat, t_p = stats.ttest_rel(np.asarray(b), np.asarray(a))
                mask = diff != 0
                if mask.sum() > 1:
                    w_stat, w_p = stats.wilcoxon(
                        np.asarray(b)[mask], np.asarray(a)[mask])
                else:
                    w_stat, w_p = 0.0, 1.0
                win = int((diff > 0).sum())
                lose = int((diff < 0).sum())
                rows.append({
                    "domain": args.domain, "seed": seed, "metric": name,
                    "baseline": args.baseline, "challenger": strat,
                    "mean_base": float(np.mean(a)), "mean_chall": float(np.mean(b)),
                    "delta": float(np.mean(diff)),
                    "paired_t_stat": float(t_stat), "paired_t_p": float(t_p),
                    "wilcoxon_stat": float(w_stat), "wilcoxon_p": float(w_p),
                    "n": n, "win": win, "lose": lose, "tie": n - win - lose,
                })
            del ch_hr, ch_nd
        del base
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"significance_{args.domain}.csv"
    cols = ["domain", "seed", "metric", "baseline", "challenger",
            "mean_base", "mean_chall", "delta", "paired_t_stat",
            "paired_t_p", "wilcoxon_stat", "wilcoxon_p", "n",
            "win", "lose", "tie"]
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out}")
    for r in rows:
        sig = "*" if r["paired_t_p"] < 0.05 else " "
        print(f"  {sig} {r['challenger']:8s} vs {r['baseline']:5s} "
              f"{r['metric']}: {r['mean_base']:.4f} -> {r['mean_chall']:.4f} "
              f"(t p={r['paired_t_p']:.2e}, W p={r['wilcoxon_p']:.2e}, "
              f"seed={r['seed']})")


if __name__ == "__main__":
    main()

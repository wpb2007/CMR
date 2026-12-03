"""
Mind-specific honest-reporting test (v2 prompt requirement):
about half of MIND eval impressions have an EMPTY memory bank, which
dilutes global paired metrics.  This script recomputes the paired
t-test / Wilcoxon on the SUBSET of test samples with a non-empty bank
(bank_mask.sum() > 0) only, so the mechanism's gain on the samples
where it actually acts is reported separately.

Usage:
    python -m scripts.mind_nonnull_sig --domain mind --bank_max 512 \
        --recent_len 10 --ckdir results/opt2
"""
from __future__ import annotations
import argparse
import numpy as np
import torch
from scipy import stats

from mlmemory.data import DataConfig, load_all
from mlmemory.model import MemorySASRec
from mlmemory.metrics import multi_k_metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="mind")
    p.add_argument("--challenger", default="content")
    p.add_argument("--baseline", default="none")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--bank_max", type=int, default=512)
    p.add_argument("--recent_len", type=int, default=10)
    p.add_argument("--ckdir", default="results/opt2")
    return p.parse_args()


def load_model(strategy, domain, seed, cfg, vocab, device, cdir, content):
    from pathlib import Path
    ck = Path(cdir) / f"best_{strategy}_{domain}_s{seed}.pt"
    m = MemorySASRec(vocab, d_model=128, n_heads=2, n_layers=2, ffn_dim=256,
                     strategy=strategy, bank_max=cfg.bank_max,
                     temperature=0.1, content_features=content).to(device)
    m.load_state_dict(torch.load(ck, map_location=device, weights_only=False))
    return m


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = DataConfig(domain=args.domain, recent_len=args.recent_len,
                     bank_max=args.bank_max)
    train, val, test, vocab = load_all(cfg, seed=0)
    from mlmemory.content import content_basis_for_domain
    content = torch.load(content_basis_for_domain(args.domain, vocab, c_dim=128),
                         map_location="cpu")
    nonnull = [i for i, s in enumerate(test) if int(s.bank_mask.sum()) > 0]
    print(f"mind test: {len(test)} samples, {len(nonnull)} with non-empty bank "
          f"({100.0*len(nonnull)/max(len(test),1):.1f}%)")
    for seed in [int(s) for s in args.seeds.split(",")]:
        base = load_model(args.baseline, args.domain, seed, cfg, vocab, device,
                          args.ckdir, content)
        chall = load_model(args.challenger, args.domain, seed, cfg, vocab, device,
                           args.ckdir, content)
        sub = [test[i] for i in nonnull]
        br = multi_k_metrics(base, sub, device, ks=(10,), batch_size=512,
                             return_arrays=True)
        cr = multi_k_metrics(chall, sub, device, ks=(10,), batch_size=512,
                             return_arrays=True)
        a, b = np.array(br["hr@10_arr"], dtype=float), np.array(cr["hr@10_arr"], dtype=float)
        t_stat, t_p = stats.ttest_rel(b, a)
        diff = b - a
        mask = diff != 0
        if mask.sum() > 1:
            w_stat, w_p = stats.wilcoxon(b[mask], a[mask])
        else:
            w_stat, w_p = 0.0, 1.0
        print(f"seed={seed} non-null subset n={len(sub)}: "
              f"{args.baseline} HR@10={a.mean():.4f} -> {args.challenger} "
              f"{b.mean():.4f}  (paired t p={t_p:.2e}, W p={w_p:.2e}, "
              f"win/lose/tie={int((diff>0).sum())}/{int((diff<0).sum())}/{int((diff==0).sum())})")
        del base, chall


if __name__ == "__main__":
    main()

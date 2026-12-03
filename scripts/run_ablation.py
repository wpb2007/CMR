"""Batch runner: train a grid of (strategy x bank_max x recent_len) configs
and aggregate results into results/summary.csv.

Usage:
    python -m scripts.run_ablation --strategies sim,none,random --bank_maxes 64,256 \
        --recent_lense 20 --epochs 30

Each config writes results/<strategy>_b<bank_max>_r<recent_len>.json and a
checkpoint at results/best_<strategy>.pt (reused across configs of the
same strategy; rerun train.py individually if you need separate ckpts).
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--strategies", default="none,sim,recency,random")
    p.add_argument("--bank_maxes", default="64,128,256,512")
    p.add_argument("--recent_lense", default="20")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true",
                   help="skip configs whose result json already exists")
    return p.parse_args()


def main():
    args = parse_args()
    strategies = args.strategies.split(",")
    bank_maxes = [int(x) for x in args.bank_maxes.split(",")]
    recent_lense = [int(x) for x in args.recent_lense.split(",")]
    rows = []
    for strategy in strategies:
        for bank_max in bank_maxes:
            for recent_len in recent_lense:
                tag = f"{strategy}_b{bank_max}_r{recent_len}"
                out = Path(f"results/{tag}.json")
                if args.resume and out.exists():
                    d = json.loads(out.read_text(encoding="utf-8"))
                    rows.append({
                        "config": tag, "strategy": strategy, "bank_max": bank_max,
                        "recent_len": recent_len, "best_epoch": d["best_epoch"],
                        "test_hr@10": d["test_hr@10"], "test_ndcg@10": d["test_ndcg@10"],
                    })
                    print(f"[skip] {tag} (exists)", flush=True)
                    continue
                cmd = [sys.executable, "-m", "scripts.train",
                       "--strategy", strategy, "--bank_max", str(bank_max),
                       "--recent_len", str(recent_len), "--epochs", str(args.epochs),
                       "--lr", str(args.lr), "--temperature", str(args.temperature),
                       "--seed", str(args.seed), "--out", str(out)]
                print(f"===== running {tag} =====", flush=True)
                r = subprocess.run(cmd)
                if r.returncode != 0:
                    print(f"[fail] {tag} rc={r.returncode}", flush=True)
                    continue
                d = json.loads(out.read_text(encoding="utf-8"))
                rows.append({
                    "config": tag, "strategy": strategy, "bank_max": bank_max,
                    "recent_len": recent_len, "best_epoch": d["best_epoch"],
                    "test_hr@10": d["test_hr@10"], "test_ndcg@10": d["test_ndcg@10"],
                })
    cols = ["config", "strategy", "bank_max", "recent_len",
            "best_epoch", "test_hr@10", "test_ndcg@10"]
    with open("results/summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote results/summary.csv ({len(rows)} rows)")
    for r in rows:
        print(f"  {r['config']:24s} HR@10={r['test_hr@10']:.4f} "
              f"NDCG@10={r['test_ndcg@10']:.4f} (epoch {r['best_epoch']})")


if __name__ == "__main__":
    main()

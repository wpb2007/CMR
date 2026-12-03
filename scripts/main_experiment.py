"""
Main experiment: multi-domain main table + seed statistics.

Grid:  domain in {ml-1m, amazon_books, yelp18, mind}
       strategy in {none, random, recency, sim, content}
       seed in {0, 1, 2}
       fixed geometry: bank_max=256, recent_len=20

    - ml-1m / amazon_books / yelp18: LCF user-level protocol
    - mind: impression-level protocol (each eval impression keeps its
      own frozen history; selection ids select, final ids test)

The 'content' strategy automatically uses the REAL LLM2Vec news-title
semantics on mind, and seeded random projections elsewhere.

Each config runs scripts/train.py and lands in
    results/main/<domain>/<strategy>_s<seed>.json
The runner supports --resume and aggregates:
    results/main/main_table.{md,csv}
Significance tests: scripts/significance.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from mlmemory.content import content_basis_for_domain
from mlmemory.data import domain_vocab, DATASETS

DOMAINS = ["ml-1m", "amazon_books", "yelp18", "mind"]
STRATEGIES = ["none", "random", "recency", "sim", "content"]
SEEDS = [0, 1, 2]
BANK_MAX = 256
RECENT_LEN = 20
LR = 0.002
TEMPERATURE = 0.1
BATCH_SIZE = 512
# per-domain epochs (bigger corpora / noisier val get fewer epochs;
# mind has a huge candidate space so it trains a bit longer)
DOMAIN_EPOCHS = {"ml-1m": 20, "amazon_books": 15, "yelp18": 15, "mind": 20}
DOMAIN_BATCH = {"ml-1m": 512, "amazon_books": 1024, "yelp18": 1024,
                "mind": 256}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--domains", default=",".join(DOMAINS))
    p.add_argument("--strategies", default=",".join(STRATEGIES))
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--bank_max", type=int, default=BANK_MAX)
    p.add_argument("--recent_len", type=int, default=RECENT_LEN)
    p.add_argument("--lr", type=float, default=LR)
    p.add_argument("--temperature", type=float, default=TEMPERATURE)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--aggregate_only", action="store_true")
    return p.parse_args()


def run_one(dom, strat, seed, args, content_paths):
    out = Path(f"results/main/{dom}/{strat}_s{seed}.json")
    if args.resume and out.exists():
        return out
    cmd = [sys.executable, "-m", "scripts.train",
           "--domain", dom, "--strategy", strat,
           "--bank_max", str(args.bank_max),
           "--recent_len", str(args.recent_len),
           "--epochs", str(DOMAIN_EPOCHS.get(dom, 15)),
           "--lr", str(args.lr),
           "--temperature", str(args.temperature),
           "--batch_size", str(DOMAIN_BATCH.get(dom, 512)),
           "--seed", str(seed),
           "--out", str(out)]
    if strat == "content":
        cmd += ["--content", content_paths[dom]]
    print(f"\n##### {out} #####", flush=True)
    r = subprocess.run(cmd)
    return out if out.exists() else None


def aggregate(args):
    domains = args.domains.split(",")
    strategies = args.strategies.split(",")
    seeds = args.seeds.split(",")
    rows = []
    for dom in domains:
        for strat in strategies:
            vals = {k: [] for k in ("hr5", "hr10", "ndcg10")}
            found = 0
            for s in seeds:
                f = Path(f"results/main/{dom}/{strat}_s{s}.json")
                if not f.exists():
                    continue
                d = json.loads(f.read_text(encoding="utf-8"))
                json_key = {"hr5": "test_hr@5", "hr10": "test_hr@10",
                            "ndcg10": "test_ndcg@10"}
                for k in ("hr5", "hr10", "ndcg10"):
                    vals[k].append(d[json_key[k]])
                found += 1
            if found == 0:
                continue
            import statistics as st
            row = {"domain": dom, "strategy": strat, "n_seeds": found}
            for k in ("hr5", "hr10", "ndcg10"):
                row[f"mean_{k}"] = st.mean(vals[k])
                row[f"std_{k}"] = st.stdev(vals[k]) if found > 1 else 0.0
            rows.append(row)
    Path("results/main").mkdir(parents=True, exist_ok=True)
    cols = ["domain", "strategy", "n_seeds", "mean_hr5", "std_hr5",
            "mean_hr10", "std_hr10", "mean_ndcg10", "std_ndcg10"]
    with open("results/main/main_table.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    lines = ["| domain | strategy | seeds | HR@5 | HR@10 | NDCG@10 |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['domain']} | {r['strategy']} | {r['n_seeds']} | "
            f"{r['mean_hr5']:.4f} | {r['mean_hr10']:.4f} | "
            f"{r['mean_ndcg10']:.4f} |")
    Path("results/main/main_table.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print("wrote results/main/main_table.{csv,md}")


def main():
    args = parse_args()
    content_paths = {}
    domains = args.domains.split(",")
    if not args.aggregate_only:
        for dom in domains:
            vocab = domain_vocab(dom)
            content_paths[dom] = content_basis_for_domain(dom, vocab,
                                                          c_dim=128)
            print(f"[content] {dom}: {content_paths[dom]} (vocab={vocab})")
        for dom in domains:
            for strat in args.strategies.split(","):
                for seed in args.seeds.split(","):
                    out = run_one(dom, strat, int(seed), args, content_paths)
                    if out is None:
                        print(f"[skip/fail] {dom} {strat} s{seed}", flush=True)
    aggregate(args)


if __name__ == "__main__":
    main()

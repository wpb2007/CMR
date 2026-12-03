"""
Ablation experiment.

Axis (all on one domain; geometry bank_max=256, recent_len=20,
seeds 0/1/2):

  A. retrieval strategy        none / random / recency / sim / content
  B. memory capacity B         64 / 128 / 256 / 512      (strategy=sim)
  C. context window R          10 / 20 / 50              (strategy=sim)
  D. module components         - mem_proj  (sim --no_mem_proj)
                                - learnable temperature (sim --fixed_temp)
  E. content basis             content strategy with:
                                - real basis   (LLM2Vec on mind; seeded
                                 random projection elsewhere)
                                - random basis  (force the random seed basis
                                 on mind: shows the content *signal*
                                 matters, not just a different projection)
                                - null basis    (all-zero content: retrieval
                                 degenerates to uniform; lower bound)

Outputs per-config JSON under results/ablation/<domain>/ and a
consolidated results/ablation/<domain>/ablation_table.{csv,md}.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

import torch

from mlmemory.content import content_basis_for_domain, random_content_basis
from mlmemory.data import domain_vocab

DOMAIN_EPOCHS = {"ml-1m": 20, "amazon_books": 15, "yelp18": 15, "mind": 20}
DOMAIN_BATCH = {"ml-1m": 512, "amazon_books": 1024, "yelp18": 1024,
                "mind": 256}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="mind")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=None,
                   help="default: per-domain value")
    p.add_argument("--base_strategies", default="none,random,recency,sim,content")
    p.add_argument("--bank_maxes", default="64,128,256,512")
    p.add_argument("--recent_lense", default="10,20,50")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--aggregate_only", action="store_true")
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=None,
                   help="default: per-domain value")
    return p.parse_args()


def _vocab(domain):
    return domain_vocab(domain)


def _epochs(args):
    return args.epochs if args.epochs else DOMAIN_EPOCHS.get(args.domain, 15)


def _batch(args):
    return args.batch_size if args.batch_size else DOMAIN_BATCH.get(args.domain, 512)


def _cmd(domain, strategy, extra, seed, out, args, content_path):
    return [sys.executable, "-m", "scripts.train",
            "--domain", domain, "--strategy", strategy,
            "--bank_max", "256", "--recent_len", "20",
            "--epochs", str(_epochs(args)),
            "--batch_size", str(_batch(args)),
            "--lr", str(args.lr), "--temperature", str(args.temperature),
            "--seed", str(seed), "--out", out,
            *(["--content", content_path] if strategy == "content" else []),
            *extra]


def _basis_paths(args):
    """Return {label: path} for the E-axis content bases."""
    dom = args.domain
    vocab = _vocab(dom)
    paths = {}
    paths["real"] = content_basis_for_domain(dom, vocab, c_dim=128)
    rng_basis = random_content_basis(vocab, c_dim=128, seed=12345)
    p = Path(f"results/ablation/{dom}/basis_random.pt")
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(rng_basis, p)
    paths["random_basis"] = str(p)
    null_basis = torch.zeros(vocab, 128)
    p = Path(f"results/ablation/{dom}/basis_null.pt")
    torch.save(null_basis, p)
    paths["null_basis"] = str(p)
    return paths


def run_grid(args, content_paths):
    dom = args.domain
    seeds = [int(s) for s in args.seeds.split(",")]
    real = content_paths["real"]
    tasks = []
    # A. strategies
    for strat in args.base_strategies.split(","):
        for s in seeds:
            cp = real if strat == "content" else None
            tasks.append((f"A_{strat}", strat, [], s, cp,
                         f"results/ablation/{dom}/A_{strat}_s{s}.json"))
    # B. bank capacity (strategy = sim)
    for B in args.bank_maxes.split(","):
        for s in seeds:
            tasks.append((f"B_b{B}", "sim", ["--bank_max", B], s, None,
                         f"results/ablation/{dom}/B_b{B}_s{s}.json"))
    # C. context window (strategy = sim)
    for R in args.recent_lense.split(","):
        for s in seeds:
            tasks.append((f"C_r{R}", "sim", ["--recent_len", R], s, None,
                         f"results/ablation/{dom}/C_r{R}_s{s}.json"))
    # D. components (strategy = sim)
    for s in seeds:
        tasks.append((f"D_noproj", "sim", ["--no_mem_proj"], s, None,
                     f"results/ablation/{dom}/D_noproj_s{s}.json"))
        tasks.append((f"D_fixed_temp", "sim", ["--fixed_temp"], s, None,
                     f"results/ablation/{dom}/D_fixed_temp_s{s}.json"))
    # E. content basis (strategy = content, different bases)
    for label in ("real", "random_basis", "null_basis"):
        for s in seeds:
            tasks.append((f"E_{label}", "content", [], s,
                         content_paths[label],
                         f"results/ablation/{dom}/E_{label}_s{s}.json"))

    for label, strat, extra, seed, cp, out in tasks:
        out_path = Path(out)
        if args.resume and out_path.exists():
            print(f"[skip] {out}", flush=True)
            continue
        print(f"\n##### {out} #####", flush=True)
        r = subprocess.run(_cmd(dom, strat, extra, seed, out, args, cp))
        if r.returncode != 0:
            print(f"[fail] {out}", flush=True)


def _mean_stdev(vals):
    if not vals:
        return float("nan"), 0.0
    m = st.mean(vals)
    sd = st.stdev(vals) if len(vals) > 1 else 0.0
    return m, sd


def aggregate(args):
    dom = args.domain
    seeds = [int(s) for s in args.seeds.split(",")]
    axes = {
        "A": ["A_" + s for s in args.base_strategies.split(",")],
        "B": ["B_b" + b for b in args.bank_maxes.split(",")],
        "C": ["C_r" + r for r in args.recent_lense.split(",")],
        "D": ["D_noproj", "D_fixed_temp"],
        "E": ["E_real", "E_random_basis", "E_null_basis"],
    }
    rows = []
    for axis, labels in axes.items():
        for label in labels:
            agg = {"axis": axis, "variant": label}
            for k in ("hr5", "hr10", "ndcg10"):
                vals = []
                for s in seeds:
                    f = Path(f"results/ablation/{dom}/{label}_s{s}.json")
                    if f.exists():
                        json_key = {"hr5": "test_hr@5", "hr10": "test_hr@10",
                                    "ndcg10": "test_ndcg@10"}
                        vals.append(json.loads(
                            f.read_text(encoding="utf-8"))[json_key[k]])
                m, sd = _mean_stdev(vals)
                agg[f"mean_{k}"], agg[f"std_{k}"] = m, sd
                agg[f"n_seeds_{k}"] = len(vals)
            rows.append(agg)
    Path(f"results/ablation/{dom}").mkdir(parents=True, exist_ok=True)
    cols = (["axis", "variant", "n_seeds_hr5"] +
            [f"mean_{k}" for k in ("hr5", "hr10", "ndcg10")] +
            [f"std_{k}" for k in ("hr5", "hr10", "ndcg10")])
    with open(f"results/ablation/{dom}/ablation_table.csv", "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            r["n_seeds_hr5"] = r.get("n_seeds_hr5", 0)
            w.writerow({c: r.get(c) for c in cols})
    # markdown
    lines = [f"# Ablation on {dom}", "",
             "| axis | variant | seeds | HR@5 | HR@10 | NDCG@10 |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['axis']} | {r['variant']} | {r['n_seeds_hr5']} | "
            f"{r['mean_hr5']:.4f} | {r['mean_hr10']:.4f} | "
            f"{r['mean_ndcg10']:.4f} |")
    md = "\n".join(lines)
    Path(f"results/ablation/{dom}/ablation_table.md").write_text(md)
    print(md)


def main():
    args = parse_args()
    if not args.aggregate_only:
        content_paths = _basis_paths(args)
        run_grid(args, content_paths)
    aggregate(args)


if __name__ == "__main__":
    main()

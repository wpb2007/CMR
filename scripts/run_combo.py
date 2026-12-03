"""Train a single arbitrary combo (not a single-factor row) and record it.

Used for probe combos like 160/B256/R50/g0.79/T0.2/4L/d0.3/scalar-gate that
no base sweep covers.  Output: results/focused_internal/extra_combo_<dom>.json
(append-safe; one record per combo tag).

Usage:
  python -m scripts.run_combo --domain amazon_books --cfg-file <base json> [--tag X1]
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from mlmemory.data import DataConfig, load_all
from scripts.fullopt_closure import run_cell
from scripts.focused_run import DEV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True)
    ap.add_argument("--cfg-file", required=True,
                    help="JSON: flat base dict (B/R/g_init/T/RT/n_layers/"
                         "dropout/AG/epochs/patience/lr/bs/basis)")
    ap.add_argument("--tag", default="combo")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    dom, tag, seed = args.domain, args.tag, args.seed
    c = json.load(open(args.cfg_file))
    out = Path(f"results/focused_internal/extra_combo_{dom}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["tag"]: r for r in json.load(open(out))} if out.exists() else {}
    if tag in done:
        print(f"[{dom}/{tag}] already done {done[tag]['test_hr10']}; exiting")
        return
    basis = torch.load(Path(c["basis"]), map_location="cpu").to(
        DEV, dtype=torch.float32)
    cfg = DataConfig(domain=dom, recent_len=c["R"], bank_max=c["B"])
    train, val, test, vocab = load_all(cfg, seed=0)
    t0 = time.time()
    print(f"\n##### COMBO {dom}/{tag} "
          f"{ {k: c[k] for k in ('B','R','g_init','T','RT','n_layers','dropout','AG','epochs')} }",
          flush=True)
    rec = run_cell(dom, tag, c, basis, train, val, test, vocab, seed)
    done[tag] = rec
    out.write_text(json.dumps(list(done.values()), indent=2, default=float))
    print(f"  [{dom}] {tag:8s} i2i HR@10={rec['test_hr10']:.4f} "
          f"(val ep {rec['val_best_ep']}, gate {rec['gate']:.2f}, "
          f"{time.time()-t0:.0f}s)", flush=True)
    print(f"COMBO {dom}/{tag} DONE")


if __name__ == "__main__":
    main()

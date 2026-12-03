"""Time-windowed item2vec bases: the "item representations drift over
time" lever (teacher's alternative transfer point).

build_item2vec.py trains one basis over each user's FULL history.  Here
we instead restrict the skip-gram pairs to one temporal half of each
user's history:

  --split recent : pairs only from the LAST half of each user sequence
  --split older  : pairs only from the FIRST half
  --split full   : identical to build_item2vec (default)

The trained vectors are still frozen, row-normalized, row0=0 and have the
same (vocab, c_dim) layout, so they drop straight into the content
retriever in place of content_i2v.pt.

Output: data/<domain>/content_adaptive_<split>.pt (+ .json provenance).

Usage:
    python -m scripts.build_adaptive_i2v --domain yelp18 --split recent
    python -m scripts.build_adaptive_i2v --domain yelp18 --split older
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mlmemory.data import DATASETS
from scripts.build_item2vec import _user_seqs


def build_adaptive_basis(domain: str, c_dim: int = 128, window: int = 5,
                         epochs: int = 30, batch: int = 2048,
                         lr: float = 0.05, seed: int = 0,
                         data_root: str = "data",
                         split: str = "full") -> Path:
    seqs = _user_seqs(domain)
    if split == "recent":
        seqs = [u[max(4, len(u) // 2):] for u in seqs if len(u) >= 4]
    elif split == "older":
        seqs = [u[:max(4, len(u) // 2)] for u in seqs if len(u) >= 4]
    elif split != "full":
        raise ValueError(f"unknown split {split}")

    n_raw = int(max(max(u) for u in seqs)) + 1
    vocab = n_raw + 1
    print(f"[i2v-adaptive:{domain}/{split}] {len(seqs)} users, "
          f"raw items={n_raw}, vocab(after +1 shift)={vocab}", flush=True)

    # same memory-safe pair build as build_item2vec
    centers: list[int] = []
    context: list[int] = []
    rng0 = np.random.default_rng(seed)
    max_pairs = 20_000_000
    for u in seqs:
        L = len(u)
        idx = np.arange(L) if L <= 60 else rng0.choice(L, 60, replace=False)
        for i in idx:
            for j in range(max(0, i - window), min(L, i + window + 1)):
                if j == i:
                    continue
                centers.append(i)
                context.append(u[j])
        if len(centers) > max_pairs:
            break
    n_pairs = len(centers)
    print(f"[i2v-adaptive:{domain}/{split}] pairs={n_pairs} (capped)",
          flush=True)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    W_in = torch.nn.Embedding(vocab, c_dim, padding_idx=0).to(dev)
    W_out = torch.nn.Embedding(vocab, c_dim, padding_idx=0).to(dev)
    torch.nn.init.normal_(W_in.weight, 0, 0.01)
    torch.nn.init.normal_(W_out.weight, 0, 0.01)
    opt = torch.optim.Adam([{"params": W_in.weight},
                            {"params": W_out.weight}], lr=lr)

    c_all = torch.tensor(centers, dtype=torch.long)
    x_all = torch.tensor(context, dtype=torch.long)
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        perm = rng.permutation(n_pairs)
        tot, nb = 0.0, 0
        for i in range(0, n_pairs, batch):
            sel = perm[i:i + batch]
            c = c_all[sel].to(dev)
            x = x_all[sel].to(dev)
            logits = torch.mm(W_in(c), W_out.weight.t())
            loss = -torch.log_softmax(logits, dim=1) \
                [torch.arange(len(c), device=dev), x].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        if ep % 5 == 0 or ep == 1:
            print(f"[i2v-adaptive:{domain}/{split}] ep {ep:2d} "
                  f"loss={tot / max(1, nb):.4f}", flush=True)

    vecs = ((W_in.weight.data + W_out.weight.data) / 2).cpu().numpy()
    vecs = np.nan_to_num(vecs, nan=0.0, posinf=0.0, neginf=0.0)[:vocab]
    basis = np.zeros((vocab, c_dim), dtype=np.float32)
    basis[:] = vecs
    basis[0] = 0.0
    basis = (basis / np.linalg.norm(basis, axis=1,
                                    keepdims=True).clip(min=1e-8)
             ).astype(np.float32)
    basis[0] = 0.0
    out = Path(data_root) / domain / f"content_adaptive_{split}.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.from_numpy(basis), out)
    out.with_name(f"content_adaptive_{split}.json").write_text(
        json.dumps({"source": f"item2vec_skipgram_{split}", "vocab": vocab,
                    "c_dim": c_dim, "window": window, "epochs": epochs,
                    "seed": seed, "n_users": len(seqs), "n_pairs": n_pairs}))
    print(f"[i2v-adaptive:{domain}/{split}] wrote {out} "
          f"shape={tuple(basis.shape)}", flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="ml-1m")
    p.add_argument("--split", default="full",
                   choices=["full", "recent", "older"])
    p.add_argument("--c_dim", type=int, default=128)
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_root", default="data")
    args = p.parse_args()
    build_adaptive_basis(args.domain, c_dim=args.c_dim, window=args.window,
                         epochs=args.epochs, batch=args.batch,
                         seed=args.seed, data_root=args.data_root,
                         split=args.split)


if __name__ == "__main__":
    main()

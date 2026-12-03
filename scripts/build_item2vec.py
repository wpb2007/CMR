"""Build a frozen item2vec content basis (skip-gram word2vec over user
interaction sequences) for a domain.

Unlike the i2i PPMI basis (global co-occurrence statistics, which has no
discriminative power on dense small-pool corpora like ml-1m), item2vec
learns *sequence-distributional* item vectors: items that appear in the
same neighbourhood of a user's history share a vector.  Vectors are
trained once, then FROZEN, so retrieval still indexes a domain-
independent content space.  Fully reproducible (seeded).

Output: data/<domain>/content_i2v.pt  (+ .json provenance), shape
(vocab, c_dim), row 0 (padding) zeroed.

Usage:  python -m scripts.build_item2vec --domain ml-1m
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mlmemory.data import DATASETS


def _user_seqs(domain: str):
    d = DATASETS[domain]
    p = Path(d["data_dir"])
    if d["kind"] == "json":
        users = json.loads((p / "train.json").read_text(encoding="utf-8"))
        return [u for u in users if len(u) >= 2]
    out = []
    for line in (p / "train.txt").open(encoding="utf-8"):
        parts = line.split()
        if len(parts) >= 3:
            items = [int(x) for x in parts[1:]]
            if len(items) >= 2:
                out.append(items)
    return out


def build_item2vec_basis(domain: str, c_dim: int = 128, window: int = 5,
                         epochs: int = 30, batch: int = 2048,
                         lr: float = 0.05, seed: int = 0,
                         data_root: str = "data") -> Path:
    seqs = _user_seqs(domain)
    n_raw = int(max(max(u) for u in seqs)) + 1
    vocab = n_raw + 1
    print(f"[i2v:{domain}] {len(seqs)} users, raw items={n_raw}, "
          f"vocab(after +1 shift)={vocab}", flush=True)

    # ---- build the (center_item, context_item) skip-gram pair lists ONCE --
    # Both sides are ITEM ids shifted by +1 to match the model's embedding
    # table (0 = padding, item s -> row s+1, same convention as
    # build_i2i_basis).  BUGFIX: the original appended the SEQUENCE
    # POSITION i as the center, which trained the first ~60 rows of the
    # item table as position vectors and polluted the real item vectors;
    # the center is the item at position i, i.e. u[i] + 1.
    centers: list[int] = []
    context: list[int] = []
    rng0 = np.random.default_rng(seed)
    max_pairs = 20_000_000
    for u in seqs:
        L = len(u)
        idx = np.arange(L) if L <= 60 else rng0.choice(L, 60, replace=False)
        for i in idx:
            c = u[i] + 1                      # shifted index of the center item
            for j in range(max(0, i - window), min(L, i + window + 1)):
                if j == i:
                    continue
                centers.append(c)
                context.append(u[j] + 1)      # shifted index of the context item
        if len(centers) > max_pairs:
            break
    n_pairs = len(centers)
    print(f"[i2v:{domain}] skip-gram pairs={n_pairs} (capped)", flush=True)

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
            centers_v = W_in(c)                          # (B, c_dim)
            logits = torch.mm(centers_v, W_out.weight.t())
            loss = -torch.log_softmax(logits, dim=1) \
                [torch.arange(len(c), device=dev), x].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            nb += 1
        if ep % 5 == 0 or ep == 1:
            print(f"[i2v:{domain}] ep {ep:2d} loss={tot / max(1, nb):.4f}",
                  flush=True)

    vecs = ((W_in.weight.data + W_out.weight.data) / 2).cpu().numpy()
    vecs = np.nan_to_num(vecs, nan=0.0, posinf=0.0, neginf=0.0)[:vocab]
    basis = np.zeros((vocab, c_dim), dtype=np.float32)
    basis[:] = vecs
    basis[0] = 0.0
    norms = np.linalg.norm(basis, axis=1, keepdims=True).clip(min=1e-8)
    basis = (basis / norms).astype(np.float32)
    basis[0] = 0.0
    out = Path(data_root) / domain / "content_i2v.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(torch.from_numpy(basis), out)
    out.with_name("content_i2v.json").write_text(json.dumps(
        {"source": "item2vec_skipgram", "vocab": vocab, "c_dim": c_dim,
         "window": window, "epochs": epochs, "seed": seed,
         "n_users": len(seqs), "n_pairs": n_pairs}), encoding="utf-8")
    print(f"[i2v:{domain}] wrote {out} shape={tuple(basis.shape)}",
          flush=True)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="ml-1m")
    p.add_argument("--c_dim", type=int, default=128)
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_root", default="data")
    args = p.parse_args()
    build_item2vec_basis(args.domain, c_dim=args.c_dim, window=args.window,
                         epochs=args.epochs, batch=args.batch, seed=args.seed,
                         data_root=args.data_root)


if __name__ == "__main__":
    main()

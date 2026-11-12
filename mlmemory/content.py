"""Content-reference basis for the memory bank.

The 'content' retrieval strategy indexes the memory bank by a *frozen*
item-content basis instead of the sequence-trained ID table.  This is
the mechanism's "content reference": retrieval reads over what items
*are* (a fixed, domain-independent space), not over the sequence model's
internal notion of them, so the same retrieval logic carries across
domains.

Basis sources (per domain, see content_basis_for_domain):
  - mind        : REAL text semantics -- LLM2Vec-encoded news titles
                  (65,239 x 4096), deterministically reduced to c_dim
                  via a seeded random rotation (no LLM call, fully
                  reproducible; identical choice every run).
  - others      : deterministic frozen random projection of item IDs,
                  unit-norm rows (placeholder content; the mechanism
                  itself is what is being studied).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch


def random_content_basis(vocab: int, c_dim: int, seed: int = 0,
                         normalize_rows: bool = True) -> torch.Tensor:
    """(vocab, c_dim) frozen random-projection content basis.

    Row 0 (the padding index) is left as zeros; real item rows are
    unit-norm so that <content_i, content_j> ~ cos similarity.
    """
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((vocab, c_dim)).astype(np.float32)
    if normalize_rows:
        mat /= np.linalg.norm(mat, axis=1, keepdims=True).clip(min=1e-8)
    mat[0] = 0.0
    return torch.from_numpy(mat)


def llm2vec_reduced_basis(llm2vec_path: str, c_dim: int,
                          seed: int = 0) -> torch.Tensor:
    """Deterministic seeded random rotation of the LLM2Vec table.

    Rotates the 4096-dim semantic table into c_dim dims (e.g. 128) with
    a fixed Gaussian projection, then normalizes rows.  Keeps the real
    text-semantic signal of the titles while matching the model's
    content dimension; reproducible from the file + seed alone.
    """
    table = torch.load(llm2vec_path, map_location="cpu",
                       weights_only=True).to(torch.float32)
    d = table.shape[1]
    seed_int = int(hashlib.sha256(Path(llm2vec_path).name.encode()
                                  + str(seed).encode()).hexdigest(), 16) & 0xFFFFFF
    rng = np.random.default_rng(seed_int)
    proj = (rng.standard_normal((d, c_dim)) / np.sqrt(d)).astype(np.float32)
    mat = (torch.mm(table, torch.from_numpy(proj)).numpy())
    mat /= np.linalg.norm(mat, axis=1, keepdims=True).clip(min=1e-8)
    mat[0] = 0.0
    return torch.from_numpy(mat)


def content_basis_for_domain(domain: str, vocab: int, c_dim: int,
                             data_root: str = "data",
                             seed: int = 0, source: str = "auto") -> str:
    """Pick the right content basis for a domain and cache it on disk.

    Basis priority (``source="auto"``):
      1. ``content_i2v.pt`` -- DATA-DERIVED item2vec (skip-gram) basis
         (build_item2vec.py).  Sequence-distributional item vectors; the
         strongest real content signal for the LCF domains, esp. on
         dense small-pool corpora where co-occurrence PPMI is too flat.
      2. ``content_i2i.pt`` -- DATA-DERIVED PPMI co-occurrence basis
         (build_i2i_basis.py).
      3. ``MIND_llm2vec.pt`` -- real LLM2Vec news-title semantics (mind).
      4. seeded random projection -- placeholder (no content signal).

    ``source`` can also force "i2v", "i2i", "llm2vec" or "random".
    Returns the path to the (frozen) tensor file used for training.
    """
    root = Path(data_root) / domain
    i2v = root / "content_i2v.pt"
    i2i = root / "content_i2i.pt"
    llm = root / "MIND_llm2vec.pt"
    if source == "i2v" or (source == "auto" and i2v.exists()):
        return str(i2v)
    if source == "i2i" or (source == "auto" and i2i.exists()):
        return str(i2i)
    out = root / "content.pt"
    out.parent.mkdir(parents=True, exist_ok=True)
    if source == "llm2vec" or (source == "auto" and llm.exists()):
        basis = llm2vec_reduced_basis(str(llm), c_dim=c_dim, seed=seed)
        src = "llm2vec"
    else:
        basis = random_content_basis(vocab, c_dim, seed=seed)
        src = "random"
    torch.save(basis, out)
    out.with_suffix(".json").write_text(
        __import__("json").dumps({"source": src, "vocab": vocab,
                                  "c_dim": c_dim, "seed": seed}))
    return str(out)

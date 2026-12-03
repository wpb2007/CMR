

















from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch


def random_content_basis(vocab: int, c_dim: int, seed: int = 0,
                         normalize_rows: bool = True) -> torch.Tensor:





    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((vocab, c_dim)).astype(np.float32)
    if normalize_rows:
        mat /= np.linalg.norm(mat, axis=1, keepdims=True).clip(min=1e-8)
    mat[0] = 0.0
    return torch.from_numpy(mat)


def llm2vec_reduced_basis(llm2vec_path: str, c_dim: int,
                          seed: int = 0) -> torch.Tensor:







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

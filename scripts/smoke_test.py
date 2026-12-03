"""Smoke test: verify data loading (3 domains), forward/loss for all
strategies, and the multi-K eval pipeline.  No training.

Run:  python -m scripts.smoke_test
"""
from __future__ import annotations

import numpy as np
import torch

from mlmemory.content import content_basis_for_domain
from mlmemory.data import DataConfig, domain_vocab, load_all
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec


def check_domain(domain, device):
    print(f"\n===== {domain} =====")
    cfg = DataConfig(domain=domain, recent_len=20, bank_max=256,
                    n_train_targets=2, min_hist_len=10)
    train, val, test, vocab = load_all(cfg, seed=0)
    print(f"train={len(train)} val={len(val)} test={len(test)} vocab={vocab}")
    assert len(val) > 0 and len(test) > 0 and len(train) > 0

    content_path = content_basis_for_domain(domain, vocab, c_dim=128)
    content_tensor = torch.load(content_path, map_location="cpu")

    for strategy in ["none", "sim", "recency", "random", "content"]:
        extra = {"content_features": content_tensor} if strategy == "content" \
            else {}
        model = MemorySASRec(vocab, d_model=64, n_heads=2, n_layers=2,
                             ffn_dim=128, strategy=strategy,
                             bank_max=cfg.bank_max, temperature=0.1,
                             **extra).to(device)
        b = val[:16]
        ctx = torch.stack([s.context for s in b]).to(device)
        bank = torch.stack([s.bank for s in b]).to(device)
        bm = torch.stack([s.bank_mask for s in b]).to(device)
        tgt = torch.tensor([s.target for s in b], dtype=torch.long).to(device)
        h, m, w = model(ctx, bank, bm)
        assert h.shape == (16, 20, 64), h.shape
        assert m.shape == (16, 64), m.shape
        assert w.shape == (16, cfg.bank_max), w.shape
        loss = model.next_item_loss(ctx, bank, bm, tgt)
        loss.backward()
        assert torch.isfinite(loss), f"{strategy}: non-finite loss {loss}"
        print(f"[{strategy:8s}] loss={loss.item():.4f} ok")

    # eval pipeline on test
    model = MemorySASRec(vocab, d_model=64, n_heads=2, n_layers=2,
                         ffn_dim=128, strategy="sim",
                         bank_max=cfg.bank_max, temperature=0.1).to(device)
    res = multi_k_metrics(model, test[:128], device, ks=(5, 10, 20),
                          batch_size=64, return_arrays=True)
    print(f"[eval] untrained sim: HR@10={res['hr@10']:.4f} "
          f"HR@20={res['hr@20']:.4f} NDCG@10={res['ndcg@10']:.4f} "
          f"array len={len(res['hr@10_arr'])}")
    assert len(res["hr@10_arr"]) == min(128, len(test))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for domain in ["ml-1m", "amazon_books", "yelp18", "mind"]:
        check_domain(domain, device)
    print("\nsmoke test passed (4 domains x 5 strategies)")


if __name__ == "__main__":
    main()

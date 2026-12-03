"""Train one MemorySASRec variant; report HR/NDCG at several K on val+test.

Usage:
    python -m scripts.train --domain amazon_books --strategy sim \
        --bank_max 256 --recent_len 20 --epochs 30 --batch_size 512 \
        --lr 0.002 --temperature 0.1 --seed 0 \
        --out results/main/amazon_books/sim_b256_r20_s0.json

Ablation flags:
    --no_mem_proj    drop the learned memory projection
    --fixed_temp     freeze the similarity/content retriever temperature
    --content <path> provide a (vocab, c_dim) tensor of frozen content
                     vectors; required for --strategy content

Checkpoint selection: best val HR@10.  Early stop after 5 unimproved
epochs (floor: only after epoch >= 8).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from mlmemory.data import DataConfig, load_all, DATASETS
from mlmemory.metrics import multi_k_metrics
from mlmemory.model import MemorySASRec


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="ml-1m", choices=sorted(DATASETS))
    p.add_argument("--strategy", default="sim",
                   choices=["none", "sim", "recency", "random", "content"])
    p.add_argument("--recent_len", type=int, default=20)
    p.add_argument("--bank_max", type=int, default=256)
    p.add_argument("--n_train_targets", type=int, default=8)
    p.add_argument("--min_hist_len", type=int, default=10)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--weight_decay", type=float, default=0)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--n_heads", type=int, default=2)
    p.add_argument("--n_layers", type=int, default=2)
    p.add_argument("--ffn_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--ks", default="5,10,20")
    p.add_argument("--eval_batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.add_argument("--no_mem_proj", action="store_true")
    p.add_argument("--fixed_temp", action="store_true")
    p.add_argument("--content", default=None,
                   help="path to a torch tensor file (vocab, c_dim), "
                        "required for strategy=content")
    p.add_argument("--ckpt_dir", default="results",
                   help="directory for best_<strategy>_<domain>_s<seed>.pt")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ks = [int(x) for x in args.ks.split(",")]

    cfg = DataConfig(domain=args.domain, recent_len=args.recent_len,
                    bank_max=args.bank_max,
                    n_train_targets=args.n_train_targets,
                    min_hist_len=args.min_hist_len)
    train, val, test, vocab = load_all(cfg, seed=args.seed)
    print(f"[data:{args.domain}] train={len(train)} val={len(val)} "
          f"test={len(test)} vocab={vocab}")

    content = None
    if args.content:
        content = torch.load(args.content, map_location="cpu")
        if content.shape[0] != vocab:
            raise ValueError(
                f"content tensor first dim {content.shape[0]} != vocab {vocab}")
        content = content.to(torch.float32)

    model = MemorySASRec(
        vocab, d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, ffn_dim=args.ffn_dim,
        dropout=args.dropout, strategy=args.strategy,
        bank_max=args.bank_max, temperature=args.temperature,
        use_mem_proj=not args.no_mem_proj,
        fixed_temperature=args.fixed_temp,
        content_features=content,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] strategy={args.strategy} domain={args.domain} "
          f"params={n_params/1e6:.2f}M device={device}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)
    best = {"val_hr@10": -1.0, "epoch": -1, "val_metrics": None}
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng = np.random.default_rng(args.seed + epoch)
        idx = list(range(len(train)))
        rng.shuffle(idx)
        losses, t0 = [], time.time()
        for i in range(0, len(idx), args.batch_size):
            batch = [train[j] for j in idx[i:i + args.batch_size]]
            ctx = torch.stack([s.context for s in batch]).to(device)
            bank = torch.stack([s.bank for s in batch]).to(device)
            bm = torch.stack([s.bank_mask for s in batch]).to(device)
            tgt = torch.tensor([s.target for s in batch],
                               dtype=torch.long, device=device)
            opt.zero_grad()
            loss = model.next_item_loss(ctx, bank, bm, tgt)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        vm = multi_k_metrics(model, val, device, ks=tuple(ks),
                             batch_size=args.eval_batch)
        vm = {f"val_{k}": v for k, v in vm.items()}
        vm["val_loss"] = float(np.mean(losses))
        vm["seconds"] = round(time.time() - t0, 1)
        vm["epoch"] = epoch
        history.append(vm)
        print(f"[{epoch:3d}] loss={vm['val_loss']:.4f}  "
              + "  ".join(f"val_HR@{k}={vm[f'val_hr@{k}']:.4f}" for k in ks)
              + f"  ({vm['seconds']:.0f}s)", flush=True)
        if vm["val_hr@10"] > best["val_hr@10"]:
            best = {"val_hr@10": vm["val_hr@10"], "epoch": epoch,
                    "val_metrics": vm}
            Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(),
                       f"{args.ckpt_dir}/best_{args.strategy}_{args.domain}_s{args.seed}.pt")
        if epoch - best["epoch"] >= 5 and epoch > 8:
            print(f"[early-stop] best at epoch {best['epoch']}")
            break

    model.load_state_dict(torch.load(
        f"{args.ckpt_dir}/best_{args.strategy}_{args.domain}_s{args.seed}.pt",
        map_location=device, weights_only=False))
    tm = multi_k_metrics(model, test, device, ks=tuple(ks),
                         batch_size=args.eval_batch)
    tm = {f"test_{k}": v for k, v in tm.items()}
    for k in ks:
        print(f"[test] best epoch {best['epoch']}: "
              f"HR@{k}={tm[f'test_hr@{k}']:.4f}  NDCG@{k}={tm[f'test_ndcg@{k}']:.4f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        payload = vars(args)
        mem_gate = float(model.mem_gate.sigmoid().item()) \
            if getattr(model, "mem_gate", None) is not None else 0.0
        payload.update({
            "n_params": int(n_params),
            "mem_gate": mem_gate,
            "best_epoch": int(best["epoch"]),
            "last_epoch": int(history[-1].get("epoch", 0)),
            **{f"test_hr@{k}": tm[f"test_hr@{k}"] for k in ks},
            **{f"test_ndcg@{k}": tm[f"test_ndcg@{k}"] for k in ks},
            "val_at_best": best["val_metrics"],
            "history": history,
        })
        Path(args.out).write_text(json.dumps(payload, indent=2,
                                             default=int))
        print(f"[out] wrote {args.out}")


if __name__ == "__main__":
    main()

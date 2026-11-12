from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def multi_k_metrics(model, samples, device, ks=(5, 10, 20), batch_size=512,
                   return_arrays=False):
    """HR@k, NDCG@k and MRR@k for several k in one pass.

    Computes top-kmax scores once and derives smaller k from it.
    Returns a dict {f'hr@{k}': ..., f'ndcg@{k}': ..., f'mrr@{k}': ...}.
    With return_arrays=True the dict also carries f'hr@{k}_arr' /
    f'ndcg@{k}_arr' / f'mrr@{k}_arr': one float per sample (for paired
    significance tests across model variants).

    MRR@k = mean(1/rank) over samples whose target is ranked <= k
    (0 otherwise) -- standard truncated MRR over the same top-k pool as
    HR@k / NDCG@k.
    """
    model.eval()
    kmax = max(ks)
    all_hits = {k: [] for k in ks}
    all_ndcs = {k: [] for k in ks}
    all_mrrs = {k: [] for k in ks}
    for i in range(0, len(samples), batch_size):
        b = samples[i:i + batch_size]
        ctx = torch.stack([s.context for s in b]).to(device)
        bank = torch.stack([s.bank for s in b]).to(device)
        bm = torch.stack([s.bank_mask for s in b]).to(device)
        tgt = torch.tensor([s.target for s in b], dtype=torch.long, device=device)
        topk, _ = model.topk_scores(ctx, bank, bm, k=kmax)
        for k in ks:
            matched = (topk[:, :k] == tgt.view(-1, 1))
            hit_arr = matched.any(1).float()
            pos = torch.zeros(len(b), dtype=torch.float32, device=device)
            for j in range(len(b)):
                m = matched[j]
                if m.any():
                    pos[j] = torch.nonzero(m)[0].item() + 1
            ndc_arr = torch.where(pos > 0, torch.log2(pos + 1).reciprocal(),
                                   pos.new_zeros(()))
            mrr_arr = torch.where(pos > 0, pos.reciprocal(),
                                  pos.new_zeros(()))
            all_hits[k].extend(hit_arr.cpu().tolist())
            all_ndcs[k].extend(ndc_arr.cpu().tolist())
            all_mrrs[k].extend(mrr_arr.cpu().tolist())
    out = {f"hr@{k}": float(np.mean(all_hits[k])) for k in ks}
    out.update({f"ndcg@{k}": float(np.mean(all_ndcs[k])) for k in ks})
    out.update({f"mrr@{k}": float(np.mean(all_mrrs[k])) for k in ks})
    if return_arrays:
        for k in ks:
            out[f"hr@{k}_arr"] = all_hits[k]
            out[f"ndcg@{k}_arr"] = all_ndcs[k]
            out[f"mrr@{k}_arr"] = all_mrrs[k]
    return out




























from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class NoRetriever(nn.Module):
    name = "none"

    def forward(self, q, bank_emb, bank_mask):
        B, D = bank_emb.shape[0], bank_emb.shape[-1]
        m = bank_emb.new_zeros(B, D)
        w = bank_emb.new_zeros(B, bank_emb.shape[1])
        return m, w


class UniformRetriever(nn.Module):


    name = "random"

    def forward(self, q, bank_emb, bank_mask):
        w = bank_mask.float() / bank_mask.sum(dim=1, keepdim=True).float().clamp_min(1.0)
        m = (w.unsqueeze(-1) * bank_emb).sum(dim=1)
        return m, w


class RecencyRetriever(nn.Module):





    name = "recency"

    def __init__(self, lambda_init: float = 1.0):
        super().__init__()
        self.log_lambda = nn.Parameter(torch.tensor(math.log(lambda_init)))

    def forward(self, q, bank_emb, bank_mask):
        B, Bnk, _ = bank_emb.shape
        pos = torch.arange(Bnk, device=bank_emb.device, dtype=torch.float32)
        first = bank_mask.float().argmax(dim=1, keepdim=True)
        count = bank_mask.sum(dim=1, keepdim=True).float()
        p = ((pos.unsqueeze(0) - first) + 1.0) / count.clamp_min(1.0)
        p = p * bank_mask.float()
        lam = self.log_lambda.exp().clamp_min(1e-3)
        w = p.pow(lam)
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-8)
        m = (w.unsqueeze(-1) * bank_emb).sum(dim=1)
        return m, w


class SimilarityRetriever(nn.Module):





    name = "sim"

    def __init__(self, tau_init: float = 0.1):
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))

    def forward(self, q, bank_emb, bank_mask):
        scores = (bank_emb * q.unsqueeze(1)).sum(-1)
        tau = self.log_tau.exp().clamp_min(1e-3)
        scores = scores / tau
        scores = scores.masked_fill(~bank_mask, -1e4)
        w = F.softmax(scores, dim=-1)
        m = (w.unsqueeze(-1) * bank_emb).sum(dim=1)

        has_bank = bank_mask.any(dim=1, keepdim=True).float()
        return m * has_bank, w * has_bank


class ContentRetriever(nn.Module):







    name = "content"

    def __init__(self, d_model, tau_init: float = 0.1):
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))

    def forward(self, q, bank_emb, bank_mask):

        scores = (bank_emb * q.unsqueeze(1)).sum(-1)
        tau = self.log_tau.exp().clamp_min(1e-3)
        scores = scores / tau
        scores = scores.masked_fill(~bank_mask, -1e4)
        w = F.softmax(scores, dim=-1)
        m = (w.unsqueeze(-1) * bank_emb).sum(dim=1)

        has_bank = bank_mask.any(dim=1, keepdim=True).float()
        return m * has_bank, w * has_bank


RETRIEVERS = {c.name: c for c in [NoRetriever, UniformRetriever,
                                   RecencyRetriever, SimilarityRetriever,
                                   ContentRetriever]}


def build_retriever(name: str, d_model=128, **kwargs) -> nn.Module:
    if name not in RETRIEVERS:
        raise ValueError(f"unknown retrieval strategy: {name}; "
                         f"choose from {sorted(RETRIEVERS)}")
    if name == "content":
        return RETRIEVERS[name](d_model, **{k: v for k, v in kwargs.items()
                                             if k in ("tau_init",)})
    if name == "sim":
        return RETRIEVERS[name](**{k: v for k, v in kwargs.items()
                                   if k in ("tau_init",)})
    if name == "recency":
        return RETRIEVERS[name](**{k: v for k, v in kwargs.items()
                                   if k in ("lambda_init",)})
    return RETRIEVERS[name]()

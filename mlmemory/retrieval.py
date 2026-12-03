"""
Retrieval strategies for the memory bank.

All retrievers share the same contract:

    forward(q, bank_emb, bank_mask) -> (m, w)
      q        : (B, D) query
      bank_emb : (B, Bnk, D) per-slot embeddings (ID or content)
      bank_mask: (B, Bnk) bool, True where the slot is a real item
      m        : (B, D) aggregated memory token
      w        : (B, Bnk) normalized weights over the bank

Strategies
----------
none      NoRetriever        m = 0, w = 0   (plain sequence model)
random    UniformRetriever   uniform over valid slots (more-info control)
recency   RecencyRetriever   position time-decay, learnable lambda
sim       SimilarityRetriever query-softmax in sequence space, learnable tau
content   ContentRetriever    query-softmax in CONTENT space (frozen content
                              embeddings, learned projection of the query)

The 'content' strategy is what gives the module its generality / content
reference: the memory bank is indexed by item *content* (a frozen,
domain-independent vector space) rather than by learned sequence-state
IDs, so the same retrieval logic transfers across domains where item
content, not raw IDs, carries the signal.
"""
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
    """Uniform weights over valid bank slots.  Control: adds the whole
    bank's information but no selective retrieval."""
    name = "random"

    def forward(self, q, bank_emb, bank_mask):
        w = bank_mask.float() / bank_mask.sum(dim=1, keepdim=True).float().clamp_min(1.0)
        m = (w.unsqueeze(-1) * bank_emb).sum(dim=1)
        return m, w


class RecencyRetriever(nn.Module):
    """Position-based time decay over the bank (slots are left-padded).

    Newest real item gets relative recency 1, oldest gets 1/count.
    Weight = p^lambda with learnable log-lambda.
    """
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
    """Query-conditional softmax with learnable log-temperature.

        w = softmax(<q, e> / tau)
        m = sum w * e
    """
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
        # empty bank => zero weights (paper: padding slots w_j = 0)
        has_bank = bank_mask.any(dim=1, keepdim=True).float()
        return m * has_bank, w * has_bank


class ContentRetriever(nn.Module):
    """Content-space retrieval: bank slots are embedded with frozen content
    vectors, and the sequence-state query is projected into that space.

    The *content* basis is intentionally NOT trained with the sequence
    loss, so the memory bank is indexed by item content (a general,
    domain-independent signal) rather than by learned sequence IDs.
    """
    name = "content"

    def __init__(self, d_model, tau_init: float = 0.1):
        super().__init__()
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))

    def forward(self, q, bank_emb, bank_mask):
        # q is pre-projected by the model into the content basis
        scores = (bank_emb * q.unsqueeze(1)).sum(-1)
        tau = self.log_tau.exp().clamp_min(1e-3)
        scores = scores / tau
        scores = scores.masked_fill(~bank_mask, -1e4)
        w = F.softmax(scores, dim=-1)
        m = (w.unsqueeze(-1) * bank_emb).sum(dim=1)
        # empty bank => zero weights (paper: padding slots w_j = 0)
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

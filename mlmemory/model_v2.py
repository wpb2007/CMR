"""CMR v2 -- memory scored in CONTENT space.

Why v2 exists
-------------
v1 scored the memory token in the *ID* space:
    score(i) = (h . e_i + g * (W m_c) . e_i) / T
where m_c is a content-space vector and e_i is the learned ID embedding.
That forces the ID table to learn an alignment with the frozen content
space, and once the backbone is trained with a standard initialization
(N(0,0.02)) the ID term dominates and the memory term turns into noise
(measured: books val HR@10 0.0383 with memory vs 0.0424 without).

v2 keeps the retrieval weights from the same content retriever but scores
candidates directly in the frozen content space:

    score(i) = (h . e_i + g * alpha * (m_c . c_i)) / T
    m_c      = sum_j w_j c_j          (weighted content vectors of the bank)

so the memory term is a *content-similarity prior* over the full item set
and needs no cross-space alignment.  alpha is a learnable scale (init 1.0)
so the two terms can be balanced by the model itself, g = sigmoid(mem_gate)
is the same scalar gate as v1.

strategy="none" makes the memory term exactly zero, giving the identical
architecture with memory ablated -- that is the control arm for the
"removing the module must hurt" rule.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mlmemory.model import PositionalEncoder, TransformerBlock


class MemorySASRecV2(nn.Module):
    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2, ffn_dim=256,
                 dropout=0.1, strategy="content", bank_max=256,
                 temperature=0.3, content_features=None, gate_init=0.9,
                 retriever_tau=0.2, mem_alpha=1.0, alpha_learnable=True,
                 gate_frozen=False):
        super().__init__()
        assert strategy in ("content", "none")
        assert content_features is not None
        self.strategy = strategy
        self.temperature = temperature
        self.retriever_tau = retriever_tau
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        c_dim = content_features.shape[-1]
        self.register_buffer("content_features",
                             content_features.to(dtype=torch.float32))
        # projects content into model space ONLY to form retrieval weights
        self.content_proj = nn.Linear(c_dim, d_model, bias=False)
        if c_dim == d_model:
            nn.init.eye_(self.content_proj.weight)
        # scalar gate on the memory term (same parameterization as v1)
        self.mem_gate = nn.Parameter(torch.tensor(float(gate_init)))
        if gate_frozen:
            self.mem_gate.requires_grad_(False)
        # scale of the content-space memory score
        self.log_alpha = nn.Parameter(torch.tensor(math.log(mem_alpha)),
                                      requires_grad=alpha_learnable)
        self.mem_proj = nn.Identity()
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    # ------------------------------------------------------------------
    def encode(self, ctx):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for blk in self.blocks:
            x = blk(x, mask=mask)
        return self.norm(x)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        return self.encode(ctx)[:, -1, :]

    def _mem_vectors(self, h, bank, bank_mask):
        """Content-space memory vector m_c and the retrieval weights."""
        if self.strategy == "none" or bank is None:
            return None
        c = self.content_features[bank]                    # (B, Bnk, cdim)
        q = self.content_proj(c)                           # (B, Bnk, D)
        logits = torch.einsum("bd,bnd->bn", h, q) / self.retriever_tau
        logits = logits.masked_fill(~bank_mask, -1e4)
        w = torch.softmax(logits, dim=-1)                  # (B, Bnk)
        return torch.einsum("bn,bnc->bc", w, c)            # (B, cdim)

    def _scores(self, h, bank, bank_mask):
        ids = torch.arange(1, self.embedding.num_embeddings,
                           device=h.device)
        s = torch.mm(h, self.embedding(ids).t())           # (B, V-1)
        if self.strategy == "content":
            m_c = self._mem_vectors(h, bank, bank_mask)
            g = torch.sigmoid(self.mem_gate)
            alpha = self.log_alpha.exp()
            s = s + g * alpha * torch.mm(m_c, self.content_features[ids].t())
        return s / self.temperature, ids

    # ------------------------------------------------------------------
    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self.last_hidden(ctx, bank, bank_mask)
        scores, _ = self._scores(h, bank, bank_mask)
        logits = F.log_softmax(scores, dim=-1)
        return -logits.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()

    @torch.no_grad()
    def topk_scores(self, ctx, bank, bank_mask, k=50):
        h = self.last_hidden(ctx, bank, bank_mask)
        scores, ids = self._scores(h, bank, bank_mask)
        topk, idx = scores.topk(k)
        return ids[idx], topk


class MemorySASRecV3(nn.Module):
    """CMR v3 -- selective retrieval, memory vector in ID space.

    Root cause found on 11-05: the frozen 128-d content basis explains only
    ~2% of the transition structure, so any score computed purely in content
    space (v1/v2) cannot express the strong item->item signal that the raw
    co-occurrence prior carries (books bank KNN: basis 0.0077 vs raw 0.0169).

    v3 therefore separates the two roles:
      * SELECTION (which bank slots matter) is still content-driven and
        frozen: w = softmax_j( h . content_proj(c_j) / tau ) over the bank;
      * SCORING uses the learned item embeddings:
            m   = sum_j w_j * e_{bank_j}          (ID space, (B, d))
            s(i) = (h . e_i + g * m . e_i) / T
        i.e. m . e_i = sum_j w_j (e_j . e_i), a learned item-item affinity
        restricted to the retrieved memory slots.
    strategy="none" zeroes the memory term -> identical architecture ablated.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2, ffn_dim=256,
                 dropout=0.1, strategy="content", bank_max=256,
                 temperature=0.3, content_features=None, gate_init=0.9,
                 retriever_tau=0.2, uniform_w=False, gate_frozen=False,
                 no_proj=False, hard_k=0):
        super().__init__()
        assert strategy in ("content", "none")
        self.strategy = strategy
        self.temperature = temperature
        self.retriever_tau = retriever_tau
        self.uniform_w = uniform_w
        self.no_proj = no_proj
        self.hard_k = hard_k
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        assert content_features is not None
        c_dim = content_features.shape[-1]
        self.register_buffer("content_features",
                             content_features.to(dtype=torch.float32))
        self.content_proj = nn.Linear(c_dim, d_model, bias=False)
        if c_dim == d_model:
            nn.init.eye_(self.content_proj.weight)
        self.mem_gate = nn.Parameter(torch.tensor(float(gate_init)))
        if gate_frozen:
            self.mem_gate.requires_grad_(False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for blk in self.blocks:
            x = blk(x, mask=mask)
        return self.norm(x)[:, -1, :]

    def _memory(self, h, bank, bank_mask):
        e = self.embedding(bank)                            # (B, Bnk, d)
        if self.uniform_w:
            w = bank_mask.float()
            w = w / w.sum(1, keepdim=True).clamp_min(1.0)
        else:
            q = (self.content_features[bank] if self.no_proj
                 else self.content_proj(self.content_features[bank]))
            logits = torch.einsum("bd,bnd->bn", h, q) / self.retriever_tau
            logits = logits.masked_fill(~bank_mask, -1e4)
            if self.hard_k > 0:
                # HARD selection: keep only the top-k most similar memory
                # slots, uniform weight inside the selection.  This is the
                # variant in which *which* items are retrieved must matter,
                # unlike the soft average which dilutes a wrong selection.
                k = min(self.hard_k, bank.size(1))
                idx = logits.topk(k, dim=-1).indices          # (B,k)
                d = e.size(-1)
                sel = torch.gather(e, 1, idx.unsqueeze(-1).expand(-1, -1, d))
                return sel.mean(dim=1)                        # (B,d)
            w = torch.softmax(logits, dim=-1)
        return torch.einsum("bn,bnd->bd", w, e)             # (B, d)

    def _scores(self, h, bank, bank_mask):
        ids = torch.arange(1, self.embedding.num_embeddings, device=h.device)
        emb = self.embedding(ids)
        s = torch.mm(h, emb.t())
        if self.strategy == "content":
            m = self._memory(h, bank, bank_mask)
            s = s + torch.sigmoid(self.mem_gate) * torch.mm(m, emb.t())
        return s / self.temperature, ids

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self.last_hidden(ctx, bank, bank_mask)
        scores, _ = self._scores(h, bank, bank_mask)
        logits = F.log_softmax(scores, dim=-1)
        return -logits.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()

    @torch.no_grad()
    def topk_scores(self, ctx, bank, bank_mask, k=50):
        h = self.last_hidden(ctx, bank, bank_mask)
        scores, ids = self._scores(h, bank, bank_mask)
        topk, idx = scores.topk(k)
        return ids[idx], topk

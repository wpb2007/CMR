"""SASRec-style sequential model with an injected memory token.

score(i) = ( h_last . e_i + mm * m . e_i ) / T

where h_last is the last real context position's transformer output,
m is the retrieved memory token, e_i the item embedding, mm = 0 for
strategy 'none' else 1.

Ablation flags (all off by default):
  use_mem_proj=False : m = raw weighted sum, no learned projection
  fixed_temperature  : drop learnable tau in the similarity retriever
  content_features   : optional (vocab, D) tensor of per-item content
                       vectors; 'content' retrieval strategy uses
                       item content instead of h_last as the query
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .retrieval import build_retriever, SimilarityRetriever
from .metrics import multi_k_metrics
from .data import TrainSample


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, L, D = x.shape
        h = self.n_heads
        q = self.wq(x).view(B, L, h, self.d_k).transpose(1, 2)
        k = self.wk(x).view(B, L, h, self.d_k).transpose(1, 2)
        v = self.wv(x).view(B, L, h, self.d_k).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), diagonal=1)
        if mask is not None:
            allowed = (~causal).unsqueeze(0) & mask.unsqueeze(1).unsqueeze(1)
            scores = scores.masked_fill(~allowed, -1e4)
        else:
            scores = scores.masked_fill(causal.unsqueeze(0), -1e4)
        attn = self.dropout(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        return self.wo(out)


class PositionalEncoder(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1)])


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, dropout=0.1):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(ffn_dim, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        x = x + self.attn(self.norm1(x), mask=mask)
        x = x + self.ffn(self.norm2(x))
        return x


class MemorySASRec(nn.Module):
    """Sequential encoder + injected memory token.

    strategy:
      none      no memory term (mm = 0)
      random    uniform bank weighting
      recency   position time-decay weighting
      sim       query-softmax over learned ID embeddings
      content   query-softmax over FROZEN content vectors
                (content_features buffer, projected to model space;
                 the query is projected the same way)

    Ablation flags:
      use_mem_proj=False   m = raw weighted sum, no learned projection
      fixed_temperature    freeze the learnable temperature (sim/content)
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2, ffn_dim=256,
                 dropout=0.1, strategy="sim", bank_max=256, temperature=0.1,
                 use_mem_proj=True, fixed_temperature=False,
                 content_features=None, gate_init=0.0, adaptive_gate=False,
                 adaptive_i2v=None, retriever_tau=None, gate_frozen=False):
        super().__init__()
        self.strategy = strategy
        self.temperature = temperature
        self.use_mem_proj = use_mem_proj
        self.fixed_temperature = fixed_temperature
        self.retriever_tau = (retriever_tau if retriever_tau is not None
                              else temperature)
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, max_len=512, dropout=dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ffn_dim, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.mem_proj = nn.Identity() if not use_mem_proj else nn.Linear(d_model, d_model)
        # OPTIMIZED: learnable gate on the injected memory token.
        # The original code forced a hard weight mm=1.0 on every memory
        # strategy, so a noisy retrieved token was *compelled* to carry
        # full scoring weight -- which actively hurt strong-baseline domains
        # (ml-1m).  Here, for the retrieval strategies, the injection weight
        # is a learned scalar gate g = sigmoid(mem_gate) in (0,1); 'none'
        # stays pinned at 0.  Init logit(0.5)=0 so the gate starts neutral
        # and each model learns how much retrieved memory to trust.
        self.mem_gate = None
        if strategy != "none":
            self.mem_gate = nn.Parameter(torch.full((1,), float(gate_init)))
            if gate_frozen:
                self.mem_gate.requires_grad_(False)
        # INTERNAL-SWEEP lever: replace the scalar gate g = sigmoid(mem_gate)
        # with a per-item gate g_i = sigmoid(mem_gate) * sigmoid(
        # proj([h_last; m])) so the trusted memory mass can vary across the
        # candidate item.  Keeps the global gate as a multiplicative upper
        # bound (still 0.5 at init, so off => behavior unchanged).
        self.mem_gate_proj = None
        if adaptive_gate:
            self.mem_gate_proj = nn.Linear(2 * d_model, 1)
            nn.init.zeros_(self.mem_gate_proj.weight)
            nn.init.zeros_(self.mem_gate_proj.bias)
        # ADAPTIVE-I2V: item2vec trained with a time-window cutoff.  The
        # frozen per-item basis is swapped at eval time (teacher's "item
        # representations drift over time" point, e.g. GPU prices rise and
        # mouse prices fall): model.select_i2v_basis(which) swaps in the
        # basis trained on the OTHER temporal half of the interaction data.
        # Retrieval is identical; only the frozen content table changes.
        # adaptive_i2v = {"recent": (vocab,c) tensor, "older": ...}
        self.adaptive_i2v = None
        if adaptive_i2v:
            self.adaptive_i2v = dict(adaptive_i2v)
            self.i2v_key = None

        if strategy == "content":
            assert content_features is not None, \
                "strategy 'content' requires content_features (vocab, c_dim)"
            # frozen content basis (e.g. mean of word2vec/BERT tokens of the
            # item title, or a random frozen projection of item metadata);
            # a single learned map projects it into sequence-model space.
            c_dim = content_features.shape[-1]
            self.register_buffer("content_features", content_features)
            self.content_proj = nn.Linear(c_dim, d_model, bias=False)
            if c_dim == d_model:
                nn.init.eye_(self.content_proj.weight)
            else:
                nn.init.kaiming_uniform_(self.content_proj.weight, a=5**0.5)
            self.strategy_module = build_retriever("content", d_model=d_model,
                                                   tau_init=self.retriever_tau)
        else:
            self.content_features = None
            self.content_proj = None
            self.strategy_module = build_retriever(
                strategy, d_model=d_model, tau_init=self.retriever_tau,
                lambda_init=1.0)
        if strategy in ("sim", "content") and fixed_temperature:
            self.strategy_module.log_tau.requires_grad_(False)
        self.apply(self._init_weights)

    def select_i2v_basis(self, which):
        """Swap the frozen content table to an alternate temporal basis."""
        if not getattr(self, "adaptive_i2v", None):
            return
        self.i2v_key = which
        self.register_buffer(
            "content_features",
            self.adaptive_i2v[which].to(
                device=self.embedding.weight.device, dtype=torch.float32))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def encode_context(self, ctx, ctx_mask):
        x = self.embedding(ctx)
        x = self.pos_enc(x)
        for blk in self.blocks:
            x = blk(x, mask=ctx_mask)
        return self.norm(x)

    def _bank_embedding(self, bank):
        if self.strategy == "content":
            # frozen content vectors projected into the model space by a
            # single learned map; the retrieval basis is item *content*,
            # not the sequence-trained ID table
            return self.content_proj(self.content_features[bank])
        return self.embedding(bank)

    def forward(self, ctx, bank, bank_mask):
        h = self.encode_context(ctx, ctx_mask=(ctx != 0))
        q = h[:, -1, :]
        bank_emb = self._bank_embedding(bank)
        m, w = self.strategy_module(q, bank_emb, bank_mask)
        m = self.mem_proj(m)
        return h, m, w

    def last_hidden(self, ctx, bank, bank_mask):
        h, m, w = self.forward(ctx, bank, bank_mask)
        # context is left-padded (real items at the right, see data._pad),
        # so the last real position is always the final slot
        return h[:, -1, :], m, w

    def _mm(self, h_last=None, m=None):
        # OPTIMIZED: learned gate on the memory term.  Returns a scalar (or
        # 1-elem tensor) g in (0,1); 0.0 for the 'none' strategy.  The gate
        # is a model parameter, so this stays differentiable and is recorded
        # in the checkpoint.
        if self.strategy == "none" or self.mem_gate is None:
            return 0.0
        base = torch.sigmoid(self.mem_gate)
        if self.mem_gate_proj is not None and h_last is not None and m is not None:
            # per-item gate: global gate modulates a candidate-dependent term
            item = torch.sigmoid(
                self.mem_gate_proj(torch.cat([h_last, m], dim=-1)))
            return base * item
        return base

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h_last, m, _ = self.last_hidden(ctx, bank, bank_mask)
        item_ids = torch.arange(1, self.embedding.num_embeddings,
                                device=ctx.device)
        emb = self.embedding(item_ids)
        mm = self._mm(h_last, m)
        scores = (torch.mm(h_last, emb.t()) + mm * torch.mm(m, emb.t())) \
            / self.temperature
        # scores column j corresponds to item_ids[j] = j+1, so target
        # item t sits at column t-1
        logits = F.log_softmax(scores, dim=-1)
        return -logits.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()

    @torch.no_grad()
    def topk_scores(self, ctx, bank, bank_mask, k=50):
        h_last, m, _ = self.last_hidden(ctx, bank, bank_mask)
        item_ids = torch.arange(1, self.embedding.num_embeddings,
                                device=ctx.device)
        emb = self.embedding(item_ids)
        mm = self._mm()
        scores = (torch.mm(h_last, emb.t()) + mm * torch.mm(m, emb.t())) \
            / self.temperature
        topk, idx = scores.topk(k)
        return item_ids[idx], topk


@torch.no_grad()
def hit_ndc(model, samples, device, k=10, batch_size=512):
    """Backward-compat wrapper: single-K HR / NDCG."""
    res = multi_k_metrics(model, samples, device, ks=(k,), batch_size=batch_size)
    return res[f"hr@{k}"], res[f"ndcg@{k}"]

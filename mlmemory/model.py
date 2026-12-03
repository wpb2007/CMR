




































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



        self.mem_gate = None
        if strategy != "none":
            self.mem_gate = nn.Parameter(torch.full((1,), float(gate_init)))
            if gate_frozen:
                self.mem_gate.requires_grad_(False)












        self.adaptive_i2v = None
        if adaptive_i2v:
            self.adaptive_i2v = dict(adaptive_i2v)
            self.i2v_key = None
        self.mem_gate_proj = None
        if adaptive_gate:
            self.mem_gate_proj = nn.Linear(3 * d_model, 1)
            nn.init.zeros_(self.mem_gate_proj.weight)
            nn.init.zeros_(self.mem_gate_proj.bias)

        if strategy == "content":
            assert content_features is not None, \
                "strategy 'content' requires content_features (vocab, c_dim)"








            c_dim = content_features.shape[-1]
            self.register_buffer("content_features", content_features)
            self.content_proj = nn.Linear(c_dim, d_model, bias=False)
            if c_dim == d_model:
                nn.init.eye_(self.content_proj.weight)
            else:
                nn.init.kaiming_uniform_(self.content_proj.weight, a=5**0.5)
            self.q_proj = nn.Linear(d_model, c_dim, bias=False)
            if c_dim == d_model:
                nn.init.eye_(self.q_proj.weight)
            else:
                nn.init.kaiming_uniform_(self.q_proj.weight, a=5**0.5)
            self.strategy_module = build_retriever("content", d_model=c_dim,
                                                   tau_init=self.retriever_tau)
        else:
            self.content_features = None
            self.content_proj = None
            self.q_proj = None
            self.strategy_module = build_retriever(
                strategy, d_model=d_model, tau_init=self.retriever_tau,
                lambda_init=1.0)
        if strategy in ("sim", "content") and fixed_temperature:
            self.strategy_module.log_tau.requires_grad_(False)
        self.apply(self._init_weights)

    def select_i2v_basis(self, which):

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




            return self.content_features[bank]
        return self.embedding(bank)

    def forward(self, ctx, bank, bank_mask):
        h = self.encode_context(ctx, ctx_mask=(ctx != 0))
        q = h[:, -1, :]
        bank_emb = self._bank_embedding(bank)
        if self.strategy == "content":



            q_c = self.q_proj(q)
            m_c, w = self.strategy_module(q_c, bank_emb, bank_mask)
            m = self.mem_proj(self.content_proj(m_c))
        else:
            m, w = self.strategy_module(q, bank_emb, bank_mask)
            m = self.mem_proj(m)
        return h, m, w

    def last_hidden(self, ctx, bank, bank_mask):
        h, m, w = self.forward(ctx, bank, bank_mask)


        return h[:, -1, :], m, w

    def _base_gate(self):

        if self.strategy == "none" or self.mem_gate is None:
            return 0.0
        return torch.sigmoid(self.mem_gate)

    def _gate(self, h_last, m, cand_emb=None):









        base = self._base_gate()
        if self.mem_gate_proj is None:
            return base

        if cand_emb.dim() == 2:
            B = h_last.shape[0]
            z = torch.cat([h_last[:, None, :].expand(B, cand_emb.size(0), -1),
                           m[:, None, :].expand(B, cand_emb.size(0), -1),
                           cand_emb[None, :, :].expand(B, cand_emb.size(0), -1)],
                          dim=-1)
        else:
            B = h_last.shape[0]
            K = cand_emb.size(1)
            z = torch.cat([h_last[:, None, :].expand(B, K, -1),
                           m[:, None, :].expand(B, K, -1),
                           cand_emb], dim=-1)
        return base * torch.sigmoid(self.mem_gate_proj(z)).squeeze(-1)

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h_last, m, _ = self.last_hidden(ctx, bank, bank_mask)
        item_ids = torch.arange(1, self.embedding.num_embeddings,
                                device=ctx.device)
        emb = self.embedding(item_ids)
        if self.mem_gate_proj is not None:


            mm = self._gate(h_last, m, emb)
            scores = (torch.mm(h_last, emb.t())
                      + mm * torch.mm(m, emb.t())) / self.temperature
        else:
            mm = self._gate(h_last, m, None)
            scores = (torch.mm(h_last, emb.t()) + mm * torch.mm(m, emb.t())) \
                / self.temperature


        logits = F.log_softmax(scores, dim=-1)
        return -logits.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()

    @torch.no_grad()
    def topk_scores(self, ctx, bank, bank_mask, k=50):
        h_last, m, _ = self.last_hidden(ctx, bank, bank_mask)
        item_ids = torch.arange(1, self.embedding.num_embeddings,
                                 device=ctx.device)
        emb = self.embedding(item_ids)
        if self.mem_gate_proj is not None:









            base = self._base_gate()
            s_base = (torch.mm(h_last, emb.t())
                      + base * torch.mm(m, emb.t())) / self.temperature

            _, pool_idx = s_base.topk(min(2 * k, emb.size(0)))
            emb_p = emb[pool_idx]
            g_p = self._gate(h_last, m, emb_p)
            h_part = torch.bmm(h_last[:, None, :],
                               emb_p.transpose(1, 2)).squeeze(1)
            m_part = torch.bmm(m[:, None, :],
                               emb_p.transpose(1, 2)).squeeze(1)
            s_pool = (h_part + g_p * m_part) / self.temperature
            _, idx = s_pool.topk(k, dim=-1)
            chosen = pool_idx.gather(1, idx)
            return item_ids[chosen], (s_pool.gather(1, idx))
        mm = self._gate(h_last, m, None)
        scores = (torch.mm(h_last, emb.t()) + mm * torch.mm(m, emb.t())) \
            / self.temperature
        topk, idx = scores.topk(k)
        return item_ids[idx], topk


@torch.no_grad()
def hit_ndc(model, samples, device, k=10, batch_size=512):

    res = multi_k_metrics(model, samples, device, ks=(k,), batch_size=batch_size)
    return res[f"hr@{k}"], res[f"ndcg@{k}"]

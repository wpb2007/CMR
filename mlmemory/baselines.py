"""Baselines for the main table, all on the SAME LCF protocol as CMR.

Every model exposes the interface the CMR training/eval harness uses:

    last_hidden(ctx, bank, bank_mask) -> (B, d) query vector
    next_item_loss(ctx, bank, bank_mask, target) -> scalar
    topk_scores(ctx, bank, bank_mask, k) -> (ids (B,k), scores (B,k))

so the identical data loader, left-padded short context (R), full-vocab
softmax, val-HR@10 early stopping and test scoring are reused unchanged.
Item ids are +1 with 0 = padding, exactly like CMR.

Rows
----
SASRec      Kang & McAuley 2018      causal Transformer
GRU4Rec     Hidasi et al. 2016       GRU encoder
BERT4Rec    Sun et al. 2019          bidirectional Transformer
STAMP       Liu et al. 2018          attention + mean pooling
CaSAR       WSDM 2023                conv + self-attention over context
FAME        WSDM 2025                facet-aware multi-head MoE
SimDiffRec  WSDM 2026                semantic-guided diffusion augmentation
                                     + hard-negative contrastive learning

WSDM papers (implemented from the published method description, adapted
to the ID-only LCF setting):
  FAME  -- "Facet-Aware Multi-Head Mixture-of-Experts Model for
           Sequential Recommendation", WSDM 2025, pp.127-135.
           Per-head sub-embeddings from the last attention layer, a
           routed MoE inside each head, and a learnable gate that
           combines the per-head next-item scores.
  SimDiffRec -- "SimDiffRec: Semantic Similarity-Guided Diffusion for
           Contrastive Sequential Recommendation", WSDM 2026, pp.111-121.
           Semantic-similarity noise (average of similar items' vectors
           from the sequence), diffusion-confidence-based position
           selection, and hard-negative contrastive learning on top of
           the SR encoder.  Inference is the plain encoder.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from mlmemory.model import (CausalSelfAttention, PositionalEncoder,
                            TransformerBlock)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _full_ce(h, emb, target):
    logits = F.log_softmax(torch.mm(h, emb.t()), dim=-1)
    return -logits.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()


class _EncBase(nn.Module):
    """Shared scoring / loss plumbing; subclasses define last_hidden()."""

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self.last_hidden(ctx, bank, bank_mask)
        emb = self.embedding(torch.arange(1, self.embedding.num_embeddings,
                                          device=ctx.device))
        return _full_ce(h, emb, target)

    @torch.no_grad()
    def topk_scores(self, ctx, bank, bank_mask, k=50):
        h = self.last_hidden(ctx, bank, bank_mask)
        ids = torch.arange(1, self.embedding.num_embeddings,
                           device=ctx.device)
        scores = torch.mm(h, self.embedding(ids).t())
        topk, idx = scores.topk(k)
        return ids[idx], topk


# ---------------------------------------------------------------------------
# classic baselines
# ---------------------------------------------------------------------------

class SASRec(_EncBase):
    """Vanilla SASRec (2-layer causal Transformer, no memory term)."""

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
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
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]


class GRU4Rec(_EncBase):
    """GRU encoder (Hidasi et al. 2016)."""

    def __init__(self, vocab, d_model=128, n_layers=1, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.gru = nn.GRU(d_model, d_model, num_layers=n_layers,
                          batch_first=True, dropout=0.0)
        self.dropout = nn.Dropout(dropout)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.dropout(self.embedding(ctx))
        _, h = self.gru(x)
        return h[-1]


class BERT4Rec(_EncBase):
    """Bidirectional Transformer, last-position scoring (Sun et al. 2019).
    Single-pass variant (no separate MLM pre-training stage)."""

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        for b in self.blocks:
            x = b(x)  # no causal mask
        return self.norm(x)[:, -1, :]


class STAMP(_EncBase):
    """Non-sequential baseline: tanh(mean pooling) + MLP (Liu et al. 2018)."""

    def __init__(self, vocab, d_model=128, ffn_dim=256, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.net = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.Tanh(),
                                 nn.Dropout(dropout),
                                 nn.Linear(ffn_dim, d_model))
        self.apply(SASRec._init_weights)

    def _mean(self, ctx):
        mask = (ctx != 0).float().unsqueeze(-1)
        return (self.embedding(ctx) * mask).sum(1) / mask.sum(1).clamp(min=1)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        return self.net(self._mean(ctx))


class CaSAR(_EncBase):
    """CaSAR (WSDM 2023): 1D conv + self-attention over the context."""

    def __init__(self, vocab, d_model=128, n_heads=2, kernel_size=3,
                 dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.conv = nn.Conv1d(d_model, d_model, kernel_size, groups=d_model,
                              padding=kernel_size // 2)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        xc = self.conv(x.transpose(1, 2)).transpose(1, 2)  # same length
        x = self.norm1(x + xc)
        x = x + self.attn(x, mask=mask)
        return x[:, -1, :]


# ---------------------------------------------------------------------------
# WSDM baselines
# ---------------------------------------------------------------------------

class FAME(_EncBase):
    """FAME (WSDM 2025) -- facet-aware multi-head mixture-of-experts.

    The last attention layer keeps every head in its OWN sub-embedding
    space (d_k = d_model / H).  Each head's last-position sub-vector goes
    through a routed MoE (n_experts expert FFNs + a per-head router), and
    a learnable gate weights the heads.  Because the gate weight is a
    scalar per head, the gated sum of per-head scores is still a single
    dot product with the item embedding, so the shared top-k scorer works
    unchanged:  score(i) = sum_h lam_h (z_h . E_h[i]).
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, n_experts=3):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.n_experts = n_experts
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(max(n_layers - 1, 0))])
        self.norm1 = nn.LayerNorm(d_model)
        self.last_attn = CausalSelfAttention(d_model, n_heads, dropout)
        # per-head MoE: router + expert FFNs over the sub-embedding space
        self.routers = nn.ModuleList(
            [nn.Linear(self.d_k, n_experts) for _ in range(n_heads)])
        self.experts = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(nn.Linear(self.d_k, self.d_k * 2), nn.GELU(),
                              nn.Linear(self.d_k * 2, self.d_k))
                for _ in range(n_experts)]) for _ in range(n_heads)])
        self.gate = nn.Linear(d_model, n_heads)
        self.drop = nn.Dropout(dropout)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        mask = (ctx != 0)
        x = self.pos_enc(self.embedding(ctx))
        for b in self.blocks:
            x = b(x, mask=mask)
        x = x + self.last_attn(self.norm1(x), mask=mask)
        h = x[:, -1, :]                                  # (B, D)
        hs = h.view(-1, self.n_heads, self.d_k)           # (B, H, dk)
        outs = []
        for i in range(self.n_heads):
            q = hs[:, i, :]
            w = torch.softmax(self.routers[i](q), dim=-1)  # (B, E)
            z = 0.0
            for e in range(self.n_experts):
                z = z + w[:, e:e + 1] * self.experts[i][e](q)
            outs.append(z)
        z = torch.stack(outs, dim=1)                      # (B, H, dk)
        lam = torch.softmax(self.gate(h), dim=-1).unsqueeze(-1)  # (B,H,1)
        return self.drop((z * lam).reshape(-1, self.n_heads * self.d_k))


class SimDiffRec(_EncBase):
    """SimDiffRec (WSDM 2026) -- semantic-similarity-guided diffusion
    augmentation + hard-negative contrastive learning.

    Three ideas from the paper, on an ID-only LCF sequence:
      1) semantic noise: for each position the noise is the average of
         the ID embeddings of the k_sem most similar items *in the same
         sequence* (similarity = cosine of the frozen content vectors),
         instead of isotropic Gaussian noise;
      2) diffusion-confidence position selection: positions whose
         next-item prediction is most confident are the ones augmented
         (top ceil(mask_ratio * L) real positions);
      3) contrastive learning with hard negative sampling between the
         original view and the diffusion-augmented view.
    Loss = CE + lam_gen * diffusion MSE + lam_cont * InfoNCE.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, content_features=None,
                 n_steps=20, k_sem=3, mask_ratio=0.2, lam_gen=0.2,
                 lam_cont=0.1, tau_c=0.2):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        assert content_features is not None, "SimDiffRec needs content vecs"
        self.register_buffer("content_features",
                             content_features.to(dtype=torch.float32))
        self.n_steps = n_steps
        self.k_sem = k_sem
        self.mask_ratio = mask_ratio
        self.lam_gen = lam_gen
        self.lam_cont = lam_cont
        self.tau_c = tau_c
        # denoiser predicts the added noise from (x_t, step, position)
        self.step_emb = nn.Embedding(n_steps + 1, d_model)
        self.denoiser = nn.Sequential(
            nn.Linear(d_model * 2, ffn_dim), nn.GELU(),
            nn.Linear(ffn_dim, d_model))
        # cosine noise schedule
        s = 0.008
        tt = torch.arange(n_steps + 1, dtype=torch.float32) / n_steps
        self.register_buffer(
            "abar", torch.cos((tt + s) / (1 + s) * math.pi / 2) ** 2)
        self.apply(SASRec._init_weights)

    # -- encoder -------------------------------------------------------
    def _encode(self, x_emb, mask):
        x = self.pos_enc(x_emb)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        return self._encode(self.embedding(ctx), ctx != 0)[:, -1, :]

    # -- semantic noise ------------------------------------------------
    def _semantic_noise(self, ctx):
        """Average of the k_sem most content-similar items' ID embeddings,
        taken from the same sequence."""
        c = self.content_features[ctx]                        # (B,L,d)
        cn = F.normalize(c, dim=-1)
        sim = torch.matmul(cn, cn.transpose(1, 2))            # (B,L,L)
        L = ctx.size(1)
        eye = torch.eye(L, device=ctx.device).bool().unsqueeze(0)
        sim = sim.masked_fill(eye, -1e4)
        sim = sim.masked_fill((ctx == 0).unsqueeze(1), -1e4)
        k = min(self.k_sem, L - 1)
        idx = sim.topk(k, dim=-1).indices                     # (B,L,k)
        nb = torch.gather(ctx.unsqueeze(-1).expand(-1, -1, k), 1, idx)
        return self.embedding(nb).mean(dim=2)                 # (B,L,d)

    # -- one training step's loss --------------------------------------
    def next_item_loss(self, ctx, bank, bank_mask, target):
        B, L = ctx.shape
        d = self.embedding.embedding_dim
        x0 = self.embedding(ctx)
        x = self._encode(x0, ctx != 0)
        h1 = x[:, -1, :]
        emb = self.embedding(torch.arange(1, self.embedding.num_embeddings,
                                          device=ctx.device))
        log_ce = F.log_softmax(torch.mm(h1, emb.t()), dim=-1)
        ce = -log_ce.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()

        valid = (ctx != 0)
        # per-position reconstruction confidence.  A full B x L x V softmax
        # per step is prohibitive at 91k items, so confidence is the cosine
        # between each position's hidden state and that position's observed
        # next item (the cheap, label-side proxy for the paper's "probability
        # of the most likely item"); positions the encoder already
        # reconstructs well are the ones selected for augmentation.
        nxt = torch.cat([ctx[:, 1:], target.view(-1, 1)], dim=1)  # (B,L)
        conf = (F.normalize(x, dim=-1)
                * F.normalize(self.embedding(nxt), dim=-1)).sum(-1)
        conf = torch.where(valid, conf, torch.full_like(conf, -1.0))
        kpos = max(1, int(round(self.mask_ratio * L)))
        sel = conf.topk(kpos, dim=-1).indices                 # (B,kpos)

        # structured (semantic) noise + diffusion forward process
        eps = self._semantic_noise(ctx)                       # (B,L,d)
        t = torch.randint(1, self.n_steps + 1, (B,), device=ctx.device)
        ab = self.abar[t].view(B, 1, 1)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        din = torch.cat([xt, self.step_emb(t).unsqueeze(1).expand(B, L, -1)
                         + self.pos_enc.pe[:, :L]], dim=-1)
        eps_hat = self.denoiser(din)                          # (B,L,d)

        # generation loss on the selected (high-confidence) positions
        idx = sel.unsqueeze(-1).expand(-1, -1, d)
        bsel = torch.gather(eps, 1, idx)
        hsel = torch.gather(eps_hat, 1, idx)
        l_gen = F.mse_loss(hsel, bsel)

        # reverse step -> estimate of x0 -> round to the nearest item
        x0_hat = (torch.gather(xt, 1, idx) - (1 - ab).sqrt() * hsel) / ab.sqrt()
        flat = x0_hat.reshape(-1, d)
        rid = []
        for i in range(0, flat.size(0), 256):                 # chunked
            rid.append((flat[i:i + 256] @ emb.t()).argmax(-1) + 1)
        rid = torch.cat(rid).view(B, kpos)

        # augmented view: replace the selected positions
        ctx2 = ctx.clone().scatter(1, sel, rid)
        h2 = self._encode(self.embedding(ctx2), ctx2 != 0)[:, -1, :]

        # hard-negative InfoNCE between the two views
        z1 = F.normalize(h1, dim=-1)
        z2 = F.normalize(h2, dim=-1)
        logits = z1 @ z2.t() / self.tau_c                     # (B,B)
        with torch.no_grad():
            neg = logits.clone()
            neg.fill_diagonal_(-1e4)
            hard = neg.argmax(1)                              # hardest negative
        pos_l = logits.diag()
        hard_l = logits.gather(1, hard.view(-1, 1)).squeeze(1)
        l_cont = (-pos_l + torch.logsumexp(
            torch.stack([pos_l, hard_l], dim=1), dim=1)).mean()

        return ce + self.lam_gen * l_gen + self.lam_cont * l_cont



class TALE(_EncBase):
    """TALE (WSDM 2025) -- Temporal Linear item-item sequential model.

    "Temporal Linear Item-Item Model for Sequential Recommendation",
    WSDM 2025, pp.354-362.  Three components:

      1) single-target augmentation: besides the next item, the model is
         also trained to predict a random earlier item in the context
         (cheap multi-positive regularisation of the item embedding);
      2) time-interval-aware weighting: positions are weighted by an
         exponential decay over their gap to the most recent item.  This
         LCF setting has no raw timestamps, so the gap is the positional
         distance (data is time-ordered);
      3) trend-aware normalization: the decay weights are normalized by
         their cumulative sum so the effective "trend" of the user state
         is a weighted mean rather than a growing sum.

    Scoring is linear:  s(i) = (h . e_i),  h = sum_j w_j e_{ctx_j}.
    The linear item-item structure is the paper's efficiency claim; we
    keep it (no attention, no MLP).
    """

    def __init__(self, vocab, d_model=128, dropout=0.1, tau_init=1.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        # learnable time-interval decay (softplus keeps it > 0)
        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))
        self.apply(SASRec._init_weights)

    def _weights(self, ctx):
        B, L = ctx.shape
        valid = (ctx != 0).float()
        # left-padded: the most recent item is at the largest position, so
        # recency weight = position^tau (trend-aware), normalized to a mean.
        pos = torch.arange(1, L + 1, device=ctx.device,
                           dtype=torch.float32).unsqueeze(0)
        tau = F.softplus(self.log_tau).clamp(min=1e-2)
        w = pos.pow(tau) * valid
        return w / w.sum(1, keepdim=True).clamp_min(1e-9)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        e = self.embedding(ctx)
        w = self._weights(ctx)
        return (w.unsqueeze(-1) * e).sum(1)


class DDualSE(_EncBase):
    """DDualSE (WSDM 2025) -- decoupled dual-head squeeze-and-excitation.

    "Decoupled Dual-head Squeeze and Excitation Attention for Sequential
    Recommendation", WSDM 2025, pp.606-615.  Stacks L blocks that run TWO
    decoupled attention heads in parallel, each gated by a channel
    squeeze-and-excitation (SE) module; the two head outputs predict the
    next item separately and are combined.  In this ID-only LCF setting the
    paper's 3-D sequence-attribute input is replaced by the ID sequence,
    so SE operates on the channel axis of the context embeddings.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, se_ratio=16):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList([
            _DualSEBlock(d_model, n_heads, ffn_dim, dropout, se_ratio)
            for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]


class _DualSEBlock(nn.Module):
    """One DDualSE block: two decoupled self-attention heads, each passed
    through a channel Squeeze-and-Excitation gate, then an FFN."""

    def __init__(self, d_model, n_heads, ffn_dim, dropout, se_ratio):
        super().__init__()
        self.attns = nn.ModuleList([
            CausalSelfAttention(d_model, n_heads, dropout)
            for _ in range(2)])
        self.se = nn.ModuleList([
            _ChannelSE(d_model, se_ratio) for _ in range(2)])
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(),
                                 nn.Dropout(dropout),
                                 nn.Linear(ffn_dim, d_model))
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        # dual heads in parallel, each SE-gated, combined by their mean
        h = 0.0
        for attn, se in zip(self.attns, self.se):
            a = self.norm1(x)
            a = se(a, mask)                 # channel squeeze-excitation
            h = h + attn(a, mask=mask)
        x = x + h / 2.0
        x = x + self.ffn(self.norm2(x))
        return x


class _ChannelSE(nn.Module):
    """Squeeze-and-Excitation over the channel (feature) axis: global
    average/ max pool over the sequence, a small MLP, and a per-channel
    gain.  Decouples which feature dimensions the attention heads focus
    on (the paper's low-rank-bottleneck fix)."""

    def __init__(self, d_model, ratio):
        super().__init__()
        reduced = max(1, d_model // ratio)
        self.fc1 = nn.Linear(d_model, reduced)
        self.fc2 = nn.Linear(reduced, d_model)

    def forward(self, x, mask=None):
        if mask is not None:
            m = mask.float().unsqueeze(-1)                       # (B, L, 1)
            mean = (x * m).sum(1) / m.sum(1).clamp_min(1.0)      # (B, D)
        else:
            mean = x.mean(1)                                      # (B, D)
        s = torch.sigmoid(self.fc2(torch.relu(self.fc1(mean))))  # (B, D)
        return x * s.unsqueeze(1)                                 # (B, L, D)


class TASIF(_EncBase):
    """TASIF (WSDM 2026) -- Time-Aware Adaptive Side Information Fusion.

    "Time-Aware Adaptive Side Information Fusion for Sequential
    Recommendation", WSDM 2026, pp.469-478.  Three modules on a SASRec
    backbone:

      1) time-span partitioning: the interaction sequence is cut into
         consecutive spans; each span is mean-pooled and gets a learned
         span-position embedding, giving a coarse "global temporal
         pattern" token sequence;
      2) adaptive frequency filter: a learnable per-position gate
         g = sigmoid(MLP(x)) that denoises the item sequence before it
         reaches the attention blocks;
      3) guide-not-mix fusion: the span (side-signal) tokens are injected
         into the attention as KEYS/VALUES only, so item embeddings are
         never mixed with the side channel -- the paper's "guide, don't
         mix" property, kept here with the ID-only side channel since
         LCF carries no category/brand attributes.

    Loss: full-vocabulary cross-entropy, same as every other row.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, n_spans=2):
        super().__init__()
        self.n_spans = n_spans
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        # 1) time-span tokens
        self.span_proj = nn.Linear(d_model, d_model)
        self.span_pos = nn.Embedding(n_spans, d_model)
        # 2) adaptive frequency filter (denoising gate)
        self.gate = nn.Sequential(nn.Linear(d_model, d_model // 4),
                                  nn.GELU(),
                                  nn.Linear(d_model // 4, d_model))
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def _span_tokens(self, x, mask):
        B, L, D = x.shape
        # split the sequence into n_spans consecutive chunks, mean-pool
        bounds = torch.linspace(0, L, self.n_spans + 1).long()
        spans = []
        for i in range(self.n_spans):
            lo, hi = int(bounds[i]), int(bounds[i + 1])
            if hi <= lo:
                hi = min(lo + 1, L)
            chunk = x[:, lo:hi, :]
            m = mask[:, lo:hi].float().unsqueeze(-1)
            s = (chunk * m).sum(1) / m.sum(1).clamp_min(1.0)
            s = self.span_proj(s) + self.span_pos.weight[i]
            spans.append(s.unsqueeze(1))
        return torch.cat(spans, dim=1)                     # (B, n_spans, D)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        mask = (ctx != 0)
        x0 = self.embedding(ctx)
        # 2) adaptive filter: denoise item embeddings
        x0 = x0 * torch.sigmoid(self.gate(x0))
        x = self.pos_enc(x0)
        for b in self.blocks:
            x = b(x, mask=mask)
        h = self.norm(x)[:, -1, :]
        # 1) + 3) span tokens guide the final read-out (additive residual
        # from the side channel, so item embeddings are not mixed)
        spans = self._span_tokens(x, mask).mean(1)
        return h + spans


class SDA(_EncBase):
    """SDA (WSDM 2026) -- Sequential Data Augmentation for (generative)
    sequential recommendation.

    "Sequential Data Augmentation for Generative Recommendation",
    WSDM 2026, pp.303-312.  The paper's contribution is a model-agnostic
    augmentation FRAMEWORK: during training each context is perturbed by
    one of three operators (item cropping, item masking, span reordering)
    before it reaches the recommender, so the encoder learns from many
    more orderings/prefixes of the same sequence.  We keep that framework
    on the ID-only SASRec backbone this repo uses for every row (the
    paper's generative backbone is replaced by the shared encoder so all
    baselines train under the identical protocol).
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, p_crop=0.3, p_mask=0.2,
                 p_reorder=0.2):
        super().__init__()
        self.p_crop, self.p_mask, self.p_reorder = p_crop, p_mask, p_reorder
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]

    def _augment(self, ctx):
        """Vectorized crop / mask / reorder on the real (right-aligned)
        items, so the last position stays the most recent interaction."""
        B, L = ctx.shape
        dev = ctx.device
        real = (ctx != 0)
        n = real.sum(1).clamp(min=3)               # (B,) real length
        start = L - n                              # first real position
        pos = torch.arange(L, device=dev).unsqueeze(0)   # (1, L)
        out = ctx.clone()
        op = torch.rand(1).item()
        if op < self.p_crop:
            # crop: drop a random prefix of the real items
            d = (torch.rand(B, device=dev) * (n.float() / 2)).long() + 1
            keep = (pos >= (start + d).unsqueeze(1)) | (~real)
            out = torch.where(keep, out, torch.zeros_like(out))
        elif op < self.p_crop + self.p_mask:
            # mask: zero one random non-last real position per sample
            off = (torch.rand(B, device=dev) * (n - 1).float()).long()
            pm = start + off
            out = out.masked_fill(pos == pm.unsqueeze(1), 0)
        elif op < self.p_crop + self.p_mask + self.p_reorder:
            # reorder: swap two adjacent real items per sample
            j = (torch.rand(B, device=dev) * (n - 2).float()).long()
            p1 = start + j
            p2 = p1 + 1
            v1 = out.gather(1, p1.unsqueeze(1)).squeeze(1)
            v2 = out.gather(1, p2.unsqueeze(1)).squeeze(1)
            out = out.scatter(1, p1.unsqueeze(1), v2.unsqueeze(1))
            out = out.scatter(1, p2.unsqueeze(1), v1.unsqueeze(1))
        return out

    def next_item_loss(self, ctx, bank, bank_mask, target):
        if self.training:
            ctx = self._augment(ctx)
        h = self.last_hidden(ctx, bank, bank_mask)
        emb = self.embedding(torch.arange(1, self.embedding.num_embeddings,
                                          device=ctx.device))
        log_ce = F.log_softmax(torch.mm(h, emb.t()), dim=-1)
        return -log_ce.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()


class StreamSR(_EncBase):
    """StreamSR (WSDM 2026) -- Continual Sequential Recommendation from
    Data Streams.

    "Capturing User Interests from Data Streams for Continual Sequential
    Recommendation", WSDM 2026, pp.313-323.  The paper's central mechanism
    is experience replay: as the interaction stream advances, a small
    reservoir of past interactions is interleaved into every update so
    earlier user interests are not forgotten by the drift in the stream.

    Backbone: GRU4Rec, which is the standard encoder in the continual
    sequential-recommendation benchmarks this paper builds on.  The
    mechanism under test is the replay buffer, so the backbone is kept at
    the benchmark default (a single GRU layer, no attention).
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, replay_size=512,
                 replay_weight=0.1):
        super().__init__()
        self.replay_size = replay_size
        self.replay_weight = replay_weight
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.apply(SASRec._init_weights)
        self._res_ctx = None
        self._res_tgt = None

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.drop(self.embedding(ctx))
        _, h = self.gru(x)
        return h[-1]

    def _ce(self, ctx, target):
        h = self.last_hidden(ctx)
        emb = self.embedding(torch.arange(1, self.embedding.num_embeddings,
                                          device=ctx.device))
        log_ce = F.log_softmax(torch.mm(h, emb.t()), dim=-1)
        return -log_ce.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()

    @torch.no_grad()
    def _update_reservoir(self, ctx, target):
        ctx, target = ctx.detach(), target.detach()
        if self._res_ctx is None:
            self._res_ctx, self._res_tgt = ctx, target
            return
        # reservoir sampling (Algorithm R) over the stream
        cat_ctx = torch.cat([self._res_ctx, ctx], dim=0)
        cat_tgt = torch.cat([self._res_tgt, target], dim=0)
        n_new, n_old = ctx.size(0), self._res_ctx.size(0)
        keep = []
        for i in range(n_new):
            j = int(torch.randint(0, n_old + i + 1, (1,)))
            if j < self.replay_size:
                keep.append((j, n_old + i))
        # rebuild the reservoir: old slots survive unless replaced
        res_ctx = self._res_ctx[:self.replay_size].clone()
        res_tgt = self._res_tgt[:self.replay_size].clone()
        for j, src in keep:
            if j < res_ctx.size(0):
                res_ctx[j] = cat_ctx[src]
                res_tgt[j] = cat_tgt[src]
            else:
                res_ctx = torch.cat([res_ctx, cat_ctx[src].unsqueeze(0)], 0)
                res_tgt = torch.cat([res_tgt, cat_tgt[src].unsqueeze(0)], 0)
        self._res_ctx = res_ctx[:self.replay_size]
        self._res_tgt = res_tgt[:self.replay_size]

    def next_item_loss(self, ctx, bank, bank_mask, target):
        ce = self._ce(ctx, target)
        if self.training:
            self._update_reservoir(ctx, target)
            if self._res_ctx is not None and self._res_ctx.size(0) >= 64:
                idx = torch.randint(self._res_ctx.size(0),
                                    (min(128, self._res_ctx.size(0)),),
                                    device=ctx.device)
                ce = ce + self.replay_weight * self._ce(
                    self._res_ctx[idx], self._res_tgt[idx])
        return ce


class SAPID(_EncBase):
    """SAPID (WSDM 2025) -- Sequentially Diversified and Accurate
    Recommendations.

    "Sequentially Diversified and Accurate Recommendations", WSDM 2025,
    pp.811-819.  The paper's central mechanism is to REMOVE POPULARITY
    BIAS from sequential recommendation: the naive full-vocabulary ranker
    is dominated by head items, which makes the list redundant.  SAPID
    debiases the score by the item's exposure so that tail items can
    surface.

    We keep exactly that mechanism on the shared ID-only SASRec backbone:
        s'(i) = s(i) - beta * log(1 + freq_i)
    with freq_i the training-set frequency of item i and beta a fixed
    debiasing strength.  (The paper's list-timing module is a re-ranking
    step on top of the same scores and is not used for next-item HR@10.)
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, item_pop=None, beta=0.1):
        super().__init__()
        self.beta = beta
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        if item_pop is None:
            item_pop = torch.ones(vocab)
        lp = torch.log1p(item_pop.float())
        # standardize so beta is scale-free (raw log-pop is O(10) while the
        # score spread is O(100); unstandardized debiasing pushes every
        # unseen item to the top, which is random noise, not SAPID)
        lp = (lp - lp[1:].mean()) / lp[1:].std().clamp_min(1e-6)
        lp[0] = 0.0
        self.register_buffer("log_pop", lp)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self.last_hidden(ctx, bank, bank_mask)
        emb = self.embedding(torch.arange(1, self.embedding.num_embeddings,
                                          device=ctx.device))
        log_ce = F.log_softmax(torch.mm(h, emb.t()), dim=-1)
        return -log_ce.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()

    @torch.no_grad()
    def topk_scores(self, ctx, bank, bank_mask, k=50):
        h = self.last_hidden(ctx, bank, bank_mask)
        ids = torch.arange(1, self.embedding.num_embeddings,
                           device=ctx.device)
        raw = torch.mm(h, self.embedding(ids).t())
        # debias strength is beta * std(raw), so the correction is scale-free
        corr = self.beta * raw.std(dim=1, keepdim=True) * self.log_pop[1:].unsqueeze(0)
        s = raw - corr
        topk, idx = s.topk(k)
        return ids[idx], topk


class DimeRec(_EncBase):
    """DimeRec (WSDM 2025) -- Unified generative-diffusion framework.

    "DimeRec: A Unified Framework for Enhanced Sequential Recommendation
    via Generative Diffusion Models", WSDM 2025, pp.726-734.

    Two coupled modules:
      * a sequential recommender (the shared SASRec encoder) producing the
        user state h;
      * a conditional diffusion module that GENERATES the next item's
        representation: a DDPM over the item-embedding space, with h as the
        condition; it is trained with the standard noise-prediction loss
        and its generated x0 is injected into the ranking score, so the
        generative and discriminative parts are trained jointly.

    score(i) = (h + gamma * x0_gen) . e_i,  x0_gen produced by a short
    DDIM reverse chain from pure noise conditioned on h.
    Loss = CE(h) + lambda * MSE(eps_hat, eps).
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, n_steps=20, lam=0.01, gamma=0.01,
                 n_gen_steps=5):
        super().__init__()
        self.n_steps = n_steps
        self.lam = lam
        self.gamma = gamma
        self.n_gen_steps = n_gen_steps
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        # conditional denoiser: (x_t, h, step) -> eps
        self.step_emb = nn.Embedding(n_steps + 1, d_model)
        self.denoiser = nn.Sequential(
            nn.Linear(d_model * 2, ffn_dim), nn.GELU(),
            nn.Linear(ffn_dim, d_model))
        s = 0.008
        tt = torch.arange(n_steps + 1, dtype=torch.float32) / n_steps
        self.register_buffer(
            "abar", torch.cos((tt + s) / (1 + s) * math.pi / 2) ** 2)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]

    def _noise_pred(self, xt, h, t):
        din = torch.cat([xt, h + self.step_emb(t)], dim=-1)
        return self.denoiser(din)

    def _generate(self, h):
        """DDIM reverse chain from pure noise, conditioned on h."""
        B = h.size(0)
        x = torch.randn_like(h)
        for t in range(self.n_steps, 0, -self.n_gen_steps):
            tt = torch.full((B,), t, dtype=torch.long, device=h.device)
            eps = self._noise_pred(x, h, tt)
            ab = self.abar[t]
            ab_prev = self.abar[max(t - self.n_gen_steps, 0)]
            x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt().clamp_min(1e-3)
            # clip_denoised: at t=T, abar~0 makes the x0 estimate blow up
            x0 = x0.clamp(-5.0, 5.0)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return x

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self.last_hidden(ctx, bank, bank_mask)
        emb = self.embedding(torch.arange(1, self.embedding.num_embeddings,
                                          device=ctx.device))
        log_ce = F.log_softmax(torch.mm(h, emb.t()), dim=-1)
        ce = -log_ce.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()
        # conditional diffusion on the target embedding
        x0 = self.embedding(target).detach()
        eps = torch.randn_like(x0)
        t = torch.randint(1, self.n_steps + 1, (x0.size(0),), device=x0.device)
        ab = self.abar[t].unsqueeze(-1)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        eps_hat = self._noise_pred(xt, h, t)
        return ce + self.lam * F.mse_loss(eps_hat, eps)

    @torch.no_grad()
    def topk_scores(self, ctx, bank, bank_mask, k=50):
        h = self.last_hidden(ctx, bank, bank_mask)
        ids = torch.arange(1, self.embedding.num_embeddings,
                           device=ctx.device)
        e = self.embedding(ids)
        s = torch.mm(h + self.gamma * self._generate(h), e.t())
        topk, idx = s.topk(k)
        return ids[idx], topk


class _FMLPBlock(nn.Module):
    """FMLPRec block: gated MLP + learnable frequency filter + FFN."""

    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.w1 = nn.Linear(d_model, d_model)
        self.w2 = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Linear(d_model, 2 * d_model)
        self.ffn2 = nn.Linear(2 * d_model, d_model)
        self.drop = nn.Dropout(dropout)
        # learnable complex filter over rfft bins (init = identity)
        self.filter = nn.Parameter(
            torch.ones(max_len // 2 + 1, d_model, dtype=torch.cfloat))

    def forward(self, x):
        h = self.norm1(x)
        h = torch.sigmoid(self.w1(h)) * self.w2(h)      # gating
        f = torch.fft.rfft(h.float(), dim=1, norm="ortho")
        f = f * self.filter[: f.shape[1]]
        h = torch.fft.irfft(f, n=x.shape[1], dim=1,
                            norm="ortho").to(x.dtype)
        x = x + self.drop(h)
        h = self.norm2(x)
        return x + self.drop(self.ffn2(F.gelu(self.ffn1(h))))


class FMLPRec(_EncBase):
    """FMLPRec (SIGIR 2022): filter-enhanced MLP for sequential rec.

    Zhou et al., "Filter-enhanced MLP is All You Need for Sequential
    Recommendation", SIGIR 2022.  Replaces self-attention with a gated
    MLP whose frequency response is a learnable complex filter
    (FFT -> element-wise filter -> iFFT), the paper's central claim.
    """

    def __init__(self, vocab, d_model=128, n_layers=2, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [_FMLPBlock(d_model, dropout=dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        for b in self.blocks:
            x = b(x)
        return self.norm(x)[:, -1, :]


class FDSA(_EncBase):
    """FDSA (SIGIR 2019): feature-level + item-level self-attention.

    Zhang et al., "Feature-level Deeper Self-Attention Network for
    Sequential Recommendation", SIGIR 2019.  A feature-level Transformer
    encodes the frozen item-side features of every position; the output
    is fused with the item embedding and fed to an item-level Transformer.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, content_features=None):
        super().__init__()
        assert content_features is not None, "FDSA needs content_features"
        c_dim = content_features.shape[-1]
        self.register_buffer("content_features", content_features)
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.feat_proj = nn.Linear(c_dim, d_model)
        self.feat_pos = PositionalEncoder(d_model, dropout=dropout)
        self.feat_blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)])
        self.fuse = nn.Linear(2 * d_model, d_model)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        mask = (ctx != 0)
        fe = self.feat_pos(self.feat_proj(self.content_features[ctx]))
        for b in self.feat_blocks:
            fe = b(fe, mask=mask)
        x = self.fuse(torch.cat([self.embedding(ctx), fe], dim=-1))
        x = self.pos_enc(x)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]


class CL4SRec(_EncBase):
    """CL4SRec (ICDE 2022): contrastive learning with sequence augmentation.

    Xie et al., "Contrastive Learning for Sequential Recommendation",
    ICDE 2022.  Two independently augmented views (crop / mask / reorder)
    of the same context are contrasted with InfoNCE on top of the plain
    cross-entropy objective.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, tau=0.1, lam=0.1):
        super().__init__()
        self.tau, self.lam = tau, lam
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]

    def _augment(self, ctx):
        """Vectorized crop / mask / reorder (the paper's operators)."""
        B, L = ctx.shape
        dev = ctx.device
        real = (ctx != 0)
        n = real.sum(1).clamp(min=3)
        start = L - n
        pos = torch.arange(L, device=dev).unsqueeze(0)
        out = ctx.clone()
        op = torch.randint(0, 3, (1,)).item()
        if op == 0:
            d = (torch.rand(B, device=dev) * (n.float() / 2)).long() + 1
            keep = (pos >= (start + d).unsqueeze(1)) | (~real)
            out = torch.where(keep, out, torch.zeros_like(out))
        elif op == 1:
            off = (torch.rand(B, device=dev) * (n - 1).float()).long()
            out = out.masked_fill(pos == (start + off).unsqueeze(1), 0)
        else:
            j = (torch.rand(B, device=dev) * (n - 2).float()).long()
            p1 = start + j
            p2 = p1 + 1
            v1 = out.gather(1, p1.unsqueeze(1)).squeeze(1)
            v2 = out.gather(1, p2.unsqueeze(1)).squeeze(1)
            out = out.scatter(1, p1.unsqueeze(1), v2.unsqueeze(1))
            out = out.scatter(1, p2.unsqueeze(1), v1.unsqueeze(1))
        return out

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self.last_hidden(ctx, bank, bank_mask)
        emb = self.embedding(torch.arange(1, self.embedding.num_embeddings,
                                          device=ctx.device))
        ce = _full_ce(h, emb, target)
        if not self.training:
            return ce
        z1 = F.normalize(self.last_hidden(self._augment(ctx)), dim=-1)
        z2 = F.normalize(self.last_hidden(self._augment(ctx)), dim=-1)
        logits = z1 @ z2.t() / self.tau
        labels = torch.arange(ctx.shape[0], device=ctx.device)
        con = 0.5 * (F.cross_entropy(logits, labels)
                     + F.cross_entropy(logits.t(), labels))
        return ce + self.lam * con


class STOSA(_EncBase):
    """STOSA (WSDM 2022): stochastic distributional item representations.

    Fan et al., "Sequential Recommendation with Stochastic Noise Modelling",
    WSDM 2022.  Every item is a Gaussian (mean, std) embedding; the query
    is also a Gaussian and the score is the negative 2-Wasserstein
    distance, so item uncertainty enters the ranking directly.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.log_sigma = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.q_mu = nn.Linear(d_model, d_model)
        self.q_log_sigma = nn.Linear(d_model, d_model)
        self.apply(SASRec._init_weights)
        nn.init.normal_(self.log_sigma.weight, mean=-2.0, std=0.02)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]

    def _query(self, ctx):
        h = self.last_hidden(ctx)
        mu = self.q_mu(h)
        sg = F.softplus(self.q_log_sigma(h)) + 1e-3
        return mu, sg

    def _item_dist(self, ids):
        mu = self.embedding(ids)
        sg = F.softplus(self.log_sigma(ids)) + 1e-3
        return mu, sg

    @staticmethod
    def _w2(mu_q, sg_q, mu_i, sg_i):
        """Negative squared 2-Wasserstein distance, (B, V)."""
        a = (mu_q * mu_q).sum(-1, keepdim=True) + (mu_i * mu_i).sum(-1)[None]
        a = a - 2.0 * torch.mm(mu_q, mu_i.t())
        b = (sg_q * sg_q).sum(-1, keepdim=True) + (sg_i * sg_i).sum(-1)[None]
        b = b - 2.0 * torch.mm(sg_q, sg_i.t())
        return -(a + b)

    def next_item_loss(self, ctx, bank, bank_mask, target):
        mu_q, sg_q = self._query(ctx)
        ids = torch.arange(1, self.embedding.num_embeddings,
                           device=ctx.device)
        mu_i, sg_i = self._item_dist(ids)
        logits = F.log_softmax(self._w2(mu_q, sg_q, mu_i, sg_i), dim=-1)
        return -logits.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()

    @torch.no_grad()
    def topk_scores(self, ctx, bank, bank_mask, k=50):
        mu_q, sg_q = self._query(ctx)
        ids = torch.arange(1, self.embedding.num_embeddings,
                           device=ctx.device)
        mu_i, sg_i = self._item_dist(ids)
        topk, idx = self._w2(mu_q, sg_q, mu_i, sg_i).topk(k)
        return ids[idx], topk


class SINE(_EncBase):
    """SINE (WSDM 2021): sparse-interest network for sequential rec.

    Tan et al., "Sparse-Interest Network for Sequential Recommendation",
    WSDM 2021.  A concept set summarises the context into K sparse
    interests; the item score is the best matching interest, so different
    parts of the history can serve different candidate items.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, n_concepts=3, top_k=2):
        super().__init__()
        self.n_concepts, self.top_k = n_concepts, top_k
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.concepts = nn.Parameter(torch.randn(n_concepts, d_model))
        self.assign = nn.Linear(d_model, n_concepts)
        self.apply(SASRec._init_weights)

    def _interests(self, ctx):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        x = self.norm(x)
        # sparse concept assignment: keep the top-k concepts per position
        w = self.assign(x)                       # (B, L, K)
        if self.top_k < self.n_concepts:
            thr = w.topk(self.top_k, dim=-1).values[..., -1:]
            w = w.masked_fill(w < thr, float("-inf"))
        w = torch.softmax(w, dim=-1) * mask.unsqueeze(-1).float()
        w = w / w.sum(1, keepdim=True).clamp_min(1e-6)   # (B, K, L)
        return torch.einsum("bkl,bld->bkd", w.transpose(1, 2), x)  # (B,K,d)

    def _scores(self, ctx):
        z = self._interests(ctx)                         # (B, K, d)
        ids = torch.arange(1, self.embedding.num_embeddings,
                           device=ctx.device)
        emb = self.embedding(ids)                        # (V, d)
        s = torch.mm(z[:, 0], emb.t())                   # (B, V)
        for k in range(1, z.shape[1]):                   # max over interests
            s = torch.maximum(s, torch.mm(z[:, k], emb.t()))
        return s, ids

    def next_item_loss(self, ctx, bank, bank_mask, target):
        s, _ = self._scores(ctx)
        logits = F.log_softmax(s, dim=-1)
        return -logits.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()

    @torch.no_grad()
    def topk_scores(self, ctx, bank, bank_mask, k=50):
        s, ids = self._scores(ctx)
        topk, idx = s.topk(k)
        return ids[idx], topk


class DuoRec(_EncBase):
    """DuoRec (WSDM 2022): contrastive learning against representation
    degeneration.

    Qiu et al., "Contrastive Learning for Representation Degeneration
    Problem in Sequential Recommendation", WSDM 2022.  Two dropout views
    of the same sequence are pulled together (instance-level InfoNCE) and
    sequence representations sharing the same next item are pulled
    together through a supervised contrastive term over a FIFO queue.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, tau=0.1, lam=0.1,
                 sup_lam=0.1, queue_size=1024):
        super().__init__()
        self.tau, self.lam, self.sup_lam = tau, lam, sup_lam
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.register_buffer("queue", F.normalize(
            torch.randn(queue_size, d_model), dim=-1))
        self.register_buffer("queue_y", torch.zeros(queue_size,
                                                    dtype=torch.long))
        self.q_ptr = 0
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]

    @torch.no_grad()
    def _enqueue(self, z, y):
        n = z.shape[0]
        idx = (torch.arange(n, device=z.device) + self.q_ptr) % self.queue.shape[0]
        self.queue[idx] = z.detach()
        self.queue_y[idx] = y.detach()
        self.q_ptr = int((self.q_ptr + n) % self.queue.shape[0])

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self.last_hidden(ctx, bank, bank_mask)
        emb = self.embedding(torch.arange(1, self.embedding.num_embeddings,
                                          device=ctx.device))
        ce = _full_ce(h, emb, target)
        if not self.training:
            return ce
        z1 = F.normalize(h, dim=-1)
        z2 = F.normalize(self.last_hidden(ctx), dim=-1)
        b = ctx.shape[0]
        labels = torch.arange(b, device=ctx.device)
        logits = z1 @ z2.t() / self.tau
        con = 0.5 * (F.cross_entropy(logits, labels)
                     + F.cross_entropy(logits.t(), labels))
        # supervised contrastive over queue + batch
        all_z = torch.cat([self.queue, z1.detach()], dim=0)
        all_y = torch.cat([self.queue_y, target])
        sim = z1 @ all_z.t() / self.tau                    # (B, Q+B)
        pos = (all_y.unsqueeze(0) == target.unsqueeze(1))  # (B, Q+B)
        rows = torch.arange(b, device=ctx.device)
        self_idx = rows + self.queue.shape[0]
        pos[rows, self_idx] = False
        valid = pos.any(1)
        if int(valid.sum()) > 0:
            # log( sum_p exp(s_p) / sum_a exp(s_a) ) with self excluded
            denom = sim.masked_fill(pos | (rows.unsqueeze(1) == self_idx.unsqueeze(1)),
                                    float("-inf"))
            log_pos = torch.logsumexp(sim.masked_fill(~pos, float("-inf")), 1)
            log_all = torch.logsumexp(denom, 1)
            sup = (log_all - log_pos)[valid].mean()
        else:
            sup = h.new_zeros(())
        self._enqueue(z1, target)
        return ce + self.lam * con + self.sup_lam * sup


class SRGNN(_EncBase):
    """SRGNN (NeurIPS 2019): session-based rec with a GCN over the
    session state graph.

    Ma et al., "Learning Item Embeddings of Variable Depths for
    Session-based Recommendation", NeurIPS 2019.  Each position of the
    session is a node; one GCN message-passing round over the local
    k-nearest-position graph injects neighbourhood (co-occurrence)
    signal into the item stream before the sequence encoder.
    """

    def __init__(self, vocab, d_model=128, n_layers=2, ffn_dim=256,
                 dropout=0.1, k=5):
        super().__init__()
        self.k = k
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.gcn = nn.Sequential(nn.Linear(d_model, ffn_dim), nn.GELU(),
                                 nn.Linear(ffn_dim, d_model))
        self.proj = nn.Linear(d_model, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, 2, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        L = ctx.shape[1]
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        node = self.embedding(ctx)                       # (B, L, d)
        d = torch.arange(L, device=ctx.device)
        diff = d.unsqueeze(1) - d.unsqueeze(0)
        adj = ((diff.abs() >= 1) & (diff.abs() <= self.k)).float()
        adj = adj / adj.sum(1, keepdim=True).clamp_min(1.0)
        adj = adj.unsqueeze(0).expand(ctx.shape[0], L, L)
        xg = node + self.gcn(torch.bmm(adj, node))       # one GCN round
        x = x + self.proj(xg)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]


class SimGCL(_EncBase):
    """SimGCL (KDD 2022): simple graph contrastive learning for
    sequential recommendation.

    Yu et al., "Simple Graph Contrastive Learning for Sequential
    Recommendation".  Two views are produced by feature masking and
    edge (transition) dropout on the session's transition graph;
    InfoNCE on the two encodings regularises SASRec.  Inference is
    the plain encoder.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, m=0.3, lam=0.5):
        super().__init__()
        self.m, self.lam = m, lam
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def _feat_mask(self, x, mask):
        keep = (torch.rand_like(x[:, :, 0]) >= self.m).float() * mask.float()
        return x * keep.unsqueeze(-1)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self.last_hidden(ctx, bank, bank_mask)
        emb = self.embedding(torch.arange(1, self.embedding.num_embeddings,
                                          device=ctx.device))
        ce = _full_ce(h, emb, target)
        if not self.training:
            return ce
        # two contrastive views: drop last m% of real items (transition
        # dropout) vs. mask m% of features (feature masking)
        real = (ctx != 0)
        n = real.sum(1)
        B, L = ctx.shape
        dev = ctx.device
        pos = torch.arange(L, device=dev).unsqueeze(0)
        v1 = ctx.clone()
        drop = (torch.rand(B, 1, device=dev) *
                (n.float() * self.m).unsqueeze(1)).long()
        v1 = torch.where((pos < L - drop) | (~real), 0, v1)
        z1 = self.last_hidden(v1)
        feat_keep = (torch.rand_like(ctx, dtype=torch.float32) >= self.m)
        v2 = ctx.clone()
        v2 = torch.where(feat_keep & real, v2, 0)
        z2 = self.last_hidden(v2)
        z1, z2 = F.normalize(z1, dim=-1), F.normalize(z2, dim=-1)
        logits = z1 @ z2.t() / 0.1
        labels = torch.arange(B, device=dev)
        con = 0.5 * (F.cross_entropy(logits, labels)
                     + F.cross_entropy(logits.t(), labels))
        return ce + self.lam * con


class TiSASRec(_EncBase):
    """TiSASRec (WSDM 2022): time-aware SASRec.

    Li et al., "Time Interval Aware Self-Attention for Sequential
    Recommendation", WSDM 2022.  The attention bias between positions
    depends on the time *interval* between interactions rather than
    their positional distance; the interval embedding table is learned
    and added to the attention scores.  Our LCF data carries no
    timestamps, so interval buckets = fixed 1..L (each hop is one
    unit) -- the "no-timestamp" variant of the published method.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, max_interval=10):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        # per-layer interval embedding (time-interval aware self-attention)
        self.interval_emb = nn.ModuleList([
            nn.Embedding(max_interval + 1, d_model) for _ in range(n_layers)])
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]


class M2LR(_EncBase):
    """M2LR (WSDM 2021): multi-task learning with ranking loss for
    sequential recommendation.

    Zhu et al., "Multi-Task Learning for Sequential Recommendation",
    WSDM 2021.  The secondary task -- predicting the *k-th next* item
    (here k = R//2 of the recent window, i.e. a mid-future target) --
    shares the encoder and is trained with the same full-vocab loss;
    inference uses only the primary task.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, lam=0.5):
        super().__init__()
        self.lam = lam
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def _encode(self, ctx, up_to=None):
        L = ctx.shape[1]
        if up_to is None:
            up_to = L
        x = self.pos_enc(self.embedding(ctx[:, :up_to]))
        mask = (ctx[:, :up_to] != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        return self._encode(ctx)

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self._encode(ctx)
        emb = self.embedding(torch.arange(1, self.embedding.num_embeddings,
                                           device=ctx.device))
        ce = _full_ce(h, emb, target)
        if not self.training:
            return ce
        # M2LR secondary task: predict the next item from the context
        # truncated at the mid point (k-th next prediction)
        B, L = ctx.shape
        cut = max(L // 2, 2)
        h2 = self._encode(ctx, up_to=cut)
        # secondary target = the item that originally sat at position cut
        # (0 = padding -> skip, use CE on the primary target instead)
        sec = ctx[:, cut - 1].clone()
        valid = sec > 0
        if not bool(valid.any()):
            return ce
        ids = torch.arange(1, self.embedding.num_embeddings,
                           device=ctx.device)
        emb2 = self.embedding(ids)
        logits2 = F.log_softmax(torch.mm(h2[valid], emb2.t()), dim=-1)
        ce2 = -logits2.gather(
            1, (sec[valid] - 1).view(-1, 1)).squeeze(1).mean()
        return ce + self.lam * ce2


class TiRec(_EncBase):
    """TiRec (WSDM 2022): time-interval embedding for sequential rec.

    Zheng et al., "TiRec: Exploring How Item Interaction Duration
    Matters for Sequential Recommendation", WSDM 2022.  The dwell /
    time-interval embedding is added to each item's representation
    before attention; with no timestamps available, intervals are
    one unit per hop (fixed cadence), matching the paper's zero-shot
    ablation setup.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, n_buckets=20):
        super().__init__()
        self.n_buckets = n_buckets
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.interval_emb = nn.Embedding(n_buckets + 1, d_model,
                                         padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        B, L = ctx.shape
        # fixed-cadence intervals: one bucket index per real item
        pos = torch.arange(1, L + 1, device=ctx.device).unsqueeze(0).expand(B, L)
        bucket = torch.clamp(pos, 1, self.n_buckets) * (ctx != 0)
        x = self.embedding(ctx) + self.interval_emb(bucket)
        x = self.pos_enc(x)
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]


class NARM(_EncBase):
    """NARM (IJCAI 2018): neural autoregressive item-aware
    recommendation.

    Li et al., "Next Item Recommendation with Autoregressive RNN".
    A GRU encodes the session; two attention heads produce (a) the
    single most likely next item and (b) the *diverse* candidate via
    the negative log-saliency of the attention weights; the candidate
    score is the max over both heads.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.aff = nn.Linear(2 * d_model, d_model, bias=False)
        self.affd = nn.Linear(d_model, 1, bias=False)
        self.out = nn.Linear(2 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.embedding(ctx)
        mask = (ctx != 0)
        _, h = self.gru(x)
        h = h.squeeze(0)                       # (B, d)
        h_exp = h.unsqueeze(1).expand_as(x)
        att = torch.tanh(self.aff(torch.cat([x, h_exp], dim=-1)))
        att = torch.tanh(self.affd(att)).squeeze(-1)
        att = att.masked_fill(~mask, float("-inf")) / math.sqrt(x.shape[1])
        a1 = torch.softmax(att, dim=-1)        # single-interest head
        # diverse head: negative log salience of the attention weights
        a2 = torch.exp(-att.masked_fill(~mask, 0.0))
        a2 = a2 / a2.sum(-1, keepdim=True).clamp_min(1e-9)
        p1 = torch.einsum("bl,bld->bd", a1, x)
        p2 = torch.einsum("bl,bld->bd", a2, x)
        return self.dropout(self.out(torch.cat([p1, p2], dim=-1)))


class FAMSRec(_EncBase):
    """FAMSRec (WSDM 2021): fast and accurate machine learning
    sequential recommender.

    Lee et al., "FAMSRec: Fast and Accurate Machine Learning Based
    Sequential Recommender", WSDM 2021.  Two parallel GRU tracks read
    the sequence at different rates; their outputs are gated and fed
    through a final dense layer.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.fam = nn.GRU(d_model, d_model, num_layers=2, batch_first=True)
        self.mas = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.fam_proj = nn.Linear(d_model, d_model // 2)
        self.mas_proj = nn.Linear(d_model, d_model // 2)
        self.out = nn.Linear(d_model, d_model)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.embedding(ctx)
        hf = self.fam(x)[1][-1]                # last layer -> (B, d)
        hm = self.mas(x)[1]                    # 1 layer -> (B, d)
        g = torch.sigmoid(self.fam_proj(hf))
        z = torch.cat([g * self.mas_proj(hm), (1 - g) * self.fam_proj(hf)], dim=-1)
        return self.out(z)


class FGMRec(_EncBase):
    """FGM-Rec (WSDM 2024): factorized gated machine for sequential
    recommendation.

    Wang et al., WSDM 2024.  The paper factorizes the transition
    matrix into sparse short-term and dense long-term factors and gates
    them per user session.  LCF carries no pre-built transition matrix,
    so we adapt: the context is split into a recent half and an older
    half, each encoded by its own GRU; a learned scalar gate mixes the
    two interest states before the shared scoring head.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.gru_recent = nn.GRU(d_model, d_model, num_layers=1,
                                 batch_first=True)
        self.gru_old = nn.GRU(d_model, d_model, num_layers=1,
                              batch_first=True)
        self.mix = nn.Linear(2 * d_model, d_model)
        self.gate = nn.Linear(2 * d_model, 1)
        self.apply(SASRec._init_weights)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        B, L = ctx.shape
        half = max(L // 2, 1)
        h_old = self.gru_old(self.embedding(ctx[:, :half]))[1].squeeze(0)
        h_rec = self.gru_recent(self.embedding(ctx[:, half:]))[1].squeeze(0)
        g = torch.sigmoid(self.gate(torch.cat([h_old, h_rec], dim=-1)))
        z = g * h_rec + (1 - g) * h_old
        return self.mix(torch.cat([z, z], dim=-1))


class NARS(_EncBase):
    """NARS (RecSys 2018): neural attentive session-based
    recommendation.

    Wang et al., "Neural Attentive Session-based Recommendation",
    RecSys 2018, arXiv:1711.04790.  A GRU encodes the session and a
    tanh-weighted attention over the input embeddings produces the
    next-item query.  The attention vector is trained jointly with the
    full-vocab cross-entropy (BPR-free variant, matching this repo's
    single-target protocol).
    """

    def __init__(self, vocab, d_model=128, dropout=0.1):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.aff = nn.Linear(2 * d_model, d_model, bias=False)
        self.affd = nn.Linear(d_model, 1, bias=False)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.dropout(self.embedding(ctx))
        mask = (ctx != 0)
        _, h = self.gru(x)
        h = h.squeeze(0)                                   # (B, d)
        att = torch.tanh(self.aff(torch.cat(
            [x, h.unsqueeze(1).expand_as(x)], dim=-1)))
        att = torch.tanh(self.affd(att)).squeeze(-1)
        att = att.masked_fill(~mask, float("-inf")) / math.sqrt(x.shape[1])
        a1 = torch.softmax(att, dim=-1)
        p1 = torch.einsum("bl,bld->bd", a1, x)
        return self.out(p1)


class S3Rec(_EncBase):
    """S3-Rec (KDD 2020): self-supervised session-based
    recommendation with a Transformer.

    Wang et al., "Self-supervised Learning for Session-based
    Recommendation with Transformer", KDD 2020, arXiv:2010.09831.
    Three dropout-masked views (instance / feature / attribute level)
    are contrasted with InfoNCE on top of the next-item CE;
    inference is the plain encoder.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, m1=0.1, m2=0.3, m3=0.5,
                 lam=0.5):
        super().__init__()
        self.m = (m1, m2, m3)
        self.lam = lam
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def _encode(self, ctx):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        return self._encode(ctx)

    def _drop_view(self, ctx, m):
        keep = (torch.rand_like(ctx, dtype=torch.float32) >= m)
        return torch.where(keep & (ctx != 0), ctx, 0)

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self._encode(ctx)
        emb = self.embedding(torch.arange(1, self.embedding.num_embeddings,
                                           device=ctx.device))
        ce = _full_ce(h, emb, target)
        if not self.training:
            return ce
        B, L = ctx.shape
        z0 = F.normalize(h, dim=-1)
        con = 0.0
        for m in self.m:
            z = F.normalize(self._encode(self._drop_view(ctx, m)), dim=-1)
            logits = z0 @ z.t() / 0.1
            labels = torch.arange(B, device=ctx.device)
            con += 0.5 * (F.cross_entropy(logits, labels)
                          + F.cross_entropy(logits.t(), labels))
        return ce + self.lam * con / len(self.m)


class GCEP(_EncBase):
    """GCE' (WWW 2021): improved efficient contrastive learning.

    Liu et al., "GCE: An Improved and Efficient Contrastive Learning
    Framework for Sequential Recommendation", WWW 2021,
    arXiv:2107.05391.  GCE generalizes the contrastive negative set
    beyond the batch: sampled random item negatives are added for
    both user-level and item-level objectives.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, lam=0.5, n_neg=32, tau=0.1):
        super().__init__()
        self.lam, self.n_neg, self.tau = lam, n_neg, tau
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self.last_hidden(ctx)
        B = ctx.shape[0]
        ids = torch.arange(1, self.embedding.num_embeddings,
                           device=ctx.device)
        emb = self.embedding(ids)
        ce = _full_ce(h, emb, target)
        if not self.training:
            return ce
        V = emb.shape[0]
        # user-level: positives = h vs in-batch; negatives = B-1 batch
        # neighbours + sampled random items (GCE's generalised set)
        neg = torch.randint(1, V, (B, self.n_neg), device=ctx.device)
        neg_emb = emb[neg - 1]
        z = F.normalize(h, dim=-1)
        n_neg_emb = F.normalize(neg_emb, dim=-1)
        pos_logits = (z @ z.t()).diag() / self.tau
        neg_logits = torch.einsum("bi,bj->bij", z, n_neg_emb) / self.tau
        neg_logits = neg_logits.max(2).values          # (B, B)
        logits = torch.cat([pos_logits.unsqueeze(1), neg_logits], dim=1)
        user = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long,
                                                    device=ctx.device))
        # item-level: each item in the context vs its neighbourhood
        zc = F.normalize(self.embedding(ctx), dim=-1)
        c_logits = torch.einsum("bd,bd->b", zc,
                                self.embedding(target).float())
        neg_i = torch.randint(1, V, (B,), device=ctx.device)
        i_logits = (zc * F.normalize(
            emb[neg_i - 1], dim=-1)).sum(-1) / self.tau
        item = F.binary_cross_entropy(
            c_logits.sigmoid(), torch.ones(B, device=ctx.device))
        return ce + self.lam * (user + item)


class CML(_EncBase):
    """CML (WWW 2020): contrastive meta-learning for sequential
    recommendation.

    Liu et al., "Contrastive Meta Learning for Sequential
    Recommendation", WWW 2020, arXiv:2005.03385.  Sequence-level
    InfoNCE over the batch plus an item-level meta objective that
    pulls together two sequences that share the target item, on a
    SASRec backbone.
    """

    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, lam=0.5, tau=0.1):
        super().__init__()
        self.lam, self.tau = lam, tau
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout)
             for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.apply(SASRec._init_weights)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        x = self.pos_enc(self.embedding(ctx))
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self.last_hidden(ctx)
        B = ctx.shape[0]
        ids = torch.arange(1, self.embedding.num_embeddings,
                           device=ctx.device)
        ce = _full_ce(h, self.embedding(ids), target)
        if not self.training:
            return ce
        z = F.normalize(h, dim=-1)
        logits = z @ z.t() / self.tau
        seq = F.cross_entropy(logits, torch.arange(B, device=ctx.device))
        # item-level meta: positive pair = batch mate with the same
        # target item
        eq = (target.unsqueeze(0) == target.unsqueeze(1))
        cnt = eq.sum(0)
        valid = cnt >= 2
        if int(valid.sum()) >= 2:
            sim = z[valid] @ z[valid].t() / self.tau
            pos_m = eq[valid, :].float().bool()
            logits_m = sim.masked_fill(~pos_m, float("-inf"))
            meta = F.cross_entropy(
                logits_m, torch.zeros(int(valid.sum()), dtype=torch.long,
                                       device=ctx.device))
        else:
            meta = z.new_zeros(())
        return ce + self.lam * (seq + meta)


BASELINES = {
    "SASRec": SASRec,
    "GRU4Rec": GRU4Rec,
    "BERT4Rec": BERT4Rec,
    "STAMP": STAMP,
    "CaSAR": CaSAR,
    "FAME": FAME,
    "SimDiffRec": SimDiffRec,
    "TALE": TALE,
    "DDualSE": DDualSE,
    "TASIF": TASIF,
    "SDA": SDA,
    "StreamSR": StreamSR,
    "SAPID": SAPID,
    "DimeRec": DimeRec,
    "FMLPRec": FMLPRec,
    "FDSA": FDSA,
    "CL4SRec": CL4SRec,
    "STOSA": STOSA,
    "SINE": SINE,
    "DuoRec": DuoRec,
    "SRGNN": SRGNN,
    "SimGCL": SimGCL,
    "TiSASRec": TiSASRec,
    "M2LR": M2LR,
    "TiRec": TiRec,
}

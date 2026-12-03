




































from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from mlmemory.model import (CausalSelfAttention, PositionalEncoder,
                            TransformerBlock)






def _full_ce(h, emb, target):
    logits = F.log_softmax(torch.mm(h, emb.t()), dim=-1)
    return -logits.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()


class _EncBase(nn.Module):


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






class SASRec(_EncBase):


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
            x = b(x)
        return self.norm(x)[:, -1, :]


class STAMP(_EncBase):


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
        xc = self.conv(x.transpose(1, 2)).transpose(1, 2)
        x = self.norm1(x + xc)
        x = x + self.attn(x, mask=mask)
        return x[:, -1, :]






class FAME(_EncBase):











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
        h = x[:, -1, :]
        hs = h.view(-1, self.n_heads, self.d_k)
        outs = []
        for i in range(self.n_heads):
            q = hs[:, i, :]
            w = torch.softmax(self.routers[i](q), dim=-1)
            z = 0.0
            for e in range(self.n_experts):
                z = z + w[:, e:e + 1] * self.experts[i][e](q)
            outs.append(z)
        z = torch.stack(outs, dim=1)
        lam = torch.softmax(self.gate(h), dim=-1).unsqueeze(-1)
        return self.drop((z * lam).reshape(-1, self.n_heads * self.d_k))


class SimDiffRec(_EncBase):
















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

        self.step_emb = nn.Embedding(n_steps + 1, d_model)
        self.denoiser = nn.Sequential(
            nn.Linear(d_model * 2, ffn_dim), nn.GELU(),
            nn.Linear(ffn_dim, d_model))

        s = 0.008
        tt = torch.arange(n_steps + 1, dtype=torch.float32) / n_steps
        self.register_buffer(
            "abar", torch.cos((tt + s) / (1 + s) * math.pi / 2) ** 2)
        self.apply(SASRec._init_weights)


    def _encode(self, x_emb, mask):
        x = self.pos_enc(x_emb)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        return self._encode(self.embedding(ctx), ctx != 0)[:, -1, :]


    def _semantic_noise(self, ctx):


        c = self.content_features[ctx]
        cn = F.normalize(c, dim=-1)
        sim = torch.matmul(cn, cn.transpose(1, 2))
        L = ctx.size(1)
        eye = torch.eye(L, device=ctx.device).bool().unsqueeze(0)
        sim = sim.masked_fill(eye, -1e4)
        sim = sim.masked_fill((ctx == 0).unsqueeze(1), -1e4)
        k = min(self.k_sem, L - 1)
        idx = sim.topk(k, dim=-1).indices
        nb = torch.gather(ctx.unsqueeze(-1).expand(-1, -1, k), 1, idx)
        return self.embedding(nb).mean(dim=2)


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






        nxt = torch.cat([ctx[:, 1:], target.view(-1, 1)], dim=1)
        conf = (F.normalize(x, dim=-1)
                * F.normalize(self.embedding(nxt), dim=-1)).sum(-1)
        conf = torch.where(valid, conf, torch.full_like(conf, -1.0))
        kpos = max(1, int(round(self.mask_ratio * L)))
        sel = conf.topk(kpos, dim=-1).indices


        eps = self._semantic_noise(ctx)
        t = torch.randint(1, self.n_steps + 1, (B,), device=ctx.device)
        ab = self.abar[t].view(B, 1, 1)
        xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        din = torch.cat([xt, self.step_emb(t).unsqueeze(1).expand(B, L, -1)
                         + self.pos_enc.pe[:, :L]], dim=-1)
        eps_hat = self.denoiser(din)


        idx = sel.unsqueeze(-1).expand(-1, -1, d)
        bsel = torch.gather(eps, 1, idx)
        hsel = torch.gather(eps_hat, 1, idx)
        l_gen = F.mse_loss(hsel, bsel)


        x0_hat = (torch.gather(xt, 1, idx) - (1 - ab).sqrt() * hsel) / ab.sqrt()
        flat = x0_hat.reshape(-1, d)
        rid = []
        for i in range(0, flat.size(0), 256):
            rid.append((flat[i:i + 256] @ emb.t()).argmax(-1) + 1)
        rid = torch.cat(rid).view(B, kpos)


        ctx2 = ctx.clone().scatter(1, sel, rid)
        h2 = self._encode(self.embedding(ctx2), ctx2 != 0)[:, -1, :]


        z1 = F.normalize(h1, dim=-1)
        z2 = F.normalize(h2, dim=-1)
        logits = z1 @ z2.t() / self.tau_c
        with torch.no_grad():
            neg = logits.clone()
            neg.fill_diagonal_(-1e4)
            hard = neg.argmax(1)
        pos_l = logits.diag()
        hard_l = logits.gather(1, hard.view(-1, 1)).squeeze(1)
        l_cont = (-pos_l + torch.logsumexp(
            torch.stack([pos_l, hard_l], dim=1), dim=1)).mean()

        return ce + self.lam_gen * l_gen + self.lam_cont * l_cont



class TALE(_EncBase):





















    def __init__(self, vocab, d_model=128, dropout=0.1, tau_init=1.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)

        self.log_tau = nn.Parameter(torch.tensor(math.log(tau_init)))
        self.apply(SASRec._init_weights)

    def _weights(self, ctx):
        B, L = ctx.shape
        valid = (ctx != 0).float()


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

        h = 0.0
        for attn, se in zip(self.attns, self.se):
            a = self.norm1(x)
            a = se(a, mask)
            h = h + attn(a, mask=mask)
        x = x + h / 2.0
        x = x + self.ffn(self.norm2(x))
        return x


class _ChannelSE(nn.Module):





    def __init__(self, d_model, ratio):
        super().__init__()
        reduced = max(1, d_model // ratio)
        self.fc1 = nn.Linear(d_model, reduced)
        self.fc2 = nn.Linear(reduced, d_model)

    def forward(self, x, mask=None):
        if mask is not None:
            m = mask.float().unsqueeze(-1)
            mean = (x * m).sum(1) / m.sum(1).clamp_min(1.0)
        else:
            mean = x.mean(1)
        s = torch.sigmoid(self.fc2(torch.relu(self.fc1(mean))))
        return x * s.unsqueeze(1)


class TASIF(_EncBase):






















    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, n_spans=2):
        super().__init__()
        self.n_spans = n_spans
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)

        self.span_proj = nn.Linear(d_model, d_model)
        self.span_pos = nn.Embedding(n_spans, d_model)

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
        return torch.cat(spans, dim=1)

    def last_hidden(self, ctx, bank=None, bank_mask=None):
        mask = (ctx != 0)
        x0 = self.embedding(ctx)

        x0 = x0 * torch.sigmoid(self.gate(x0))
        x = self.pos_enc(x0)
        for b in self.blocks:
            x = b(x, mask=mask)
        h = self.norm(x)[:, -1, :]


        spans = self._span_tokens(x, mask).mean(1)
        return h + spans


class SDA(_EncBase):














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


        B, L = ctx.shape
        dev = ctx.device
        real = (ctx != 0)
        n = real.sum(1).clamp(min=3)
        start = L - n
        pos = torch.arange(L, device=dev).unsqueeze(0)
        out = ctx.clone()
        op = torch.rand(1).item()
        if op < self.p_crop:

            d = (torch.rand(B, device=dev) * (n.float() / 2)).long() + 1
            keep = (pos >= (start + d).unsqueeze(1)) | (~real)
            out = torch.where(keep, out, torch.zeros_like(out))
        elif op < self.p_crop + self.p_mask:

            off = (torch.rand(B, device=dev) * (n - 1).float()).long()
            pm = start + off
            out = out.masked_fill(pos == pm.unsqueeze(1), 0)
        elif op < self.p_crop + self.p_mask + self.p_reorder:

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

        cat_ctx = torch.cat([self._res_ctx, ctx], dim=0)
        cat_tgt = torch.cat([self._res_tgt, target], dim=0)
        n_new, n_old = ctx.size(0), self._res_ctx.size(0)
        keep = []
        for i in range(n_new):
            j = int(torch.randint(0, n_old + i + 1, (1,)))
            if j < self.replay_size:
                keep.append((j, n_old + i))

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

        corr = self.beta * raw.std(dim=1, keepdim=True) * self.log_pop[1:].unsqueeze(0)
        s = raw - corr
        topk, idx = s.topk(k)
        return ids[idx], topk


class DimeRec(_EncBase):



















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

        B = h.size(0)
        x = torch.randn_like(h)
        for t in range(self.n_steps, 0, -self.n_gen_steps):
            tt = torch.full((B,), t, dtype=torch.long, device=h.device)
            eps = self._noise_pred(x, h, tt)
            ab = self.abar[t]
            ab_prev = self.abar[max(t - self.n_gen_steps, 0)]
            x0 = (x - (1 - ab).sqrt() * eps) / ab.sqrt().clamp_min(1e-3)

            x0 = x0.clamp(-5.0, 5.0)
            x = ab_prev.sqrt() * x0 + (1 - ab_prev).sqrt() * eps
        return x

    def next_item_loss(self, ctx, bank, bank_mask, target):
        h = self.last_hidden(ctx, bank, bank_mask)
        emb = self.embedding(torch.arange(1, self.embedding.num_embeddings,
                                          device=ctx.device))
        log_ce = F.log_softmax(torch.mm(h, emb.t()), dim=-1)
        ce = -log_ce.gather(1, (target - 1).view(-1, 1)).squeeze(1).mean()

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


    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.w1 = nn.Linear(d_model, d_model)
        self.w2 = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Linear(d_model, 2 * d_model)
        self.ffn2 = nn.Linear(2 * d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.filter = nn.Parameter(
            torch.ones(max_len // 2 + 1, d_model, dtype=torch.cfloat))

    def forward(self, x):
        h = self.norm1(x)
        h = torch.sigmoid(self.w1(h)) * self.w2(h)
        f = torch.fft.rfft(h.float(), dim=1, norm="ortho")
        f = f * self.filter[: f.shape[1]]
        h = torch.fft.irfft(f, n=x.shape[1], dim=1,
                            norm="ortho").to(x.dtype)
        x = x + self.drop(h)
        h = self.norm2(x)
        return x + self.drop(self.ffn2(F.gelu(self.ffn1(h))))


class FMLPRec(_EncBase):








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

        w = self.assign(x)
        if self.top_k < self.n_concepts:
            thr = w.topk(self.top_k, dim=-1).values[..., -1:]
            w = w.masked_fill(w < thr, float("-inf"))
        w = torch.softmax(w, dim=-1) * mask.unsqueeze(-1).float()
        w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
        return torch.einsum("bkl,bld->bkd", w.transpose(1, 2), x)

    def _scores(self, ctx):
        z = self._interests(ctx)
        ids = torch.arange(1, self.embedding.num_embeddings,
                           device=ctx.device)
        emb = self.embedding(ids)
        s = torch.mm(z[:, 0], emb.t())
        for k in range(1, z.shape[1]):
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

        all_z = torch.cat([self.queue, z1.detach()], dim=0)
        all_y = torch.cat([self.queue_y, target])
        sim = z1 @ all_z.t() / self.tau
        pos = (all_y.unsqueeze(0) == target.unsqueeze(1))
        rows = torch.arange(b, device=ctx.device)
        self_idx = rows + self.queue.shape[0]
        pos[rows, self_idx] = False
        valid = pos.any(1)
        if int(valid.sum()) > 0:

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
        node = self.embedding(ctx)
        d = torch.arange(L, device=ctx.device)
        diff = d.unsqueeze(1) - d.unsqueeze(0)
        adj = ((diff.abs() >= 1) & (diff.abs() <= self.k)).float()
        adj = adj / adj.sum(1, keepdim=True).clamp_min(1.0)
        adj = adj.unsqueeze(0).expand(ctx.shape[0], L, L)
        xg = node + self.gcn(torch.bmm(adj, node))
        x = x + self.proj(xg)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]


class SimGCL(_EncBase):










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











    def __init__(self, vocab, d_model=128, n_heads=2, n_layers=2,
                 ffn_dim=256, dropout=0.1, max_interval=10):
        super().__init__()
        self.embedding = nn.Embedding(vocab, d_model, padding_idx=0)
        self.pos_enc = PositionalEncoder(d_model, dropout=dropout)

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


        B, L = ctx.shape
        cut = max(L // 2, 2)
        h2 = self._encode(ctx, up_to=cut)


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

        pos = torch.arange(1, L + 1, device=ctx.device).unsqueeze(0).expand(B, L)
        bucket = torch.clamp(pos, 1, self.n_buckets) * (ctx != 0)
        x = self.embedding(ctx) + self.interval_emb(bucket)
        x = self.pos_enc(x)
        mask = (ctx != 0)
        for b in self.blocks:
            x = b(x, mask=mask)
        return self.norm(x)[:, -1, :]


class NARM(_EncBase):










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
        h = h.squeeze(0)
        h_exp = h.unsqueeze(1).expand_as(x)
        att = torch.tanh(self.aff(torch.cat([x, h_exp], dim=-1)))
        att = torch.tanh(self.affd(att)).squeeze(-1)
        att = att.masked_fill(~mask, float("-inf")) / math.sqrt(x.shape[1])
        a1 = torch.softmax(att, dim=-1)

        a2 = torch.exp(-att.masked_fill(~mask, 0.0))
        a2 = a2 / a2.sum(-1, keepdim=True).clamp_min(1e-9)
        p1 = torch.einsum("bl,bld->bd", a1, x)
        p2 = torch.einsum("bl,bld->bd", a2, x)
        return self.dropout(self.out(torch.cat([p1, p2], dim=-1)))


class FAMSRec(_EncBase):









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
        hf = self.fam(x)[1][-1]
        hm = self.mas(x)[1]
        g = torch.sigmoid(self.fam_proj(hf))
        z = torch.cat([g * self.mas_proj(hm), (1 - g) * self.fam_proj(hf)], dim=-1)
        return self.out(z)


class FGMRec(_EncBase):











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
        h = h.squeeze(0)
        att = torch.tanh(self.aff(torch.cat(
            [x, h.unsqueeze(1).expand_as(x)], dim=-1)))
        att = torch.tanh(self.affd(att)).squeeze(-1)
        att = att.masked_fill(~mask, float("-inf")) / math.sqrt(x.shape[1])
        a1 = torch.softmax(att, dim=-1)
        p1 = torch.einsum("bl,bld->bd", a1, x)
        return self.out(p1)


class S3Rec(_EncBase):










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


        neg = torch.randint(1, V, (B, self.n_neg), device=ctx.device)
        neg_emb = emb[neg - 1]
        z = F.normalize(h, dim=-1)
        n_neg_emb = F.normalize(neg_emb, dim=-1)
        pos_logits = (z @ z.t()).diag() / self.tau
        neg_logits = torch.einsum("bi,bj->bij", z, n_neg_emb) / self.tau
        neg_logits = neg_logits.max(2).values
        logits = torch.cat([pos_logits.unsqueeze(1), neg_logits], dim=1)
        user = F.cross_entropy(logits, torch.zeros(B, dtype=torch.long,
                                                    device=ctx.device))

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

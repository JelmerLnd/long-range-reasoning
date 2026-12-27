"""Block-token language model.

One ordinary decoder-only transformer runs over an *interleaved* sequence:
after every `block_size` (B) normal tokens we insert `summary_tokens_per_block`
"block tokens". Every position carries two pieces of metadata:

    t        the normal-token position it belongs to. For a block token this is
             the position of the last token of its block.
    is_block whether it is a block token.

The attention rule is written purely in terms of that metadata, which is what
makes chunked processing, caching and generation exact:

    normal query at t sees   normal keys with  t - window < t_k <= t
                             block keys  with  t_k <  t   (completed blocks only)
    block  query at t sees   normal keys with  t - window < t_k <= t  (its own block + more)
                             block keys  with  t_k <= t   (earlier blocks + its siblings)

`block_lookback` optionally limits how many earlier blocks are visible.
Baselines: attention="sliding" (no block tokens) and attention="full".

Looping: layers [loop_start, loop_end) are repeated n_loops times. Every
repetition is a separate "virtual layer" with its own K/V cache entries, so the
block tokens re-compress their raw tokens on every loop.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

try:  # FlexAttention (block-sparse). Available in torch >= 2.5.
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    _HAS_FLEX = True
except Exception:  # pragma: no cover
    _HAS_FLEX = False

_compiled_flex = None
try:  # chunked training / generation see a few different shapes
    import torch._dynamo

    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
except Exception:  # pragma: no cover
    pass


def _flex(q, k, v, block_mask, enable_gqa):
    global _compiled_flex
    if _compiled_flex is None:
        _compiled_flex = torch.compile(flex_attention, dynamic=False)
    return _compiled_flex(q, k, v, block_mask=block_mask, enable_gqa=enable_gqa)


# --------------------------------------------------------------------------------------
# Layout + metadata
# --------------------------------------------------------------------------------------


@dataclass
class Layout:
    """Where normal and block tokens sit in the interleaved sequence of one forward call."""

    t: torch.Tensor          # [L] long, normal position of every slot
    is_block: torch.Tensor   # [L] bool
    slot: torch.Tensor       # [L] long, summary index for block tokens, offset-in-block for normal
    normal_pos: torch.Tensor  # [T] long, index in the interleaved sequence of each normal token
    block_pos: torch.Tensor   # [nb] long, index in the interleaved sequence of each block token
    block_src: torch.Tensor   # [nb] long, local index (0..T-1) of the last normal token of the block


def make_layout(T: int, start: int, cfg: ModelConfig, device) -> Layout:
    B = cfg.block_size
    S = cfg.summary_tokens_per_block if cfg.uses_blocks else 0
    p = torch.arange(start, start + T, dtype=torch.long)
    is_end = ((p + 1) % B == 0) if S else torch.zeros(T, dtype=torch.bool)
    before = torch.cumsum(is_end.long(), 0) - is_end.long()       # completed blocks before token i
    normal_pos = torch.arange(T) + S * before
    L = T + S * int(is_end.sum())
    t = torch.empty(L, dtype=torch.long)
    isb = torch.zeros(L, dtype=torch.bool)
    slot = torch.empty(L, dtype=torch.long)
    t[normal_pos] = p
    slot[normal_pos] = (p % B) if cfg.uses_blocks else 0
    ends = torch.nonzero(is_end).flatten()
    if S and ends.numel():
        block_pos = (normal_pos[ends][:, None] + 1 + torch.arange(S)[None, :]).flatten()
        block_src = ends.repeat_interleave(S)
        t[block_pos] = p[block_src]
        isb[block_pos] = True
        slot[block_pos] = torch.arange(S).repeat(ends.numel())
    else:
        block_pos = torch.zeros(0, dtype=torch.long)
        block_src = torch.zeros(0, dtype=torch.long)
    to = lambda x: x.to(device, non_blocking=True)
    return Layout(to(t), to(isb), to(slot), to(normal_pos), to(block_pos), to(block_src))


def attention_allowed(q_t, q_b, k_t, k_b, cfg: ModelConfig, ablate: Optional[str] = None):
    """Boolean rule shared by the dense mask, the flex mask_mod and the tests.

    Works on broadcastable tensors (q_* as column, k_* as row).
    ablate (evaluation only): "all" hides every block token from normal tokens,
    "far" hides block tokens that are a window or more behind the normal query."""
    if cfg.attention == "full":
        return (~k_b) & (k_t <= q_t)
    normal_ok = (~k_b) & (k_t <= q_t) & (q_t - k_t < cfg.window)
    if cfg.attention == "sliding":
        return normal_ok
    if cfg.last_token_sees_own_block:
        # a block token carries the t of its block's last token, so k_t <= q_t lets that last
        # token see its own block token too (and nothing later: later block tokens have larger t)
        blk_ok = k_b & (k_t <= q_t)
    else:
        blk_ok = k_b & torch.where(q_b, k_t <= q_t, k_t < q_t)
    if cfg.block_lookback is not None:
        B = cfg.block_size
        blk_ok = blk_ok & (q_t // B - k_t // B <= cfg.block_lookback)
    if ablate == "all":
        blk_ok = blk_ok & q_b
    elif ablate == "far":
        blk_ok = blk_ok & (q_b | (q_t - k_t < cfg.window))
    return normal_ok | blk_ok


# --------------------------------------------------------------------------------------
# "split" attention: sliding-window chunks + block tokens, one fused SDPA call
# --------------------------------------------------------------------------------------
#
# The interleaved sequence is cut into chunks of C normal positions (C = window rounded up to a
# multiple of block_size), each with the block tokens that close its blocks. Every key a query may
# see is either a normal key in its own or the previous chunk (the window), or a block token. So
# each chunk attends to [previous chunk's normal keys, own normal keys, all block keys]: about
# 2*C + T/B keys instead of all T + T/B. The mask inside comes from attention_allowed, so the
# output equals the dense path exactly. PyTorch runs it with its fused memory-efficient kernel.


@dataclass
class SplitPlan:
    n_chunks: int
    chunk_slots: int           # query slots per chunk (normal + block)
    normal_pos: torch.Tensor   # [T]
    block_pos: torch.Tensor    # [nb]
    C: int                     # normal tokens per chunk
    mask: torch.Tensor         # [n_chunks, 1, chunk_slots, 2C + nb] bool


def split_plan(lay: Layout, cfg: ModelConfig, ablate=None) -> Optional[SplitPlan]:
    """None when the shapes don't allow it (caller falls back to another backend)."""
    if cfg.attention == "full":
        return None
    T, B = lay.normal_pos.numel(), cfg.block_size
    C = -(-cfg.window // B) * B
    if T % C or T // C < 2 or int(lay.t[0]) != 0:
        return None
    nC = T // C
    L = lay.t.numel()
    if L % nC:
        return None
    Cq = L // nC
    dev = lay.t.device
    qt = lay.t.view(nC, Cq)
    qb = lay.is_block.view(nC, Cq)
    if not bool((qt // C == torch.arange(nC, device=dev)[:, None]).all()):
        return None
    tn = lay.t[lay.normal_pos].view(nC, C)
    prev = torch.cat([torch.full_like(tn[:1], -(10 ** 9)), tn[:-1]], 0)  # chunk 0 has no previous chunk
    tb = lay.t[lay.block_pos]
    kt = torch.cat([prev, tn, tb[None].expand(nC, -1)], 1)
    kb = torch.cat([torch.zeros(nC, 2 * C, dtype=torch.bool, device=dev),
                    torch.ones(nC, tb.numel(), dtype=torch.bool, device=dev)], 1)
    mask = attention_allowed(qt[:, :, None], qb[:, :, None], kt[:, None, :], kb[:, None, :], cfg, ablate)
    return SplitPlan(nC, Cq, lay.normal_pos, lay.block_pos, C, mask[:, None])


def _split_attention(q, k, v, sp: SplitPlan, dropout_p: float):
    Bsz, H, L, D = q.shape
    Hkv = k.shape[1]
    nC, Cq, C = sp.n_chunks, sp.chunk_slots, sp.C

    def keys(x):
        xn = x[:, :, sp.normal_pos].view(Bsz, Hkv, nC, C, D)
        prev = torch.cat([torch.zeros_like(xn[:, :, :1]), xn[:, :, :-1]], 2)
        xb = x[:, :, sp.block_pos][:, :, None].expand(-1, -1, nC, -1, -1)
        x = torch.cat([prev, xn, xb], 3)                                  # [Bsz,Hkv,nC,Kc,D]
        if Hkv != H:
            x = x.repeat_interleave(H // Hkv, 1)
        return x.transpose(1, 2).reshape(Bsz * nC, H, -1, D)

    qc = q.view(Bsz, H, nC, Cq, D).transpose(1, 2).reshape(Bsz * nC, H, Cq, D)
    mask = sp.mask.repeat(Bsz, 1, 1, 1) if Bsz > 1 else sp.mask
    y = F.scaled_dot_product_attention(qc, keys(k), keys(v), attn_mask=mask, dropout_p=dropout_p)
    return y.view(Bsz, nC, H, Cq, D).transpose(1, 2).reshape(Bsz, H, L, D)


# --------------------------------------------------------------------------------------
# Cache (used for chunked training and for generation)
# --------------------------------------------------------------------------------------


@dataclass
class Cache:
    t: torch.Tensor                 # [Lc] metadata of cached keys (shared by all virtual layers)
    is_block: torch.Tensor          # [Lc]
    kv: dict = field(default_factory=dict)  # virtual-layer name -> (k, v) each [Bsz, Hkv, Lc, D]
    next_pos: int = 0               # absolute position of the next normal token
    tail_tokens: Optional[torch.Tensor] = None  # [Bsz, <B] tokens of the current unfinished block

    def detach(self) -> "Cache":
        return Cache(
            self.t, self.is_block,
            {n: (k.detach(), v.detach()) for n, (k, v) in self.kv.items()},
            self.next_pos, self.tail_tokens,
        )


def empty_cache(device) -> Cache:
    z = torch.zeros(0, dtype=torch.long, device=device)
    return Cache(z, z.bool(), {}, 0, None)


# --------------------------------------------------------------------------------------
# Modules
# --------------------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)


def make_norm(cfg: ModelConfig, d=None):
    d = d or cfg.d_model
    return RMSNorm(d) if cfg.norm == "rmsnorm" else nn.LayerNorm(d, bias=cfg.bias)


def rope_cos_sin(pos: torch.Tensor, head_dim: int, base: float):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=pos.device, dtype=torch.float32) / head_dim))
    ang = pos.float()[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):  # x [Bsz, H, L, D]
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos[None, None].to(x.dtype), sin[None, None].to(x.dtype)
    out = torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
    return out.flatten(-2)


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, h = cfg.d_model, cfg.hidden
        self.swiglu = cfg.mlp_type == "swiglu"
        self.up = nn.Linear(d, 2 * h if self.swiglu else h, bias=cfg.bias)
        self.down = nn.Linear(h, d, bias=cfg.bias)
        self.down.is_residual_out = True

    def forward(self, x):
        h = self.up(x)
        if self.swiglu:
            a, b = h.chunk(2, dim=-1)
            h = F.silu(a) * b
        else:
            h = F.gelu(h)
        return self.down(h)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.h, self.hkv, self.dh = cfg.n_heads, cfg.kv_heads, cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, (self.h + 2 * self.hkv) * self.dh, bias=cfg.bias)
        self.out = nn.Linear(self.h * self.dh, cfg.d_model, bias=cfg.bias)
        self.out.is_residual_out = True
        if cfg.qk_norm:
            self.qn, self.kn = RMSNorm(self.dh), RMSNorm(self.dh)
        self.drop = cfg.dropout

    def forward(self, x, ctx: "Ctx", name: str):
        Bsz, L, _ = x.shape
        q, k, v = self.qkv(x).split([self.h * self.dh, self.hkv * self.dh, self.hkv * self.dh], dim=-1)
        q = q.view(Bsz, L, self.h, self.dh).transpose(1, 2)
        k = k.view(Bsz, L, self.hkv, self.dh).transpose(1, 2)
        v = v.view(Bsz, L, self.hkv, self.dh).transpose(1, 2)
        if self.cfg.qk_norm:
            q, k = self.qn(q), self.kn(k)
        if ctx.rope is not None:
            cos, sin = ctx.rope
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if ctx.cache is not None:
            pk, pv = ctx.cache.kv.get(name, (k[:, :, :0], v[:, :, :0]))
            k, v = torch.cat([pk, k], 2), torch.cat([pv, v], 2)
            ctx.new_kv[name] = (k[:, :, ctx.keep], v[:, :, ctx.keep])

        if ctx.swap_blocks and Bsz > 1:
            # evaluation: block tokens carry another sequence's summaries (does content matter?)
            kbm = ctx.key_is_block[None, None, :, None]
            k = torch.where(kbm, k.roll(1, 0), k)
            v = torch.where(kbm, v.roll(1, 0), v)
        gqa = self.hkv != self.h
        if ctx.probe is not None and ctx.dense_mask is not None:
            self._probe(q, k, ctx, name)
        if ctx.split is not None:
            y = _split_attention(q, k, v, ctx.split, self.drop if self.training else 0.0)
        elif ctx.block_mask is not None:
            if ctx.key_perm is not None:
                k, v = k[:, :, ctx.key_perm], v[:, :, ctx.key_perm]
            y = _flex(q, k, v, ctx.block_mask, gqa)
        else:
            y = F.scaled_dot_product_attention(
                q, k, v, attn_mask=ctx.dense_mask,
                dropout_p=self.drop if self.training else 0.0, enable_gqa=gqa,
            )
        y = y.transpose(1, 2).reshape(Bsz, L, self.h * self.dh)
        return self.out(y)

    def forward_blocks(self, xb, ctx: "Ctx", name: str):
        """Block-only layer: block tokens attend to themselves and all earlier block tokens."""
        Bsz, nb, _ = xb.shape
        bo = ctx.block_only
        q, k, v = self.qkv(xb).split([self.h * self.dh, self.hkv * self.dh, self.hkv * self.dh], dim=-1)
        q = q.view(Bsz, nb, self.h, self.dh).transpose(1, 2)
        k = k.view(Bsz, nb, self.hkv, self.dh).transpose(1, 2)
        v = v.view(Bsz, nb, self.hkv, self.dh).transpose(1, 2)
        if self.cfg.qk_norm:
            q, k = self.qn(q), self.kn(k)
        if bo.rope is not None:
            cos, sin = bo.rope
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if ctx.cache is not None:  # this layer's cache holds block keys only
            pk, pv = ctx.cache.kv.get(name, (k[:, :, :0], v[:, :, :0]))
            k, v = torch.cat([pk, k], 2), torch.cat([pv, v], 2)
            ctx.new_kv[name] = (k[:, :, bo.keep], v[:, :, bo.keep])
        if nb == 0:
            return None
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=bo.mask,
                                           dropout_p=self.drop if self.training else 0.0,
                                           enable_gqa=self.hkv != self.h)
        return self.out(y.transpose(1, 2).reshape(Bsz, nb, self.h * self.dh))

    @torch.no_grad()
    def _probe(self, q, k, ctx: "Ctx", name: str):
        """Share of normal tokens' attention that lands on block tokens (all / far ones)."""
        q, k = q[:1].float(), k[:1].float()
        if self.hkv != self.h:
            k = k.repeat_interleave(self.h // self.hkv, 1)
        lay = ctx.layout
        qn = lay.normal_pos
        att = (q[:, :, qn] @ k.transpose(-1, -2)) * self.dh ** -0.5
        att = att.masked_fill(~ctx.dense_mask[qn], float("-inf")).softmax(-1)  # [1,H,T,Lk]
        kb, kt = ctx.key_is_block, ctx.key_t
        far = kb[None, :] & (lay.t[qn][:, None] - kt[None, :] >= self.cfg.window)
        blk = (att * kb).sum(-1).mean().item()
        far_s = (att * far).sum(-1).mean().item()
        ctx.probe[name] = (blk, far_s)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, block_only: bool = False):
        super().__init__()
        self.block_only = block_only
        self.n1, self.n2 = make_norm(cfg), make_norm(cfg)
        self.attn = Attention(cfg)
        self.mlp = MLP(cfg)
        sep = cfg.separate_block_mlp and cfg.uses_blocks and not block_only
        self.block_mlp = MLP(cfg) if sep else None
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, ctx: "Ctx", name: str):
        if self.block_only:
            # only block tokens pass through this layer; normal tokens are left unchanged
            bpos = ctx.layout.block_pos
            xb = x[:, bpos]
            a = self.attn.forward_blocks(self.n1(xb), ctx, name)
            if a is None:
                return x
            xb = xb + self.drop(a)
            xb = xb + self.drop(self.mlp(self.n2(xb)))
            return x.index_copy(1, bpos, xb.to(x.dtype))
        x = x + self.drop(self.attn(self.n1(x), ctx, name))
        h = self.n2(x)
        if self.block_mlp is None or ctx.layout.block_pos.numel() == 0:
            m = self.mlp(h)
        else:
            npos, bpos = ctx.layout.normal_pos, ctx.layout.block_pos
            mn, mb = self.mlp(h[:, npos]), self.block_mlp(h[:, bpos])
            # under autocast the MLP outputs are bf16 while h is fp32: allocate in the output dtype
            m = h.new_empty(h.shape, dtype=mn.dtype)
            m[:, npos] = mn
            m[:, bpos] = mb.to(mn.dtype)
        return x + self.drop(m)


@dataclass
class BlockOnlyPlan:
    mask: torch.Tensor             # [nb, nb_keys] bool: block query may see block key
    rope: Optional[tuple]          # cos/sin at the block tokens' positions
    keep: Optional[torch.Tensor]   # which block keys the cache keeps (chunked runs / generation)


@dataclass
class Ctx:
    layout: Layout
    rope: Optional[tuple]
    dense_mask: Optional[torch.Tensor]
    block_mask: object
    cache: Optional[Cache]
    keep: Optional[torch.Tensor]
    new_kv: dict
    key_is_block: Optional[torch.Tensor] = None  # [Lk] bool, for the "swap" ablation and the probe
    key_t: Optional[torch.Tensor] = None
    swap_blocks: bool = False
    probe: Optional[dict] = None
    split: Optional["SplitPlan"] = None      # attn_backend="split"
    key_perm: Optional[torch.Tensor] = None  # attn_backend="flex_sorted": key order (normal keys, then block keys)
    block_only: Optional["BlockOnlyPlan"] = None  # for block-only (B) layers


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------


class BlockTokenLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        errs = cfg.validate()
        if errs:
            raise ValueError("; ".join(errs))
        self.cfg = cfg
        d = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab_size, d)
        if cfg.uses_blocks:
            # learned block-token vectors (one per summary slot); doubles as the token-type signal
            self.block_emb = nn.Parameter(torch.randn(cfg.summary_tokens_per_block, d) * cfg.init_std)
            if cfg.within_block_pos_emb:
                self.offset_emb = nn.Embedding(cfg.block_size, d)
        if cfg.pos_encoding == "learned":
            self.pos_emb = nn.Embedding(cfg.max_positions, d)
        self.layers = nn.ModuleList([Block(cfg, block_only=(t == "B")) for t in cfg.layer_types])
        if cfg.is_looped:
            if cfg.loop_embedding:
                self.loop_emb = nn.Parameter(torch.zeros(cfg.n_loops, d))
            if cfg.loop_input_injection == "gate":
                self.inject_gate = nn.Parameter(torch.full((d,), -2.0))
        self.norm = make_norm(cfg)
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(d, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.tok_emb.weight
        self.apply(self._init)
        self._plans = OrderedDict()  # cached layouts / masks, see _plan()
        # evaluation-only switches (see btm.evaluate.block_usage): None | "all" | "far" | "swap"
        self.ablate: Optional[str] = None
        self.probe: Optional[dict] = None  # set to {} to record attention share on block tokens

    def _init(self, m):
        std = self.cfg.init_std
        if isinstance(m, nn.Linear):
            if getattr(m, "is_residual_out", False):
                std = std / math.sqrt(2 * self.cfg.n_layers)
            nn.init.normal_(m.weight, 0.0, std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, std)

    # ---- helpers ----------------------------------------------------------------------

    def num_params(self, non_embedding=False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
            if not self.cfg.tie_embeddings:
                n -= self.head.weight.numel()
        return n

    def virtual_layers(self, n_loops: Optional[int] = None):
        """List of (layer_index, loop_iteration) in execution order."""
        c = self.cfg
        if not c.is_looped:
            return [(i, 0) for i in range(c.n_layers)]
        n = n_loops or c.n_loops
        seq = [(i, 0) for i in range(c.loop_start)]
        for it in range(n):
            seq += [(i, it) for i in range(c.loop_start, c.loop_end)]
        seq += [(i, 0) for i in range(c.loop_end, c.n_layers)]
        return seq

    def _embed(self, idx, lay: Layout, cache: Optional[Cache], start: int):
        c = self.cfg
        Bsz, T = idx.shape
        L = lay.t.numel()
        tok = self.tok_emb(idx)
        x = tok.new_zeros(Bsz, L, c.d_model)
        x[:, lay.normal_pos] = tok
        if c.uses_blocks and lay.block_pos.numel():
            bx = self.block_emb[lay.slot[lay.block_pos]].unsqueeze(0).expand(Bsz, -1, -1)
            if c.block_init == "mean":
                tail = cache.tail_tokens if (cache is not None and cache.tail_tokens is not None) else idx[:, :0]
                allt = torch.cat([tail, idx], 1)
                off = tail.shape[1]
                e = self.tok_emb(allt)
                cs = torch.cat([e.new_zeros(Bsz, 1, c.d_model), e.cumsum(1)], 1)
                end = lay.block_src + off + 1
                beg = (end - c.block_size).clamp(min=0)
                bx = bx + (cs[:, end] - cs[:, beg]) / c.block_size
            x[:, lay.block_pos] = bx
        if c.uses_blocks and c.within_block_pos_emb:
            x[:, lay.normal_pos] = x[:, lay.normal_pos] + self.offset_emb(lay.slot[lay.normal_pos])
        if c.pos_encoding == "learned":
            if int(lay.t.max()) >= c.max_positions:
                raise ValueError("position exceeds max_positions; use pos_encoding='rope'")
            x = x + self.pos_emb(lay.t)[None]
        return self.drop(x)

    def _masks(self, lay: Layout, cache: Optional[Cache], device, ablate=None):
        """Returns (dense_mask, flex_block_mask, key_t, key_is_block, split_plan, key_perm)."""
        c = self.cfg
        if cache is not None:
            kt = torch.cat([cache.t, lay.t])
            kb = torch.cat([cache.is_block, lay.is_block])
        else:
            kt, kb = lay.t, lay.is_block
        backend = c.attn_backend
        if backend == "auto":
            backend = "flex" if (_HAS_FLEX and device.type == "cuda") else "dense"
        if backend == "split":
            sp = split_plan(lay, c, ablate) if cache is None else None
            if sp is not None:
                return None, None, kt, kb, sp, None
            backend = "flex" if (_HAS_FLEX and device.type == "cuda") else "dense"
        if backend in ("flex", "flex_sorted"):
            qt, qb = lay.t, lay.is_block
            perm = None
            if backend == "flex_sorted" and cache is None and lay.block_pos.numel():
                # block tokens are spread through the sequence, so with the interleaved order every
                # 128x128 tile holds some visible key and flex can skip almost nothing. Putting the
                # block keys at the end leaves the window band plus a narrow strip of block keys.
                perm = torch.cat([lay.normal_pos, lay.block_pos])
            mkt, mkb = (kt[perm], kb[perm]) if perm is not None else (kt, kb)
            cfg = c

            def mask_mod(b, h, qi, ki):
                return attention_allowed(qt[qi], qb[qi], mkt[ki], mkb[ki], cfg, ablate)

            bm = create_block_mask(mask_mod, None, None, qt.numel(), kt.numel(), device=device, _compile=True)
            return None, bm, kt, kb, None, perm
        dense = attention_allowed(lay.t[:, None], lay.is_block[:, None], kt[None, :], kb[None, :], c, ablate)
        return dense, None, kt, kb, None, None

    def _keep(self, kt, kb, next_pos):
        """Which keys a cache must retain for all future queries (pos >= next_pos)."""
        c = self.cfg
        if c.attention == "full":
            return ~kb
        keep = (~kb) & (kt > next_pos - 1 - c.window)
        if c.attention == "block":
            blk = kb
            if c.block_lookback is not None:
                blk = blk & (kt // c.block_size >= next_pos // c.block_size - c.block_lookback)
            keep = keep | blk
        return keep

    def _plan(self, T, start, cache, device, ablate=None, force_dense=False):
        """Layout, RoPE tables, attention mask and cache-keep index for one forward call.

        These depend only on (T, start, whether a cache is used), so they are computed once and
        reused: rebuilding them every micro-step costs CPU time while the GPU waits."""
        key = (T, start, cache is not None, cache.t.numel() if cache is not None else 0, str(device),
               self.cfg.attn_backend, ablate, force_dense)
        hit = self._plans.get(key)
        if hit is not None:
            self._plans.move_to_end(key)
            return hit
        c = self.cfg
        lay = make_layout(T, start, c, device)
        rope = None
        if c.pos_encoding == "rope":
            # block tokens sit "between" their last token and the next one
            pos = lay.t.float() + lay.is_block.float() * 0.5
            rope = rope_cos_sin(pos, c.head_dim, c.rope_base)
        if force_dense:
            saved, c.attn_backend = c.attn_backend, "dense"
            try:
                dense, bm, kt, kb, sp, perm = self._masks(lay, cache, device, ablate)
            finally:
                c.attn_backend = saved
        else:
            dense, bm, kt, kb, sp, perm = self._masks(lay, cache, device, ablate)
        keep = self._keep(kt, kb, start + T) if cache is not None else None
        bo = None
        if "B" in c.layer_types:
            qt_b, kt_b = lay.t[lay.block_pos], kt[kb]
            bmask = kt_b[None, :] <= qt_b[:, None]
            if c.block_lookback is not None:
                bmask &= (qt_b[:, None] // c.block_size - kt_b[None, :] // c.block_size) <= c.block_lookback
            brope = (rope[0][lay.block_pos], rope[1][lay.block_pos]) if rope is not None else None
            bo = BlockOnlyPlan(bmask, brope, keep[kb] if keep is not None else None)
        plan = (lay, rope, dense, bm, kt, kb, keep, sp, perm, bo)
        self._plans[key] = plan
        while len(self._plans) > 64:
            self._plans.popitem(last=False)
        return plan

    # ---- forward ------------------------------------------------------------------------

    def forward(self, idx, targets=None, cache: Optional[Cache] = None, n_loops: Optional[int] = None,
                use_cache: bool = False):
        """idx: [Bsz, T] token ids.

        targets: [Bsz, T] next-token targets (or None).
        cache:   a Cache from the previous chunk (or None). If use_cache is set and
                 cache is None an empty one is started.
        Returns dict(logits [Bsz,T,V], loss, aux_loss, cache).
        """
        c = self.cfg
        device = idx.device
        if use_cache and cache is None:
            cache = empty_cache(device)
        start = cache.next_pos if cache is not None else 0
        Bsz, T = idx.shape
        mask_ablate = self.ablate if self.ablate in ("all", "far") else None
        lay, rope, dense, bm, kt, kb, keep, sp, perm, bo = self._plan(T, start, cache, device, mask_ablate,
                                                                      force_dense=self.probe is not None)

        x = self._embed(idx, lay, cache, start)
        ctx = Ctx(lay, rope, dense, bm, cache, keep, {}, kb, kt, self.ablate == "swap", self.probe, sp, perm, bo)

        vl = self.virtual_layers(n_loops)
        n_it = max(it for _, it in vl) + 1 if c.is_looped else 1
        no_grad_before = None
        if c.is_looped and c.loop_backprop_last is not None and self.training:
            no_grad_before = n_it - c.loop_backprop_last
        e_inject = None
        prev_it = -1
        for li, it in vl:
            in_loop = c.is_looped and c.loop_start <= li < c.loop_end
            if in_loop and li == c.loop_start:
                if it == 0:
                    e_inject = x
                elif c.loop_input_injection == "add":
                    x = x + e_inject
                elif c.loop_input_injection == "gate":
                    x = x + torch.sigmoid(self.inject_gate) * e_inject
                if c.loop_embedding:
                    x = x + self.loop_emb[min(it, c.n_loops - 1)]
            name = f"L{li}" + (f"i{it}" if in_loop else "")
            if no_grad_before is not None and in_loop and it < no_grad_before:
                with torch.no_grad():
                    x = self.layers[li](x, ctx, name)
                x = x.detach()
            else:
                x = self.layers[li](x, ctx, name)
        x = self.norm(x)

        out = {"logits": self.head(x[:, lay.normal_pos]), "loss": None, "aux_loss": None, "cache": None}
        if targets is not None:
            out["loss"] = F.cross_entropy(out["logits"].float().flatten(0, 1), targets.flatten(), ignore_index=-100)
            if c.uses_blocks and c.block_aux_loss_weight > 0 and lay.block_pos.numel():
                bl = self.head(x[:, lay.block_pos]).float()
                bt = targets[:, lay.block_src]
                out["aux_loss"] = F.cross_entropy(bl.flatten(0, 1), bt.flatten(), ignore_index=-100)
                out["loss"] = out["loss"] + c.block_aux_loss_weight * out["aux_loss"]

        if cache is not None:
            nxt = start + T
            tail = None
            if c.uses_blocks and c.block_init == "mean":
                prev_tail = cache.tail_tokens if cache.tail_tokens is not None else idx[:, :0]
                allt = torch.cat([prev_tail, idx], 1)
                n_tail = nxt % c.block_size
                tail = allt[:, allt.shape[1] - n_tail:] if n_tail else allt[:, :0]
            out["cache"] = Cache(kt[keep], kb[keep], ctx.new_kv, nxt, tail)
        return out

    # ---- generation -----------------------------------------------------------------------

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k: Optional[int] = None,
                 prefill_chunk: int = 2048, n_loops: Optional[int] = None):
        cache = None
        for i in range(0, idx.shape[1], prefill_chunk):
            out = self(idx[:, i:i + prefill_chunk], cache=cache, use_cache=True, n_loops=n_loops)
            cache = out["cache"]
        logits = out["logits"][:, -1]
        toks = [idx]
        for _ in range(max_new_tokens):
            if temperature == 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                lg = logits / temperature
                if top_k:
                    v, _ = lg.topk(top_k)
                    lg[lg < v[:, -1:]] = -float("inf")
                nxt = torch.multinomial(lg.softmax(-1), 1)
            toks.append(nxt)
            out = self(nxt, cache=cache, n_loops=n_loops)
            cache, logits = out["cache"], out["logits"][:, -1]
        return torch.cat(toks, 1)

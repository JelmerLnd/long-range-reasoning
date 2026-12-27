"""Running a model over long sequences, optionally in chunks with a carried cache."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def run_sequence(model, inp, tgt, chunk_len: Optional[int], n_loops: Optional[int] = None,
                 backward_scale: Optional[float] = None, bptt_chunks: int = 1,
                 per_token: bool = False, autocast=None):
    """Forward (and optionally backward) over inp [b, T] with targets tgt [b, T].

    chunk_len=None processes the whole sequence at once. Otherwise the sequence is cut into
    chunks; the per-layer K/V of block tokens and of the last `window` tokens is carried
    from chunk to chunk (Transformer-XL style). Gradients flow through `bptt_chunks`
    consecutive chunks before the carried cache is detached.

    If backward_scale is given, loss * backward_scale is back-propagated.
    Returns (mean loss as a detached 0-dim tensor, per-token losses [b, T] or None, argmax
    predictions or None). The loss stays on the device so no GPU->CPU sync happens here.
    """
    T = inp.shape[1]
    chunk = chunk_len or T
    cache = None
    total, n_tok = None, 0
    group_loss = None
    per_tok, preds = [], []
    ctx = autocast if autocast is not None else torch.autocast("cpu", enabled=False)
    for ci, i in enumerate(range(0, T, chunk)):
        x, y = inp[:, i:i + chunk], tgt[:, i:i + chunk]
        with ctx:
            out = model(x, targets=y, cache=cache, use_cache=chunk < T, n_loops=n_loops)
        cache = out["cache"]
        n = y.numel()
        l_det = out["loss"].detach() * n
        total = l_det if total is None else total + l_det
        n_tok += n
        if per_token:
            lg = out["logits"].float()
            per_tok.append(F.cross_entropy(lg.transpose(1, 2), y, reduction="none").detach())
            preds.append(lg.argmax(-1))
        if backward_scale is not None:
            l = out["loss"] * (n / tgt.numel()) * backward_scale
            group_loss = l if group_loss is None else group_loss + l
            if (ci + 1) % bptt_chunks == 0 or i + chunk >= T:
                group_loss.backward()
                group_loss = None
                if cache is not None:
                    cache = cache.detach()
        elif cache is not None and not torch.is_grad_enabled():
            cache = cache.detach()
    pt = torch.cat(per_tok, 1) if per_token else None
    pr = torch.cat(preds, 1) if per_token else None
    return total / n_tok, pt, pr

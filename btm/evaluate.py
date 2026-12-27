"""Evaluation: loss / perplexity by position, synthetic long-range accuracy, needle in a haystack."""
from __future__ import annotations

import math
import random

import torch

from .engine import run_sequence


@torch.no_grad()
def eval_lm(model, batches, n_batches: int, chunk_len, n_buckets: int, device, autocast=None, n_loops=None):
    """Average loss, plus loss per position bucket (does the model use far-away context?)."""
    model.eval()
    sums, cnt, total, n_tok = None, 0, 0.0, 0
    acc_hit, acc_n = 0, 0
    for _ in range(n_batches):
        try:
            x, ans = next(batches)
        except StopIteration:
            break
        x = x.to(device)
        inp, tgt = x[:, :-1], x[:, 1:]
        loss, pt, pred = run_sequence(model, inp, tgt, chunk_len, n_loops=n_loops, per_token=True, autocast=autocast)
        loss = loss.item()
        T = pt.shape[1]
        w = T // n_buckets
        b = pt[:, : w * n_buckets].reshape(pt.shape[0], n_buckets, w).mean((0, 2)).cpu()
        sums = b if sums is None else sums + b
        cnt += 1
        total += loss * tgt.numel()
        n_tok += tgt.numel()
        if ans is not None:
            ans = ans.to(device)
            acc_hit += (pred == tgt)[ans].sum().item()
            acc_n += ans.sum().item()
    model.train()
    if not cnt:
        return {}
    res = {"eval_loss": total / n_tok, "eval_ppl": math.exp(min(total / n_tok, 30)),
           "loss_by_position": [round(v, 4) for v in (sums / cnt).tolist()]}
    if acc_n:
        res["answer_acc"] = acc_hit / acc_n
    return res


@torch.no_grad()
def needle_eval(model, tok, filler_ids: list[int], lengths, depths, trials, device, seed=0, n_loops=None):
    """Hide 'The secret number is NNNNN.' at a given depth in real text, ask for it at the end.

    Scored in one forward pass with the true answer fed in (teacher forcing), so it is cheap and
    shows partial progress long before exact recall appears:
      needle_{L}_{d}        exact: every answer token is the model's top choice (= greedy answer)
      needle_digit_{L}_{d}  share of answer tokens (digits) that are the top choice
      needle_lp_{L}_{d}     mean log-probability per answer token (a uniform guess over 10 digits
                            gives about -2.3; closer to 0 = the model is retrieving the number)
    plus the averages nh_avg, nh_digit_avg and nh_lp_avg over all cells."""
    model.eval()
    rng = random.Random(seed)
    results = {}
    question = tok.encode("\nWhat is the secret number? The secret number is")
    sums = {"nh_avg": [], "nh_digit_avg": [], "nh_lp_avg": []}
    for L in lengths:
        for d in depths:
            ex, dig, lp, n = 0.0, 0.0, 0.0, 0
            for _ in range(trials):
                num = str(rng.randint(10000, 99999))
                needle = tok.encode(f" The secret number is {num}. ")
                answer = tok.encode(f" {num}")
                n_fill = L - len(needle) - len(question)
                if n_fill <= 0 or len(filler_ids) < n_fill:
                    break
                st = rng.randint(0, len(filler_ids) - n_fill)
                hay = filler_ids[st:st + n_fill]
                pos = int(d * n_fill)
                ids = hay[:pos] + needle + hay[pos:] + question + answer
                x = torch.tensor([ids], device=device)
                logits = model(x, n_loops=n_loops)["logits"][0].float()
                a = len(answer)
                pred = logits[-a - 1:-1]                      # positions that predict the answer tokens
                tgt = torch.tensor(answer, device=device)
                logp = pred.log_softmax(-1).gather(1, tgt[:, None]).squeeze(1)
                top = pred.argmax(-1) == tgt
                ex += float(top.all())
                dig += float(top.float().mean())
                lp += float(logp.mean())
                n += 1
            if n:
                results[f"needle_{L}_{d}"] = ex / n
                results[f"needle_digit_{L}_{d}"] = dig / n
                results[f"needle_lp_{L}_{d}"] = lp / n
                sums["nh_avg"].append(ex / n)
                sums["nh_digit_avg"].append(dig / n)
                sums["nh_lp_avg"].append(lp / n)
    for k, v in sums.items():
        if v:
            results[k] = sum(v) / len(v)
    model.train()
    return results


@torch.no_grad()
def block_usage(model, batches, n_batches: int, chunk_len, n_buckets: int, device, autocast=None, n_loops=None):
    """Is the model actually using its block tokens? Runs the same eval batches several ways.

    - normal:      the model as trained
    - no_blocks:   normal tokens cannot see any block token (only the sliding window is left)
    - no_far:      normal tokens cannot see block tokens a window or more behind them, i.e. the
                   ones that carry information the window does not already have
    - swapped:     block tokens are taken from another sequence in the batch (needs batch >= 2):
                   if this hurts as much as removing them, the model reads their content; if it
                   hurts little, it mostly uses them as an attention sink / bias
    Reported as losses and as increases over the normal loss ("..._delta"), plus the extra loss
    by position bucket when blocks are removed (should grow with position if blocks carry
    long-range information), and the share of attention that goes to block tokens.
    """
    if not model.cfg.uses_blocks:
        return {}
    data = []
    for _ in range(n_batches):
        try:
            x, _ = next(batches)
        except StopIteration:
            break
        data.append(x)
    if not data:
        return {}
    model.eval()
    res = {}
    by_pos = {}
    modes = [None, "all", "far"] + (["swap"] if data[0].shape[0] > 1 else [])
    try:
        for mode in modes:
            model.ablate = mode
            total, n_tok, sums = 0.0, 0, None
            for x in data:
                x = x.to(device)
                inp, tgt = x[:, :-1], x[:, 1:]
                loss, pt, _ = run_sequence(model, inp, tgt, chunk_len, n_loops=n_loops, per_token=True,
                                           autocast=autocast)
                total += loss.item() * tgt.numel()
                n_tok += tgt.numel()
                w = pt.shape[1] // n_buckets
                b = pt[:, : w * n_buckets].reshape(pt.shape[0], n_buckets, w).mean((0, 2)).cpu()
                sums = b if sums is None else sums + b
            res[mode] = total / n_tok
            by_pos[mode] = sums / len(data)
        # attention share on block tokens, from one sequence
        model.ablate = None
        model.probe = {}
        x = data[0][:1].to(device)
        ctx = autocast if autocast is not None else torch.autocast("cpu", enabled=False)
        with ctx:
            model(x[:, :-1][:, : (chunk_len or x.shape[1] - 1)], n_loops=n_loops)
        probe = model.probe
    finally:
        model.ablate = None
        model.probe = None
        model.train()
    out = {"bu_loss": res[None]}
    names = {"all": "no_blocks", "far": "no_far_blocks", "swap": "swapped_blocks"}
    for mode, nm in names.items():
        if mode in res:
            out[f"bu_loss_{nm}"] = res[mode]
            out[f"bu_delta_{nm}"] = res[mode] - res[None]
    out["bu_delta_by_position"] = [round(v, 4) for v in (by_pos["all"] - by_pos[None]).tolist()]
    if probe:
        vals = list(probe.values())
        out["bu_attn_share"] = sum(v[0] for v in vals) / len(vals)
        out["bu_attn_share_far"] = sum(v[1] for v in vals) / len(vals)
        out["bu_attn_share_by_layer"] = [round(v[0], 4) for v in vals]
    return out

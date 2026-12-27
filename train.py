"""Train a block-token model (or a baseline) from a JSON config.

    python train.py --config configs/tiny_cpu.json
    python train.py --config my.json --set train.lr=1e-3 model.n_loops=4

Writes <out_dir>/config.json, <out_dir>/metrics.jsonl (one JSON object per log/eval line)
and <out_dir>/ckpt.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext

import torch

from btm.config import RunConfig
from btm.data import EVENTS as data_events, load_tokenizer, local_path, make_batches, prefetch
from btm.engine import run_sequence
from btm.evaluate import block_usage, eval_lm, needle_eval
from btm.model import BlockTokenLM


def parse_value(v: str):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def apply_overrides(d: dict, sets: list[str]):
    for s in sets:
        key, val = s.split("=", 1)
        sec, name = key.split(".", 1)
        d.setdefault(sec, {})[name] = parse_value(val)
    return d


def lr_at(step: int, t) -> float:
    if step < t.warmup_steps:
        return t.lr * (step + 1) / t.warmup_steps
    lo = t.lr * t.min_lr_ratio
    if t.schedule == "constant":
        return t.lr
    if t.schedule == "wsd":
        start = int(t.max_steps * (1 - t.decay_frac))
        if step < start:
            return t.lr
        f = (step - start) / max(1, t.max_steps - start)
        return lo + (t.lr - lo) * (1 - f)
    f = (step - t.warmup_steps) / max(1, t.max_steps - t.warmup_steps)
    return lo + 0.5 * (t.lr - lo) * (1 + math.cos(math.pi * min(f, 1.0)))


def sample_loops(m, rng: random.Random) -> int | None:
    if not m.is_looped:
        return None
    if m.loop_sampling == "uniform":
        return rng.randint(1, m.n_loops)
    if m.loop_sampling == "poisson":  # log-normal Poisson as in recurrent-depth papers, clipped
        lam = max(1e-3, rng.lognormvariate(math.log(m.n_loops) - 0.25, 0.5))
        k, p, L = 0, 1.0, math.exp(-lam)
        while p > L:
            k += 1
            p *= rng.random()
        return int(min(max(k - 1, 1), 2 * m.n_loops))
    return m.n_loops


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like train.lr=1e-3")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true",
                    help="load <out_dir>/ckpt.pt, run one evaluation (logged to metrics.jsonl) and exit")
    args = ap.parse_args()

    with open(args.config) as f:
        raw = apply_overrides(json.load(f), args.set)
    cfg = RunConfig.from_dict(raw)
    m, t, dc = cfg.model, cfg.train, cfg.data

    tok = load_tokenizer(dc)
    if tok is not None and m.vocab_size != 64 * ((tok.vocab_size + 63) // 64):
        m.vocab_size = 64 * ((tok.vocab_size + 63) // 64)
        print(f"vocab_size set to {m.vocab_size} to match the tokenizer")
    errs = cfg.validate()
    if errs:
        raise SystemExit("config errors:\n  " + "\n  ".join(errs))

    t.out_dir = local_path(t.out_dir)
    os.makedirs(t.out_dir, exist_ok=True)
    stop_file = os.path.join(t.out_dir, "STOP")  # the dashboard's Stop button: save a checkpoint and exit
    if os.path.exists(stop_file) and not args.eval_only:
        os.remove(stop_file)
    cfg.save(os.path.join(t.out_dir, "config.json"))
    torch.manual_seed(t.seed)
    rng = random.Random(t.seed)
    device = pick_device(t.device)
    if device.type == "cpu" and t.dtype != "fp32":
        print("CPU: using fp32")
        t.dtype = "fp32"
    ptdtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[t.dtype]
    autocast = torch.autocast(device.type, dtype=ptdtype) if t.dtype != "fp32" else nullcontext()
    scaler = torch.amp.GradScaler(enabled=t.dtype == "fp16")

    model = BlockTokenLM(m).to(device)
    print(f"params: {model.num_params() / 1e6:.2f}M (non-embedding {model.num_params(True) / 1e6:.2f}M), "
          f"virtual depth {len(model.virtual_layers())}, device {device}")
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "emb" not in n]
    no_decay = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "emb" not in n)]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": t.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=t.lr, betas=(t.beta1, t.beta2), fused=device.type == "cuda",
    )
    step = 0
    resume_note = None
    ckpt_path = os.path.join(t.out_dir, "ckpt.pt")
    if args.eval_only and not os.path.exists(ckpt_path):
        raise SystemExit(f"--eval-only: no checkpoint at {ckpt_path}")
    if (args.resume or args.eval_only) and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed at step {step}")
        if not args.eval_only:
            resume_note = f"resumed at step {step}"
            old_d, new_d = ck.get("config", {}).get("data", {}), cfg.to_dict()["data"]
            changed = [k for k in new_d if old_d.get(k) != new_d[k]]
            if changed:
                def short(v):
                    return [os.path.basename(str(x)) for x in v] if isinstance(v, list) else v
                resume_note += "; data changed: " + "; ".join(f"{k} {short(old_d.get(k))} -> {short(new_d[k])}" for k in changed)
            for sec in ("model", "train"):
                old_s, new_s = ck.get("config", {}).get(sec, {}), cfg.to_dict()[sec]
                diff = [k for k in new_s if k in old_s and old_s[k] != new_s[k]]
                if diff:
                    resume_note += f"; {sec} changed: " + "; ".join(f"{k} {old_s[k]} -> {new_s[k]}" for k in diff)
    fwd_model = torch.compile(model) if t.compile else model

    # On resume, sample with a new seed so the run doesn't re-read the batches it saw from step 0.
    data_seed = t.seed + 7919 * step if step else t.seed
    train_it = prefetch(make_batches(dc, tok, t.seq_len, t.batch_size, "train", data_seed, m.vocab_size),
                        depth=8, pin=device.type == "cuda")
    log_f = open(os.path.join(t.out_dir, "metrics.jsonl"), "a")

    def log(rec):
        rec["time"] = time.time()
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items() if k != "time"), flush=True)

    def run_eval():
        e = cfg.eval
        res = eval_lm(model, make_batches(dc, tok, t.seq_len, t.batch_size, "eval", t.seed, m.vocab_size),
                      e.eval_batches, t.chunk_len, e.ppl_buckets, device, autocast)
        if e.needle and tok is not None:
            filler = []
            for b, _ in make_batches(dc, tok, 4096, 1, "eval", 99, m.vocab_size):
                filler += b[0].tolist()
                if len(filler) > max(e.needle_lengths) * 2:
                    break
            with autocast:
                nd = needle_eval(model, tok, filler, e.needle_lengths, e.needle_depths, e.needle_trials, device)
                res.update(nd)
                if nd and e.needle_without_blocks and m.uses_blocks:
                    model.ablate = "all"
                    try:
                        nb = needle_eval(model, tok, filler, e.needle_lengths, e.needle_depths, e.needle_trials, device)
                    finally:
                        model.ablate = None
                    for k in ("nh_avg", "nh_digit_avg", "nh_lp_avg"):
                        if k in nb:
                            res[k + "_no_blocks"] = nb[k]
        if e.block_usage and m.uses_blocks:
            res.update(block_usage(model, make_batches(dc, tok, t.seq_len, t.batch_size, "eval", t.seed, m.vocab_size),
                                   max(1, min(e.eval_batches, 10)), t.chunk_len, e.ppl_buckets, device, autocast))
        log({"step": step, "kind": "eval", **res})

    if args.eval_only:
        run_eval()
        return
    log({"step": step, "kind": "start", "params": model.num_params(),
         "params_non_embedding": model.num_params(True), "virtual_depth": len(model.virtual_layers()),
         "device": torch.cuda.get_device_name(device) if device.type == "cuda" else device.type})
    if resume_note:
        # marks the step in every chart; records logged after the checkpoint by the stopped run are dropped
        log({"step": step, "kind": "event", "resume": True, "label": resume_note})
    model.train()
    t0, toks = time.time(), 0
    while step < t.max_steps:
        lr = lr_at(step, t)
        for g in opt.param_groups:
            g["lr"] = lr
        n_loops = sample_loops(m, rng)
        loss_acc = None
        for _ in range(t.grad_accum):
            x, _ = next(train_it)
            x = x.to(device, non_blocking=True)
            loss, _, _ = run_sequence(fwd_model, x[:, :-1], x[:, 1:], t.chunk_len, n_loops=n_loops,
                                      backward_scale=scaler.get_scale() / t.grad_accum if t.dtype == "fp16" else 1.0 / t.grad_accum,
                                      bptt_chunks=t.bptt_chunks, autocast=autocast)
            loss_acc = loss / t.grad_accum if loss_acc is None else loss_acc + loss / t.grad_accum
            toks += x[:, :-1].numel()
        if t.dtype == "fp16":
            scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip) if t.grad_clip > 0 else torch.tensor(0.0)
        if t.dtype == "fp16":
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        while data_events:
            log({"step": step, "kind": "event", "label": data_events.pop(0)})
        if step % t.log_every == 0 or step == 1:
            dt = time.time() - t0
            log({"step": step, "kind": "train", "loss": float(loss_acc), "lr": lr, "grad_norm": float(gn),
                 "tok_per_s": toks / max(dt, 1e-9), **({"n_loops": n_loops} if n_loops else {}),
                 **({"mem_gb": torch.cuda.max_memory_allocated(device) / 2**30} if device.type == "cuda" else {})})
            t0, toks = time.time(), 0
        if t.eval_every and step % t.eval_every == 0:
            run_eval()
        stop = os.path.exists(stop_file)
        if (t.save_every and step % t.save_every == 0) or step == t.max_steps or stop:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                        "config": cfg.to_dict()}, ckpt_path)
        if stop:
            os.remove(stop_file)
            log({"step": step, "kind": "event", "label": f"stopped at step {step} (checkpoint saved, Resume continues here)"})
            log_f.close()
            return
    if not t.eval_every or step % t.eval_every:
        run_eval()
    log({"step": step, "kind": "done"})


if __name__ == "__main__":
    main()

"""Per-token losses of several trained runs on the same text sample (for the dashboard's token viewer).

    python -m btm.tokenloss --runs runs/block_b8 runs/full_attn_compare --sample 3 [--ablate]

Prints JSON: the sample's tokens and, for every run (and optionally every block model with its block
tokens hidden), the loss and the model's top prediction at each position. Results are cached in
<run>/tokloss/ and recomputed when the run's checkpoint changes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import nullcontext

import torch

from .config import RunConfig
from .data import bin_batches, load_tokenizer, make_batches
from .engine import run_sequence
from .model import BlockTokenLM


def _sample_ids(cfg: RunConfig, tok, sample: int, split: str, n_tokens: int):
    dc, m = cfg.data, cfg.model
    if dc.source == "bin":
        x = next(bin_batches(dc, n_tokens, 1, split, 777 + sample))
    else:
        it = make_batches(dc, tok, n_tokens, 1, split, 777 + sample, m.vocab_size)
        for _ in range(sample % 50):
            next(it)
        x, _ = next(it)
    return x[0]


def _token_text(tok, ids):
    if tok is None:
        return [f"{i} " for i in ids]
    return [tok.decode([i]) for i in ids]


def token_losses(run_dirs, sample: int = 0, split: str = "eval", n_tokens: int = 1024,
                 ablate: bool = False, device: str = "cpu"):
    cfgs = [RunConfig.load(os.path.join(d, "config.json")) for d in run_dirs]
    ref = cfgs[0]
    tok = load_tokenizer(ref.data)
    n_tokens = min([n_tokens] + [c.train.seq_len for c in cfgs])
    ids = _sample_ids(ref, tok, sample, split, n_tokens)  # n_tokens + 1 ids
    dev = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    sample_key = hashlib.sha1(ids.numpy().astype("int64").tobytes()).hexdigest()[:12]
    series = []
    for d, cfg in zip(run_dirs, cfgs):
        name = os.path.basename(os.path.normpath(d))
        if cfg.model.vocab_size != ref.model.vocab_size or cfg.data.tokenizer != ref.data.tokenizer:
            series.append({"name": name, "error": "different tokenizer than the first run; skipped"})
            continue
        ck_path = os.path.join(d, "ckpt.pt")
        if not os.path.exists(ck_path):
            series.append({"name": name, "error": "no checkpoint yet (ckpt.pt is written every save_every steps)"})
            continue
        modes = [None] + (["all"] if ablate and cfg.model.uses_blocks else [])
        cache_dir = os.path.join(d, "tokloss")
        model, step = None, None
        for mode in modes:
            label = name + (" [blocks hidden]" if mode else "")
            ck_m = os.path.getmtime(ck_path)
            cf = os.path.join(cache_dir, f"{sample_key}_{mode or 'normal'}_{int(ck_m)}.json")
            if os.path.exists(cf):
                with open(cf) as f:
                    series.append(json.load(f))
                continue
            if model is None:
                ck = torch.load(ck_path, map_location="cpu")
                step = ck.get("step")
                if dev.type == "cpu":  # flex needs torch.compile (no C++ compiler on Windows); dense gives the same result
                    cfg.model.attn_backend = "dense"
                model = BlockTokenLM(cfg.model)
                model.load_state_dict(ck["model"])
                model.to(dev).eval()
            model.ablate = mode
            x = ids.to(dev)[None]
            ac = torch.autocast(dev.type, dtype=torch.bfloat16) if dev.type == "cuda" else nullcontext()
            with torch.no_grad():
                _, pt, pred = run_sequence(model, x[:, :-1], x[:, 1:], cfg.train.chunk_len, per_token=True, autocast=ac)
            model.ablate = None
            pr = pred[0].tolist()
            s = {"name": label, "step": step, "loss": [round(v, 3) for v in pt[0].float().tolist()],
                 "pred": _token_text(tok, pr)}
            os.makedirs(cache_dir, exist_ok=True)
            with open(cf, "w") as f:
                json.dump(s, f)
            series.append(s)
        del model
    return {"tokens": _token_text(tok, ids.tolist()), "sample": sample, "split": split,
            "n_tokens": n_tokens, "data_from": os.path.basename(os.path.normpath(run_dirs[0])), "series": series}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--split", default="eval", choices=["eval", "train"])
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--ablate", action="store_true", help="also run block models with their block tokens hidden")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    print(json.dumps(token_losses(a.runs, a.sample, a.split, a.tokens, a.ablate, a.device)))


if __name__ == "__main__":
    main()

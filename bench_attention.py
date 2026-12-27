"""Compare attention backends on the GPU: speed of a forward+backward pass and agreement with dense.

    python bench_attention.py                       # SmolLM-135M width, 2 layers, seq 2048, B=8, window 128
    python bench_attention.py --layers 4 --seq 4096 --backends dense split

Uses a shallow model so it needs little GPU memory (it can run beside a training run, but the
timings are then shared with that run; compare backends with each other, not with training tok/s).
"""
import argparse
import time

import torch

from btm import BlockTokenLM, ModelConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--block-size", type=int, default=8)
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--attention", default="block")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--vocab", type=int, default=8192, help="small by default: attention cost does not depend on it")
    ap.add_argument("--backends", nargs="+", default=["dense", "flex", "flex_sorted", "split"])
    ap.add_argument("--config", help="run config JSON: benchmark its full model (ignores the size flags above)")
    ap.add_argument("--compile", action="store_true", help="torch.compile the whole model, as training does")
    a = ap.parse_args()

    dev = torch.device("cuda")
    torch.manual_seed(0)
    vocab = a.vocab
    if a.config:
        import json
        with open(a.config) as f:
            vocab = json.load(f)["model"].get("vocab_size", 49152)
    x = torch.randint(0, vocab, (a.batch, a.seq), device=dev)
    y = torch.randint(0, vocab, (a.batch, a.seq), device=dev)
    ref_logits, state = None, None
    print(f"seq {a.seq}, batch {a.batch}, {a.layers} layers of SmolLM-135M width, "
          f"{a.attention}, block {a.block_size}, window {a.window}")
    for be in a.backends:
        if a.config:
            import json
            from btm.config import RunConfig
            with open(a.config) as f:
                from dataclasses import asdict
                mc = asdict(RunConfig.from_dict(json.load(f)).model)
            mc = dict(mc, attn_backend=be)
            cfg = ModelConfig(**mc)
        else:
            cfg = ModelConfig(vocab_size=a.vocab, n_layers=a.layers, attention=a.attention, block_size=a.block_size,
                              window=a.window, attn_backend=be)
        m = BlockTokenLM(cfg).to(dev)
        if state is None:
            state = m.state_dict()
        else:
            m.load_state_dict(state)
        fwd = torch.compile(m) if a.compile else m
        try:
            def step():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = fwd(x, targets=y)
                out["loss"].backward()
                m.zero_grad(set_to_none=True)
                return out

            for _ in range(5 if a.compile else 3):  # warm-up (compiles flex kernels, builds the masks)
                step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for _ in range(a.iters):
                step()
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) / a.iters * 1000
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = m.eval()(x)["logits"].float()
            if ref_logits is None:
                ref_logits = logits
            diff = (logits - ref_logits).abs().max().item()
            mem = torch.cuda.max_memory_allocated() / 2**30
            print(f"{be:12s} {ms:8.1f} ms/step  {a.batch * a.seq / ms * 1000:9.0f} tok/s  "
                  f"peak {mem:.2f} GB  max |logit diff| vs first {diff:.3g}")
        except Exception as e:  # report and go on with the next backend
            print(f"{be:12s} failed: {type(e).__name__}: {str(e)[:200]}")
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

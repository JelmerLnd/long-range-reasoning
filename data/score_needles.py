"""Score the needle test (exact / digits / log-prob) on existing checkpoints, on the CPU.

Prints results only; writes nothing to the runs. Same filler as train.py's run_eval
(make_batches(..., 4096, 1, "eval", 99, vocab)), taken from the first run's data config so
every run sees the same haystacks. Usage: python data/score_needles.py [run ...]
"""
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from btm.config import RunConfig  # noqa: E402
from btm.data import load_tokenizer, make_batches  # noqa: E402
from btm.evaluate import needle_eval  # noqa: E402
from btm.model import BlockTokenLM  # noqa: E402

torch.set_num_threads(4)
RUNS = sys.argv[1:] or ["smol135m_block_mix", "smol135m_blockonly_b4", "full_attn_compare", "block_b8"]
LENGTHS, DEPTHS, TRIALS = [1024, 2048], [0.1, 0.5, 0.9], 5

ref = RunConfig.load(os.path.join("runs", "smol135m_blockonly_b4", "config.json"))
tok = load_tokenizer(ref.data)
filler = []
for b, _ in make_batches(ref.data, tok, 4096, 1, "eval", 99, ref.model.vocab_size):
    filler += b[0].tolist()
    if len(filler) > max(LENGTHS) * 2:
        break

for name in RUNS:
    d = os.path.join("runs", name)
    cfg = RunConfig.load(os.path.join(d, "config.json"))
    ck = torch.load(os.path.join(d, "ckpt.pt"), map_location="cpu")
    cfg.model.attn_backend = "dense"
    model = BlockTokenLM(cfg.model)
    model.load_state_dict(ck["model"])
    model.eval()
    step = ck.get("step")
    del ck
    modes = [None] + (["all"] if cfg.model.uses_blocks else [])
    for mode in modes:
        t0 = time.time()
        model.ablate = mode
        r = needle_eval(model, tok, filler, LENGTHS, DEPTHS, TRIALS, torch.device("cpu"))
        model.ablate = None
        tag = "no_blocks" if mode else "normal"
        print(f"== {name} step {step} [{tag}]  ({time.time() - t0:.0f}s)", flush=True)
        print(f"   nh_avg {r['nh_avg']:.3f}  nh_digit_avg {r['nh_digit_avg']:.3f}  nh_lp_avg {r['nh_lp_avg']:.3f}", flush=True)
        for L in LENGTHS:
            print(f"   L={L}: " + "  ".join(
                f"d{dp}: lp {r[f'needle_lp_{L}_{dp}']:.2f} dig {r[f'needle_digit_{L}_{dp}']:.2f} ex {r[f'needle_{L}_{dp}']:.1f}"
                for dp in DEPTHS), flush=True)
    del model

"""Score a pretrained Hugging Face causal LM on exactly the eval our runs log.

    python data/eval_pretrained.py --hf HuggingFaceTB/SmolLM2-135M --name pretrained_smollm2_135m

Uses btm.evaluate.eval_lm and needle_eval unchanged, with the data/eval settings of a run config
(default: configs/smol135m_1n3b_b4.json): same eval_mix batches, seq_len, eval_batches, needle
lengths/depths/trials and filler. The HF model is wrapped so it looks like our model: plain causal
logits, no block tokens. Writes one "eval" record to runs/<name>/metrics.jsonl (plus config.json
and a "done" record) so the dashboard lists it.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from btm.config import RunConfig  # noqa: E402
from btm.data import load_tokenizer, make_batches  # noqa: E402
from btm.evaluate import eval_lm, needle_eval  # noqa: E402


class HFWrap(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, targets=None, cache=None, use_cache=False, n_loops=None):
        logits = self.m(input_ids=x).logits
        out = {"logits": logits, "cache": None}
        if targets is not None:
            out["loss"] = F.cross_entropy(logits.float().transpose(1, 2), targets)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "smol135m_1n3b_b4.json"))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM

    cfg = RunConfig.load(args.config)
    t, e, dc = cfg.train, cfg.eval, cfg.data
    dev = torch.device(args.device)
    tok = load_tokenizer(dc)
    hf = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=torch.float32).to(dev)
    model = HFWrap(hf)
    vocab = cfg.model.vocab_size
    n_params = sum(p.numel() for p in hf.parameters())
    t0 = time.time()
    res = eval_lm(model, make_batches(dc, tok, t.seq_len, t.batch_size, "eval", t.seed, vocab),
                  e.eval_batches, t.chunk_len, e.ppl_buckets, dev, None)
    filler = []
    for b, _ in make_batches(dc, tok, 4096, 1, "eval", 99, vocab):
        filler += b[0].tolist()
        if len(filler) > max(e.needle_lengths) * 2:
            break
    res.update(needle_eval(model, tok, filler, e.needle_lengths, e.needle_depths, e.needle_trials, dev))
    out_dir = os.path.join(ROOT, "runs", args.name)
    os.makedirs(out_dir, exist_ok=True)
    info = {"hf_model": args.hf, "eval_settings_from": os.path.relpath(args.config, ROOT),
            "params": n_params, "seq_len": t.seq_len, "eval_batches": e.eval_batches,
            "needle_lengths": e.needle_lengths, "needle_depths": e.needle_depths, "needle_trials": e.needle_trials}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**cfg.to_dict(), "pretrained": info}, f, indent=2)
    with open(os.path.join(out_dir, "metrics.jsonl"), "w") as f:
        now = time.time()
        f.write(json.dumps({"step": 0, "kind": "start", "params": n_params, "device": dev.type,
                            "label": f"pretrained {args.hf} (eval only)", "time": now}) + "\n")
        f.write(json.dumps({"step": 0, "kind": "eval", **res, "time": now}) + "\n")
        f.write(json.dumps({"step": 0, "kind": "done", "time": now}) + "\n")
    print(json.dumps({"model": args.hf, "params": n_params, "seconds": round(time.time() - t0), **res}))


if __name__ == "__main__":
    main()

# Block-token model

A decoder-only transformer that reasons over long contexts without quadratic cost and stays
fully parallel during training.

* Every token sees the last **n** tokens directly (sliding window, default 128).
* After every **B** tokens (default 16) one or more **block tokens** are inserted into the
  sequence. A block token sees the last n tokens (its own block and more) plus all earlier
  block tokens, so it learns to compress its block into what later text will need.
* Normal tokens also see every *completed* block token, which is their path to far context.
* Same weights for both token types (optionally a separate MLP for block tokens).
* Optional **looping**: a range of middle layers is repeated K times; block tokens
  re-compress their block on every loop.

Cost per token is `n + S·T/B` keys instead of `T` (S = block tokens per block), and the
cache only keeps block tokens plus the last n tokens.

## Files

| Path | What it is |
| --- | --- |
| `btm/config.py` | Every option, with defaults (SmolLM-135M size) |
| `btm/model.py` | The model: interleaving, attention rule, RoPE/learned positions, looping, cache, generation |
| `btm/engine.py` | Runs a long sequence whole or in chunks with a carried cache (Transformer-XL style) |
| `btm/data.py` | SmolLM tokenizer (or bytes), streamed HF datasets (PG-19 default), text files, synthetic tasks |
| `btm/evaluate.py` | Loss by position in the sequence, synthetic answer accuracy, needle in a haystack |
| `train.py` | Training loop, reads a JSON config |
| `serve.py` | Local dashboard server: build a config, launch runs, watch and compare them |
| `dashboard/index.html` | The model builder page (also works opened on its own, without the run panel) |
| `configs/` | Ready-made configs: block model, looped, full and sliding baselines, tiny CPU tests |
| `tests/test_model.py` | Causality, chunked = whole sequence, generation = recompute, bounded cache |

## Quick start

```bash
pip install -r requirements.txt
python -m pytest tests -q                                   # 28 tests, CPU, a few seconds
python train.py --config configs/tiny_cpu_copy_block.json   # tiny CPU smoke run
python serve.py                                             # dashboard on http://localhost:8765
```

Real runs (GPU):

```bash
python train.py --config configs/smol135m_pg19_block.json
python train.py --config configs/smol135m_pg19_full_baseline.json
python train.py --config configs/smol135m_pg19_sliding_baseline.json
python train.py --config configs/smol135m_pg19_looped.json
```

Tiny (~10M) alternating block-only run:

```bash
python train.py --config configs/tiny10m_blockonly_b4.json
```

This config has **9,931,264 parameters** and 21 layers in the pattern
`3N,3B,1N,3B,1N,3B,1N,3B,3N`. `N` layers use sliding-window normal-token attention
plus completed block tokens; `B` layers process block tokens only. It keeps the original
from-scratch data mix and training schedule in `configs/smol135m_blockonly_b4.json`.
Metrics and checkpoints are written to `runs/tiny10m_blockonly_b4/`.

Override any field from the command line: `--set model.block_size=32 train.lr=1e-3`.

## How the attention rule works

Each position carries `t` (its normal-token position; for a block token, the last token of
its block) and `is_block`. The rule in `attention_allowed()` is:

| query | normal key visible if | block key visible if |
| --- | --- | --- |
| normal token at t | `t - n < t_k <= t` | `t_k < t` (block finished) |
| block token at t | `t - n < t_k <= t` | `t_k <= t` |

Because the rule only uses this metadata, chunked training, the cache and token-by-token
generation give exactly the same outputs as one full pass (this is tested). On CUDA the
rule runs as a block-sparse FlexAttention mask; on CPU it falls back to a dense mask.

## Options (all in the dashboard)

* **Attention**: `block` (this model), `sliding`, `full` baselines; block size B, block
  tokens per block S, window n, block lookback limit.
* **Block tokens**: learned query vector or mean of the block's embeddings; separate MLP;
  auxiliary loss where block tokens predict the next token.
* **Positions**: RoPE (block tokens sit at t + 0.5), learned absolute, or none; optional
  position-in-block embedding.
* **Looping**: which layers loop, how many times, input re-injection (add / gated),
  loop-iteration embedding, random loop counts in training, truncated backprop through loops.
* **Training**: sequence length, chunk length + how many chunks to backprop through, batch,
  accumulation, LR schedule (cosine / WSD / constant), AdamW settings, precision, compile.
* **Eval**: loss per slice of the sequence (does far context help?), needle in a haystack at
  several lengths and depths, synthetic copy / recall accuracy.

Not built yet (listed in the dashboard): a second hierarchy level, wide block tokens with
low-rank/Monarch weights, landmark-style retrieval.

## Notes

* The SmolLM tokenizer downloads from Hugging Face on first use. `"tokenizer": "bytes"`
  works offline.
* FlexAttention compiles per shape; the first steps are slow, then it is fast.
* `pack: within_doc` keeps every training window inside one book, which is what you want
  for long-range training on PG-19.

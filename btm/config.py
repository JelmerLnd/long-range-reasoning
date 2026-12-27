"""Configuration for the block-token model and its training runs.

Every field here is also editable in the dashboard (dashboard/index.html), which
exports a JSON file with exactly these keys:

    {"model": {...ModelConfig...}, "train": {...TrainConfig...}, "data": {...}, "eval": {...}}
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Optional


@dataclass
class ModelConfig:
    # ---- size -------------------------------------------------------------
    vocab_size: int = 49152            # SmolLM tokenizer
    # defaults match SmolLM-135M (30 layers, 576 wide, 9 heads / 3 KV heads, MLP 1536)
    d_model: int = 576
    n_layers: int = 30
    n_heads: int = 9
    n_kv_heads: Optional[int] = 3      # None = same as n_heads (MHA); smaller = GQA
    mlp_type: str = "swiglu"           # "swiglu" | "gelu"
    mlp_hidden: Optional[int] = 1536   # None = 8/3*d (swiglu) or 4*d (gelu), rounded to 64
    norm: str = "rmsnorm"              # "rmsnorm" | "layernorm"
    qk_norm: bool = False
    dropout: float = 0.0
    tie_embeddings: bool = True
    bias: bool = False
    init_std: float = 0.02

    # ---- attention pattern --------------------------------------------------
    # attention: "block"   = sliding window + block tokens (the proposed model)
    #            "sliding" = sliding window only, no block tokens (baseline)
    #            "full"    = ordinary causal attention (baseline)
    attention: str = "block"
    block_size: int = 16               # normal tokens per block (B)
    summary_tokens_per_block: int = 1  # block tokens inserted after each block
    window: int = 128                  # sliding window over normal tokens (n), must be >= block_size
    block_lookback: Optional[int] = None  # max number of earlier blocks visible; None = all
    attn_backend: str = "auto"         # "auto" | "flex" | "flex_sorted" | "split" | "dense"
    # layer_pattern: which layers are normal (N) and which are block-only (B), e.g. "6N,3B,1N,3B,6N"
    # (counts + letter, comma separated, or a plain string like "NNBBN"). Empty = all normal.
    # A block-only layer runs attention + MLP on the block tokens only (each block token sees itself
    # and all earlier block tokens); normal tokens skip it unchanged. Needs attention="block".
    layer_pattern: str = ""
    # last_token_sees_own_block: the last normal token of a block also attends to that block's own
    # block token(s) (they share position t and are always in the same forward call), instead of
    # only to the block tokens of earlier blocks.
    last_token_sees_own_block: bool = False

    # ---- block tokens -----------------------------------------------------
    block_init: str = "learned"        # "learned" (learned query vector) | "mean" (mean of block's embeddings + learned vector)
    separate_block_mlp: bool = False   # block tokens get their own MLP weights (attention stays shared)
    block_aux_loss_weight: float = 0.0  # >0: block tokens also predict the token after their block

    # ---- positions ----------------------------------------------------------
    pos_encoding: str = "rope"         # "rope" | "learned" | "none"
    rope_base: float = 10000.0
    max_positions: int = 8192          # only for pos_encoding="learned" (normal-token positions)
    within_block_pos_emb: bool = False  # learned embedding for offset inside the block (0..B-1)

    # ---- looping (recurrent depth) -------------------------------------------
    # Layers [loop_start, loop_end) are repeated n_loops times.
    # n_loops = 1 means an ordinary (non-looped) model.
    n_loops: int = 1
    loop_start: int = 4
    loop_end: int = 26
    loop_input_injection: str = "none"  # "none" | "add" (add prelude output each loop) | "gate" (learned gate)
    loop_embedding: bool = False       # learned per-iteration embedding added at each loop start
    loop_sampling: str = "fixed"       # "fixed" | "uniform" (1..n_loops per step during training) | "poisson"
    loop_backprop_last: Optional[int] = None  # only backprop through the last k loops (None = all)

    # derived helpers ----------------------------------------------------------
    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_heads(self) -> int:
        return self.n_kv_heads or self.n_heads

    @property
    def uses_blocks(self) -> bool:
        return self.attention == "block"

    @property
    def is_looped(self) -> bool:
        return self.n_loops > 1 and self.loop_end > self.loop_start

    @property
    def layer_types(self) -> list:
        """'N' / 'B' per layer (length n_layers if the pattern is valid)."""
        return parse_layer_pattern(self.layer_pattern) if self.layer_pattern else ["N"] * self.n_layers

    @property
    def hidden(self) -> int:
        if self.mlp_hidden:
            return self.mlp_hidden
        h = int(8 * self.d_model / 3) if self.mlp_type == "swiglu" else 4 * self.d_model
        return 64 * ((h + 63) // 64)

    def validate(self) -> list[str]:
        errs = []
        if self.d_model % self.n_heads:
            errs.append("d_model must be divisible by n_heads")
        if self.n_heads % self.kv_heads:
            errs.append("n_heads must be divisible by n_kv_heads")
        if self.pos_encoding == "rope" and self.head_dim % 2:
            errs.append("RoPE needs an even head dimension")
        if self.attention not in ("block", "sliding", "full"):
            errs.append("attention must be block, sliding or full")
        if self.attention == "block":
            if self.block_size < 1:
                errs.append("block_size must be >= 1")
            if self.window < self.block_size:
                errs.append("window must be >= block_size (a block token must see its whole block)")
            if self.summary_tokens_per_block < 1:
                errs.append("summary_tokens_per_block must be >= 1")
        if self.last_token_sees_own_block and self.attention != "block":
            errs.append("last_token_sees_own_block needs attention='block'")
        if self.attention in ("block", "sliding") and self.window < 1:
            errs.append("window must be >= 1")
        if self.layer_pattern:
            try:
                lt = parse_layer_pattern(self.layer_pattern)
            except ValueError as e:
                errs.append(str(e))
            else:
                if len(lt) != self.n_layers:
                    errs.append(f"layer_pattern has {len(lt)} layers but n_layers is {self.n_layers}")
                if "B" in lt and self.attention != "block":
                    errs.append("block-only layers (B) need attention='block'")
        if self.n_loops > 1 and not (0 <= self.loop_start < self.loop_end <= self.n_layers):
            errs.append("need 0 <= loop_start < loop_end <= n_layers")
        return errs


def parse_layer_pattern(p: str) -> list:
    """"6N,3B,1N" or "NNNBBB" -> ['N', ..., 'B', ...]."""
    out = []
    for part in p.replace(" ", "").upper().split(","):
        if not part:
            continue
        num = part[:-1]
        if part.isalpha() and set(part) <= {"N", "B"}:
            out += list(part)
        elif part[-1] in "NB" and num.isdigit():
            out += [part[-1]] * int(num)
        else:
            raise ValueError(f"layer_pattern: can't read {part!r} (use e.g. 6N,3B,1N)")
    return out


@dataclass
class DataConfig:
    tokenizer: str = "HuggingFaceTB/SmolLM-135M"   # or "bytes" for an offline byte-level tokenizer
    source: str = "hf"               # "hf" | "text" | "bin" | "synthetic"
    hf_dataset: str = "deepmind/pg19"  # any HF dataset with a text column (streamed)
    hf_config: Optional[str] = None
    hf_text_field: str = "text"
    hf_split: str = "train"
    hf_eval_split: str = "validation"
    pack: str = "within_doc"         # "within_doc" (windows never cross documents; best for long books) | "concat"
    text_glob: str = "data/*.txt"    # for source="text"
    bin_files: list = field(default_factory=list)       # source="bin": pre-tokenized flat token files (globs ok)
    bin_eval_files: list = field(default_factory=list)  # held-out .bin files for evaluation
    bin_dtype: str = "uint16"        # numpy dtype of the .bin files
    bin_eos: int = 0                 # token id that ends each document in the .bin files
    bin_reload_every: int = 100      # re-check bin_files (list files, globs) every N batches; 0 = never
    synthetic_task: str = "copy"     # "copy" | "recall" (source="synthetic"; vocab ids, no tokenizer needed)


@dataclass
class TrainConfig:
    seq_len: int = 4096          # normal tokens per training example
    chunk_len: Optional[int] = None  # None = whole sequence at once; else process in chunks with a carried cache
    bptt_chunks: int = 1         # backprop through this many chunks before detaching the carried cache
    batch_size: int = 8          # sequences per micro-batch
    grad_accum: int = 1
    max_steps: int = 10000
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    schedule: str = "cosine"     # "cosine" | "wsd" | "constant"
    warmup_steps: int = 500
    decay_frac: float = 0.2      # for wsd: final fraction of steps spent decaying
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    dtype: str = "bf16"          # "bf16" | "fp16" | "fp32"
    compile: bool = False
    device: str = "auto"         # "auto" | "cuda" | "mps" | "cpu"
    seed: int = 0
    log_every: int = 10
    eval_every: int = 500
    save_every: int = 2000
    out_dir: str = "runs/default"


@dataclass
class EvalConfig:
    eval_batches: int = 20
    ppl_buckets: int = 8         # loss reported per position bucket (does far context help?)
    needle: bool = True
    needle_lengths: list = field(default_factory=lambda: [1024, 4096, 16384])
    needle_depths: list = field(default_factory=lambda: [0.1, 0.5, 0.9])
    needle_trials: int = 10
    block_usage: bool = True     # ablation metrics: is the model really using its block tokens?
    needle_without_blocks: bool = True  # also run the needle test with block tokens hidden


@dataclass
class RunConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        def build(kls, sub):
            sub = sub or {}
            names = {f.name for f in fields(kls)}
            unknown = set(sub) - names
            if unknown:
                raise ValueError(f"unknown {kls.__name__} keys: {sorted(unknown)}")
            return kls(**sub)

        return cls(
            model=build(ModelConfig, d.get("model")),
            data=build(DataConfig, d.get("data")),
            train=build(TrainConfig, d.get("train")),
            eval=build(EvalConfig, d.get("eval")),
        )

    @classmethod
    def load(cls, path: str) -> "RunConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def validate(self) -> list[str]:
        errs = self.model.validate()
        m, t = self.model, self.train
        if m.uses_blocks and t.seq_len % m.block_size:
            errs.append("seq_len must be a multiple of block_size")
        if t.chunk_len is not None:
            if t.seq_len % t.chunk_len:
                errs.append("seq_len must be a multiple of chunk_len")
            if m.uses_blocks and t.chunk_len % m.block_size:
                errs.append("chunk_len must be a multiple of block_size")
        if m.pos_encoding == "learned" and t.seq_len > m.max_positions:
            errs.append("seq_len exceeds max_positions for learned positions")
        return errs

"""Run with:  python -m pytest tests -q   (from the repo root)"""
import itertools

import pytest
import torch

from btm import BlockTokenLM, ModelConfig

torch.manual_seed(0)


def tiny(**kw):
    base = dict(vocab_size=97, d_model=32, n_layers=4, n_heads=4, block_size=4, window=8,
                max_positions=512, attn_backend="dense", n_kv_heads=None, mlp_hidden=None)
    base.update(kw)
    return ModelConfig(**base)


VARIANTS = [
    {},
    {"attention": "sliding"},
    {"attention": "full"},
    {"pos_encoding": "learned"},
    {"pos_encoding": "none"},
    {"block_init": "mean"},
    {"summary_tokens_per_block": 2},
    {"block_lookback": 2},
    {"separate_block_mlp": True, "within_block_pos_emb": True},
    {"n_kv_heads": 2, "qk_norm": True, "mlp_type": "gelu", "norm": "layernorm"},
    {"n_loops": 3, "loop_start": 1, "loop_end": 3, "loop_input_injection": "add", "loop_embedding": True},
    {"n_loops": 2, "loop_start": 0, "loop_end": 4, "loop_input_injection": "gate", "block_init": "mean"},
    {"last_token_sees_own_block": True},
    {"last_token_sees_own_block": True, "summary_tokens_per_block": 2, "block_init": "mean"},
]


@pytest.mark.parametrize("kw", VARIANTS)
def test_causal(kw):
    """Changing token j must not change logits at positions < j."""
    m = BlockTokenLM(tiny(**kw)).eval()
    x = torch.randint(0, 97, (2, 40))
    base = m(x)["logits"]
    for j in [5, 17, 31]:
        y = x.clone()
        y[:, j] = (y[:, j] + 1) % 97
        out = m(y)["logits"]
        assert torch.allclose(base[:, :j], out[:, :j], atol=1e-5), j
        assert not torch.allclose(base[:, j:], out[:, j:], atol=1e-5)


@pytest.mark.parametrize("kw", VARIANTS)
def test_chunked_equals_full(kw):
    """Processing in chunks with the carried cache gives exactly the same logits."""
    m = BlockTokenLM(tiny(**kw)).eval()
    x = torch.randint(0, 97, (2, 48))
    full = m(x)["logits"]
    for sizes in ([16, 16, 16], [8, 24, 16], [5, 1, 1, 13, 28], [1] * 48):
        cache, outs, i = None, [], 0
        for s in sizes:
            o = m(x[:, i:i + s], cache=cache, use_cache=True)
            cache, i = o["cache"], i + s
            outs.append(o["logits"])
        assert torch.allclose(full, torch.cat(outs, 1), atol=1e-4), sizes


def test_long_range_path_exists():
    """With block tokens, a token far outside the window still influences the output;
    with plain sliding attention it cannot."""
    for att, expect in [("block", True), ("sliding", False)]:
        m = BlockTokenLM(tiny(attention=att)).eval()
        x = torch.randint(0, 97, (1, 64))
        y = x.clone()
        y[0, 2] += 1
        d = (m(x)["logits"][0, -1] - m(y)["logits"][0, -1]).abs().max().item()
        assert (d > 1e-6) == expect, (att, d)


def test_cache_is_bounded():
    m = BlockTokenLM(tiny()).eval()
    cache = None
    for _ in range(20):
        cache = m(torch.randint(0, 97, (1, 16)), cache=cache, use_cache=True)["cache"]
    # window 8 normal tokens + 320/4 = 80 block tokens
    assert cache.t.numel() == 8 + 80
    m = BlockTokenLM(tiny(block_lookback=3)).eval()
    cache = None
    for _ in range(20):
        cache = m(torch.randint(0, 97, (1, 16)), cache=cache, use_cache=True)["cache"]
    assert cache.t.numel() <= 8 + 4


def test_backward_and_loop_truncation():
    m = BlockTokenLM(tiny(n_loops=4, loop_start=1, loop_end=3, loop_backprop_last=2,
                          loop_input_injection="add", block_aux_loss_weight=0.1)).train()
    x = torch.randint(0, 97, (2, 33))
    out = m(x[:, :-1], targets=x[:, 1:])
    out["loss"].backward()
    assert out["aux_loss"] is not None
    assert all(p.grad is not None for n, p in m.named_parameters() if "loop_emb" not in n and "inject" not in n)


def test_generate():
    m = BlockTokenLM(tiny()).eval()
    g = m.generate(torch.randint(0, 97, (1, 7)), 20, temperature=0)
    assert g.shape == (1, 27)
    # greedy generation with cache must match recomputing from scratch
    full = m(g[:, :-1])["logits"].argmax(-1)
    assert torch.equal(full[0, 6:], g[0, 7:])


def test_bin_source(tmp_path):
    import numpy as np
    from btm.config import DataConfig
    from btm.data import make_batches

    docs = [np.arange(1, n + 1) for n in (50, 7, 120, 30)]
    flat = np.concatenate([np.append(d, 0) for d in docs]).astype(np.uint16)
    f = tmp_path / "train.bin"
    flat.tofile(f)
    for pack in ("concat", "within_doc"):
        cfg = DataConfig(source="bin", bin_files=[str(tmp_path / "*.bin")], bin_eval_files=[str(f)], pack=pack)
        x, ans = next(make_batches(cfg, None, 31, 4, "train", 0, 1000))
        assert x.shape == (4, 32) and ans is None
        if pack == "within_doc":  # windows never contain the separator
            assert (x != 0).all() and ((x[:, 1:] - x[:, :-1]) == 1).all()


def test_ablate_all_equals_sliding():
    """With every block token hidden, a block model computes exactly a sliding-window model."""
    blk = BlockTokenLM(tiny()).eval()
    sl = BlockTokenLM(tiny(attention="sliding")).eval()
    sl.load_state_dict(blk.state_dict(), strict=False)
    x = torch.randint(0, 97, (2, 40))
    blk.ablate = "all"
    a = blk(x)["logits"]
    blk.ablate = None
    assert torch.allclose(a, sl(x)["logits"], atol=1e-5)
    assert not torch.allclose(a, blk(x)["logits"], atol=1e-3)


@pytest.mark.parametrize("mode", ["all", "far", "swap"])
def test_ablation_chunked_equals_full(mode):
    m = BlockTokenLM(tiny()).eval()
    m.ablate = mode
    x = torch.randint(0, 97, (2, 48))
    full = m(x)["logits"]
    cache, outs = None, []
    for i in range(0, 48, 16):
        o = m(x[:, i:i + 16], cache=cache, use_cache=True)
        cache, _ = o["cache"], outs.append(o["logits"])
    assert torch.allclose(full, torch.cat(outs, 1), atol=1e-5)


def test_block_usage_metrics():
    from btm.evaluate import block_usage
    m = BlockTokenLM(tiny())
    batches = iter([(torch.randint(0, 97, (2, 41)), None) for _ in range(2)])
    r = block_usage(m, batches, 2, None, 4, torch.device("cpu"))
    for k in ["bu_loss", "bu_delta_no_blocks", "bu_delta_no_far_blocks", "bu_delta_swapped_blocks",
              "bu_attn_share", "bu_attn_share_far"]:
        assert k in r, k
    assert len(r["bu_attn_share_by_layer"]) == 4 and 0 <= r["bu_attn_share"] <= 1
    assert m.ablate is None and m.probe is None and m.training


def test_bin_list_file_and_hot_reload(tmp_path):
    """A .txt list file can be edited while training runs; the sampler picks the change up."""
    import numpy as np
    from btm.config import DataConfig
    from btm.data import bin_batches

    a = tmp_path / "a.bin"
    b = tmp_path / "b.bin"
    np.full(400, 7, dtype=np.uint16).tofile(a)
    np.full(1200, 9, dtype=np.uint16).tofile(b)
    lst = tmp_path / "mix.txt"
    lst.write_text("a.bin  # only a for now\n")
    cfg = DataConfig(source="bin", bin_files=[str(lst)], pack="concat", bin_reload_every=5)
    it = bin_batches(cfg, 15, 8, "train", 0)
    first = torch.cat([next(it) for _ in range(4)])
    assert (first == 7).all()
    import os, time
    lst.write_text("a.bin\nb.bin\n")
    os.utime(lst, (time.time() + 5, time.time() + 5))  # make sure the mtime changes
    later = torch.cat([next(it) for _ in range(40)])
    frac_b = (later[:, 0] == 9).float().mean().item()
    assert 0.6 < frac_b < 0.9  # b has 3x the tokens of a -> about 75% of windows


def test_token_losses(tmp_path):
    import numpy as np
    from btm.config import RunConfig
    from btm.tokenloss import token_losses

    f = tmp_path / "d.bin"
    np.random.default_rng(0).integers(1, 97, 3000).astype(np.uint16).tofile(f)
    dirs = []
    for name, att in [("blk", "block"), ("full", "full")]:
        cfg = RunConfig()
        cfg.model = tiny(attention=att)
        cfg.data.source, cfg.data.bin_files, cfg.data.bin_eval_files, cfg.data.pack = "bin", [str(f)], [str(f)], "concat"
        cfg.data.tokenizer = "bytes"
        cfg.train.seq_len = 64
        d = tmp_path / name
        d.mkdir()
        cfg.save(str(d / "config.json"))
        torch.save({"model": BlockTokenLM(cfg.model).state_dict(), "step": 5}, d / "ckpt.pt")
        dirs.append(str(d))
    r = token_losses(dirs, sample=1, n_tokens=48, ablate=True)
    assert len(r["tokens"]) == 49 and [s["name"] for s in r["series"]] == ["blk", "blk [blocks hidden]", "full"]
    assert all(len(s["loss"]) == 48 and len(s["pred"]) == 48 for s in r["series"])
    r2 = token_losses(dirs, sample=1, n_tokens=48, ablate=True)  # served from the cache
    assert r2["series"][0]["loss"] == r["series"][0]["loss"]


SPLIT_VARIANTS = [
    {},
    {"attention": "sliding"},
    {"summary_tokens_per_block": 2},
    {"block_lookback": 2},
    {"window": 6},                       # window not a multiple of block_size
    {"n_kv_heads": 2, "qk_norm": True},
    {"separate_block_mlp": True, "block_init": "mean"},
    {"n_loops": 2, "loop_start": 1, "loop_end": 3, "loop_input_injection": "add"},
]


@pytest.mark.parametrize("kw", SPLIT_VARIANTS)
@pytest.mark.parametrize("ablate", [None, "all", "far", "swap"])
def test_split_backend_equals_dense(kw, ablate):
    """attn_backend='split' must give the same logits and gradients as the dense mask."""
    torch.manual_seed(1)
    dense = BlockTokenLM(tiny(**kw))
    split = BlockTokenLM(tiny(attn_backend="split", **kw))
    split.load_state_dict(dense.state_dict())
    x = torch.randint(0, 97, (2, 48))
    y = torch.randint(0, 97, (2, 48))
    if ablate is not None:
        dense.ablate = split.ablate = ablate
    a, b = dense(x, targets=y), split(x, targets=y)
    lay = split._plan(48, 0, None, x.device, ablate if ablate in ("all", "far") else None)
    assert lay[7] is not None, "split path was not used"
    assert torch.allclose(a["logits"], b["logits"], atol=1e-5)
    a["loss"].backward()
    b["loss"].backward()
    for (n, pa), pb in zip(dense.named_parameters(), split.parameters()):
        if pa.grad is not None:
            assert torch.allclose(pa.grad, pb.grad, atol=1e-5), n


def test_split_backend_falls_back():
    """Shapes the split path can't chunk (or a cache) fall back to the masked path, same output."""
    dense = BlockTokenLM(tiny()).eval()
    split = BlockTokenLM(tiny(attn_backend="split")).eval()
    split.load_state_dict(dense.state_dict())
    x = torch.randint(0, 97, (1, 44))   # 44 is not a multiple of the chunk (8)
    assert torch.allclose(dense(x)["logits"], split(x)["logits"], atol=1e-5)
    out_d = dense(x[:, :24], use_cache=True)
    out_s = split(x[:, :24], use_cache=True)
    assert torch.allclose(dense(x[:, 24:40], cache=out_d["cache"])["logits"],
                          split(x[:, 24:40], cache=out_s["cache"])["logits"], atol=1e-5)


PATTERN_VARIANTS = [
    {"layer_pattern": "1N,2B,1N", "n_layers": 4},
    {"layer_pattern": "NBBN", "n_layers": 4, "summary_tokens_per_block": 2},
    {"layer_pattern": "1N,2B,1N", "n_layers": 4, "block_lookback": 2, "n_kv_heads": 2, "qk_norm": True},
    {"layer_pattern": "1N,2B,1N", "n_layers": 4, "block_init": "mean", "separate_block_mlp": True},
    {"layer_pattern": "1N,2B,1N", "n_layers": 4, "n_loops": 2, "loop_start": 1, "loop_end": 3},
    {"layer_pattern": "1N,2B,1N", "n_layers": 4, "last_token_sees_own_block": True},
]


@pytest.mark.parametrize("kw", PATTERN_VARIANTS)
def test_block_only_layers(kw):
    """Block-only layers: causal, chunked == full, and normal tokens really skip them."""
    torch.manual_seed(2)
    m = BlockTokenLM(tiny(**kw)).eval()
    assert [l.block_only for l in m.layers] == [t == "B" for t in m.cfg.layer_types]
    x = torch.randint(0, 97, (2, 40))
    base = m(x)["logits"]
    for j in (5, 17, 33):
        x2 = x.clone()
        x2[:, j] = (x2[:, j] + 1) % 97
        assert torch.allclose(m(x2)["logits"][:, :j], base[:, :j], atol=1e-5), j
    out, cache, parts = None, None, []
    for a in range(0, 40, 12):
        out = m(x[:, a:a + 12], cache=cache, use_cache=True)
        cache = out["cache"]
        parts.append(out["logits"])
    assert torch.allclose(torch.cat(parts, 1), base, atol=1e-4)


def test_block_only_layer_skips_normal_tokens():
    """Changing a block-only layer's weights must leave predictions for the first block unchanged
    (they see no completed block token), and must change later ones."""
    torch.manual_seed(3)
    m = BlockTokenLM(tiny(layer_pattern="1N,2B,1N", n_layers=4)).eval()
    x = torch.randint(0, 97, (1, 24))
    base = m(x)["logits"]
    with torch.no_grad():
        m.layers[1].mlp.down.weight.add_(0.5)
    new = m(x)["logits"]
    B = m.cfg.block_size
    assert torch.allclose(new[:, :B], base[:, :B], atol=1e-6)
    assert not torch.allclose(new[:, B:], base[:, B:], atol=1e-4)


def test_layer_pattern_parse_and_validate():
    from btm.config import parse_layer_pattern
    assert parse_layer_pattern("2N,1B,NB") == ["N", "N", "B", "N", "B"]
    assert tiny(layer_pattern="1N,2B", n_layers=4).validate()  # wrong length
    assert tiny(layer_pattern="1N,2B,1N", n_layers=4, attention="sliding").validate()
    assert not tiny(layer_pattern="1N,2B,1N", n_layers=4).validate()


def test_needle_eval_teacher_forced():
    """Needle scoring runs in one pass per trial and reports exact, per-digit and log-prob scores."""
    from btm.config import DataConfig
    from btm.data import load_tokenizer
    from btm.evaluate import needle_eval
    tok = load_tokenizer(DataConfig(tokenizer="bytes"))
    m = BlockTokenLM(tiny(vocab_size=max(260, getattr(tok, "vocab_size", 260)), window=16, block_size=4))
    filler = tok.encode("lorem ipsum dolor sit amet " * 40)
    r = needle_eval(m, tok, filler, [128, 256], [0.1, 0.9], 2, torch.device("cpu"))
    for L in (128, 256):
        for d in (0.1, 0.9):
            assert 0 <= r[f"needle_{L}_{d}"] <= r[f"needle_digit_{L}_{d}"] <= 1
            assert r[f"needle_lp_{L}_{d}"] <= 0
    assert {"nh_avg", "nh_digit_avg", "nh_lp_avg"} <= set(r)
    assert m.training  # restored


def test_last_token_sees_own_block_mask():
    """With the option on, only the last token of each block gains its own block token as a key."""
    from btm.model import attention_allowed, make_layout
    off, on = tiny(), tiny(last_token_sees_own_block=True)
    lay = make_layout(24, 0, off, "cpu")
    t, b = lay.t, lay.is_block
    m_off = attention_allowed(t[:, None], b[:, None], t[None, :], b[None, :], off)
    m_on = attention_allowed(t[:, None], b[:, None], t[None, :], b[None, :], on)
    diff = (m_on & ~m_off).nonzero().tolist()
    assert not (m_off & ~m_on).any()
    B = off.block_size
    expect = [[int(lay.normal_pos[e]), int(lay.normal_pos[e]) + 1] for e in range(B - 1, 24, B)]
    assert diff == expect


def test_last_token_sees_own_block_uses_it():
    """The prediction at a block's last token now depends on its block token; earlier ones don't."""
    torch.manual_seed(4)
    m = BlockTokenLM(tiny(last_token_sees_own_block=True, layer_pattern="1N,2B,1N", n_layers=4)).eval()
    x = torch.randint(0, 97, (1, 24))
    base = m(x)["logits"]
    with torch.no_grad():
        m.layers[1].mlp.down.weight.add_(0.5)
    new = m(x)["logits"]
    B = m.cfg.block_size
    assert torch.allclose(new[:, :B - 1], base[:, :B - 1], atol=1e-6)
    assert not torch.allclose(new[:, B - 1], base[:, B - 1], atol=1e-4)


def test_last_token_sees_own_block_generate_matches_full():
    """Greedy generation with the cache gives the same tokens as re-running the full sequence."""
    torch.manual_seed(5)
    m = BlockTokenLM(tiny(last_token_sees_own_block=True)).eval()
    x = torch.randint(0, 97, (1, 10))
    out = m.generate(x, 14, temperature=0)
    seq = x
    for _ in range(14):
        nxt = m(seq)["logits"][:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], 1)
    assert torch.equal(out, seq)

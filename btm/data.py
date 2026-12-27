"""Tokenizer + data streams. Every stream yields LongTensor batches of shape [batch, seq_len + 1]."""
from __future__ import annotations

import glob
import os
import queue
import random
import threading
from typing import Iterator

import numpy as np
import torch

from .config import DataConfig


# ---------------------------------------------------------------------------------------
# Tokenizers
# ---------------------------------------------------------------------------------------


class ByteTokenizer:
    """Offline fallback: UTF-8 bytes, id 256 = end of document."""

    vocab_size = 257
    eos_token_id = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8", errors="replace"))

    def decode(self, ids) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class HFTokenizer:
    def __init__(self, name: str):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.vocab_size = len(self.tok)
        self.eos_token_id = self.tok.eos_token_id if self.tok.eos_token_id is not None else 0

    def encode(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids))


def load_tokenizer(cfg: DataConfig):
    if cfg.source == "synthetic":
        return None
    return ByteTokenizer() if cfg.tokenizer == "bytes" else HFTokenizer(cfg.tokenizer)


# ---------------------------------------------------------------------------------------
# Text documents
# ---------------------------------------------------------------------------------------


def iter_documents(cfg: DataConfig, split: str, seed: int) -> Iterator[str]:
    if cfg.source == "text":
        files = sorted(glob.glob(cfg.text_glob))
        if not files:
            raise FileNotFoundError(f"no files match {cfg.text_glob}")
        # last file (or 5%) is held out for evaluation
        n_eval = max(1, len(files) // 20) if len(files) > 1 else 0
        files = files[-n_eval:] if (split == "eval" and n_eval) else files[: len(files) - n_eval] or files
        rng = random.Random(seed)
        while True:
            rng.shuffle(files)
            for f in files:
                with open(f, encoding="utf-8", errors="replace") as fh:
                    yield fh.read()
    elif cfg.source == "hf":
        from datasets import load_dataset

        sp = cfg.hf_split if split == "train" else cfg.hf_eval_split
        epoch = 0
        while True:
            ds = load_dataset(cfg.hf_dataset, cfg.hf_config, split=sp, streaming=True)
            if split == "train":
                ds = ds.shuffle(seed=seed + epoch, buffer_size=1000)
            for ex in ds:
                yield ex[cfg.hf_text_field]
            epoch += 1
    else:
        raise ValueError(cfg.source)


def text_batches(cfg: DataConfig, tok, seq_len: int, batch_size: int, split: str, seed: int):
    """Pack tokenised documents into [batch, seq_len+1] windows."""
    need = seq_len + 1
    docs = iter_documents(cfg, split, seed)
    buf: list[int] = []
    rows: list[list[int]] = []
    for text in docs:
        ids = tok.encode(text) + [tok.eos_token_id]
        if cfg.pack == "within_doc":
            for i in range(0, len(ids) - need + 1, need):
                rows.append(ids[i:i + need])
        else:
            buf.extend(ids)
            while len(buf) >= need:
                rows.append(buf[:need])
                buf = buf[need:]
        while len(rows) >= batch_size:
            yield torch.tensor(rows[:batch_size], dtype=torch.long)
            rows = rows[batch_size:]


# ---------------------------------------------------------------------------------------
# Synthetic long-range tasks (no tokenizer, no download)
# ---------------------------------------------------------------------------------------

N_SPECIAL = 4  # ids 0..3 reserved: 0 = pad, 1 = separator / query marker, 2 = key marker


def synthetic_example(task: str, seq_len: int, vocab: int, rng: torch.Generator):
    """Returns (tokens [seq_len+1], answer_mask [seq_len]) where answer_mask marks
    target positions that can only be predicted with long-range memory."""
    n = seq_len + 1
    lo = N_SPECIAL
    if task == "copy":
        half = (n - 1) // 2
        r = torch.randint(lo, vocab, (half,), generator=rng)
        x = torch.cat([r, torch.tensor([1]), r, torch.randint(lo, vocab, (n - 2 * half - 1,), generator=rng)])
        ans = torch.zeros(seq_len, dtype=torch.bool)
        ans[half: 2 * half] = True  # targets of positions half.. predict the copied tokens
        return x[:n], ans
    if task == "recall":
        # haystack of random tokens with key/value pairs "2 k v" scattered in it;
        # the last 4*q tokens are queries "1 k -> v".
        q = 8
        x = torch.randint(lo, vocab, (n,), generator=rng)
        body = n - 3 * q - 1
        keys = torch.randperm(vocab - lo, generator=rng)[:q] + lo
        vals = torch.randint(lo, vocab, (q,), generator=rng)
        slots = torch.randperm(body // 3, generator=rng)[:q] * 3
        for k, v, s in zip(keys, vals, slots):
            x[s], x[s + 1], x[s + 2] = 2, k, v
        ans = torch.zeros(seq_len, dtype=torch.bool)
        order = torch.randperm(q, generator=rng)
        p = body
        for j in order:
            x[p], x[p + 1], x[p + 2] = 1, keys[j], vals[j]
            ans[p + 1] = True  # position p+1 (the key) must predict the value
            p += 3
        return x, ans
    raise ValueError(task)


def synthetic_batches(task: str, seq_len: int, batch_size: int, vocab: int, seed: int):
    rng = torch.Generator().manual_seed(seed)
    while True:
        xs, ms = zip(*(synthetic_example(task, seq_len, vocab, rng) for _ in range(batch_size)))
        yield torch.stack(xs), torch.stack(ms)


# ---------------------------------------------------------------------------------------
# Pre-tokenized .bin files (flat arrays of token ids, documents separated by an EOS id)
# ---------------------------------------------------------------------------------------


def local_path(p: str) -> str:
    """Windows paths ("C:/..." or "C:\\...") become /mnt/c/... under Linux/WSL, so the same configs
    and data lists work on both sides. Other paths are returned unchanged."""
    if os.name != "nt" and len(p) > 2 and p[1] == ":" and p[0].isalpha() and p[2] in "/\\":
        return "/mnt/" + p[0].lower() + "/" + p[3:].replace("\\", "/")
    return p


def _list_file_entries(path: str) -> list[str]:
    """A .txt list file: one .bin path or glob per line; '#' comments; relative to the list file."""
    base = os.path.dirname(os.path.abspath(path))
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = local_path(line.split("#", 1)[0].strip())
            if line:
                out.append(line if os.path.isabs(line) else os.path.join(base, line))
    return out


def _expand(patterns) -> list[str]:
    files = []
    for p in map(local_path, patterns):
        if p.lower().endswith(".txt"):
            files += _expand(_list_file_entries(p))
            continue
        hits = sorted(glob.glob(p))
        files += hits if hits else [p]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f"bin files not found: {missing}")
    return files


# Messages for the training log (train.py writes them to metrics.jsonl as "event" records so the
# dashboard can mark the step where the data changed).
EVENTS: list = []


def _data_signature(pats) -> tuple:
    """Changes when a list file is edited, a glob matches new files, or a .bin file grows."""
    lists = tuple((p, os.path.getmtime(p)) for p in map(local_path, pats) if p.lower().endswith(".txt") and os.path.exists(p))
    files = _expand(pats)
    return lists, tuple((f, os.path.getsize(f)) for f in files)


def bin_batches(cfg: DataConfig, seq_len: int, batch_size: int, split: str, seed: int):
    """Random windows of seq_len+1 tokens from memory-mapped .bin files.

    pack="concat": windows anywhere in the token stream (documents joined by their EOS).
    pack="within_doc": windows inside single documents that are long enough.
    Files are sampled in proportion to their size (in tokens), so every token is equally likely.

    Entries may be .bin paths, globs, or .txt list files (one path/glob per line). During
    training the list is re-checked every `bin_reload_every` batches: editing a list file or
    dropping a new .bin into a globbed folder changes the data mix without a restart."""
    pats = cfg.bin_eval_files if split == "eval" else cfg.bin_files
    if not pats:
        raise ValueError(f"data.bin_files{'/bin_eval_files' if split == 'eval' else ''} is empty")
    need = seq_len + 1
    rng = np.random.default_rng(seed)

    def load(files):
        arrs = [np.memmap(f, dtype=np.dtype(cfg.bin_dtype), mode="r") for f in files]
        starts_per = None
        if cfg.pack == "within_doc":
            starts_per = []  # per file: (doc_start, doc_len) of documents with len >= need
            for a in arrs:
                ends = np.flatnonzero(np.asarray(a) == cfg.bin_eos)
                st = np.concatenate([[0], ends[:-1] + 1]) if len(ends) else np.array([0])
                ln = (np.append(ends, len(a) - 1)[: len(st)] + 1) - st
                keep = ln >= need
                st, ln = st[keep], ln[keep]
                nw = (ln - need + 1).astype(float)  # windows per document
                starts_per.append((st, ln, nw / nw.sum() if nw.sum() else nw))
            w = np.array([int(l.sum()) for _, l, _ in starts_per], dtype=float)
            if w.sum() == 0:
                raise ValueError(f"no document is >= {need} tokens; use pack='concat' or a shorter seq_len")
        else:
            w = np.array([max(0, len(a) - need) for a in arrs], dtype=float)
            if w.sum() == 0:
                raise ValueError("bin files are shorter than one window")
        return arrs, starts_per, w / w.sum()

    sig = _data_signature(pats)
    arrs, starts_per, w = load(_expand(pats))
    every = cfg.bin_reload_every if split == "train" else 0
    n = 0
    while True:
        n += 1
        if every and n % every == 0:
            try:
                new_sig = _data_signature(pats)
                if new_sig != sig:
                    files = _expand(pats)
                    arrs, starts_per, w = load(files)
                    sig = new_sig
                    total = sum(len(a) for a in arrs)
                    msg = (f"data changed: {len(files)} files, {total / 1e6:.0f}M tokens (" +
                           ", ".join(f"{os.path.basename(f)} {p:.0%}" for f, p in zip(files, w)) + ")")
                    print(msg, flush=True)
                    EVENTS.append(msg)
            except Exception as e:  # keep training on the old mix if the new one is broken
                print(f"data: reload failed, keeping the current files ({e})", flush=True)
        rows = []
        for fi in rng.choice(len(arrs), size=batch_size, p=w):
            a = arrs[fi]
            if cfg.pack == "within_doc":
                st, ln, pd = starts_per[fi]
                d = rng.choice(len(st), p=pd)  # documents in proportion to how many windows they hold
                o = st[d] + rng.integers(ln[d] - need + 1)
            else:
                o = rng.integers(len(a) - need + 1)
            rows.append(np.asarray(a[o:o + need], dtype=np.int64))
        yield torch.from_numpy(np.stack(rows))


def make_batches(cfg: DataConfig, tok, seq_len: int, batch_size: int, split: str, seed: int, vocab: int):
    """Yields (tokens [b, seq_len+1], answer_mask [b, seq_len] or None)."""
    if cfg.source == "synthetic":
        yield from synthetic_batches(cfg.synthetic_task, seq_len, batch_size, vocab,
                                     seed + (0 if split == "train" else 10_000))
    elif cfg.source == "bin":
        for b in bin_batches(cfg, seq_len, batch_size, split, seed if split == "train" else 1234):
            yield b, None
    else:
        for b in text_batches(cfg, tok, seq_len, batch_size, split, seed if split == "train" else 1234):
            yield b, None


def prefetch(it, depth: int = 4, pin: bool = False):
    """Run a batch iterator in a background thread so the GPU never waits for data.

    Yields the same items as `it`; tensors are pinned for fast async copies when pin=True."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    END = object()

    def work():
        try:
            for item in it:
                if pin:
                    item = tuple(x.pin_memory() if isinstance(x, torch.Tensor) else x for x in item)
                q.put(item)
        except Exception as e:  # surface errors in the consumer
            q.put(e)
        q.put(END)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = q.get()
        if item is END:
            return
        if isinstance(item, Exception):
            raise item
        yield item

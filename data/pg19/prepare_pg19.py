"""Tokenize PG-19 books (emozilla/pg19 parquet mirror) into uint16 .bin files with the SmolLM2 tokenizer.

Format (same as the Invisible_reasoning data): each book's token ids followed by EOS id 0.
train.bin is capped at ~300M tokens; validation.bin holds the whole validation split.
Runs on CPU with 2 threads so it doesn't disturb GPU training.
"""
import os
os.environ.setdefault("RAYON_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
import json, sys, time
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

OUT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(OUT, "_raw")
REPO = "emozilla/pg19"
CAP = 300_000_000
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
assert len(tok) <= 65535

files = sorted(f.rfilename for f in HfApi().dataset_info(REPO).siblings if f.rfilename.endswith(".parquet"))
stats = {}


def run(split, shards, out_name, cap=None):
    path = os.path.join(OUT, out_name)
    n_tok, lens, dl = 0, [], 0
    t0 = time.time()
    with open(path, "wb") as fh:
        for sh in shards:
            local = hf_hub_download(REPO, sh, repo_type="dataset", local_dir=RAW)
            dl += os.path.getsize(local)
            tbl = pq.read_table(local, columns=["text"])
            texts = tbl.column("text").to_pylist()
            for i in range(0, len(texts), 8):
                for ids in tok(texts[i:i + 8], add_special_tokens=False)["input_ids"]:
                    arr = np.asarray(ids + [0], dtype=np.uint16)
                    arr.tofile(fh)
                    n_tok += len(arr)
                    lens.append(len(arr))
                if cap and n_tok >= cap:
                    break
            print(f"{split}: {sh} done, {len(lens)} books, {n_tok/1e6:.1f}M tokens, {time.time()-t0:.0f}s", flush=True)
            os.remove(local)
            if cap and n_tok >= cap:
                break
    ln = np.array(lens)
    stats[split] = {"file": out_name, "books": int(len(ln)), "tokens": int(n_tok), "download_mb": round(dl / 1e6),
                    "disk_mb": round(os.path.getsize(path) / 1e6), "median_book_tokens": int(np.median(ln)),
                    "mean_book_tokens": int(ln.mean()), "min_book_tokens": int(ln.min()), "max_book_tokens": int(ln.max())}
    print(json.dumps(stats[split]), flush=True)


run("validation", [f for f in files if "/validation-" in f], "validation.bin")
run("train", [f for f in files if "/train-" in f], "train.bin", cap=CAP)
json.dump(stats, open(os.path.join(OUT, "meta.json"), "w"), indent=2)
print("DONE", flush=True)

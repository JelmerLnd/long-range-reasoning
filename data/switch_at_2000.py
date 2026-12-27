"""Switch full_attn_compare to the book mix at step 2000, mirroring what block_b8 got.

Polls runs/full_attn_compare/metrics.jsonl every 30 s. Once a train record with step >= 2000
appears, it overwrites full_compare_train.txt / full_compare_eval.txt with the contents of
train_mix.txt / eval_mix.txt. The run reloads its data within 100 batches and logs a
"data changed" event (drawn as a "new data" line in the dashboard). Then this script exits.
Log: data/switch_at_2000.log
"""
import json
import os
import shutil
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
METRICS = os.path.join(ROOT, "runs", "full_attn_compare", "metrics.jsonl")
LOG = os.path.join(HERE, "switch_at_2000.log")
SWITCH_STEP = 2000


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def reached():
    if not os.path.exists(METRICS):
        return False
    with open(METRICS, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") == "train" and r.get("step", 0) >= SWITCH_STEP:
                return True
    return False


log(f"watching {METRICS} for step >= {SWITCH_STEP}")
while not reached():
    time.sleep(30)
for src, dst in (("train_mix.txt", "full_compare_train.txt"), ("eval_mix.txt", "full_compare_eval.txt")):
    tmp = os.path.join(HERE, dst + ".tmp")
    shutil.copyfile(os.path.join(HERE, src), tmp)
    os.replace(tmp, os.path.join(HERE, dst))  # atomic swap, so the run never reads a half-written list
log("step reached: switched full_compare_train.txt / full_compare_eval.txt to the book mix; exiting")

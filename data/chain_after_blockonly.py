"""Resume the paused SmolLM block run once smol135m_blockonly_b4 has finished.

Polls runs/smol135m_blockonly_b4/metrics.jsonl every 60 s. When it holds a "done" record, it calls
POST /api/runs/smol135m_block_mix/resume on the dashboard (WSL runner, same launch_config, from
its checkpoint) and exits. Skips the resume if smol135m_block_mix already has a "done" record.
If the dashboard isn't reachable, or the server says a run is still running, it retries every minute.
After that, chain_after_block.py starts smol135m_full_mix when the block run is done.
Log: data/chain_after_blockonly.log
"""
import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WAIT_FOR = os.path.join(ROOT, "runs", "smol135m_blockonly_b4", "metrics.jsonl")
NAME = "smol135m_block_mix"
LOG = os.path.join(HERE, "chain_after_blockonly.log")


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def done(path):
    if not os.path.exists(path):
        return False
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                if json.loads(line).get("kind") == "done":
                    return True
            except ValueError:
                pass
    return False


log(f"waiting for 'done' in {WAIT_FOR}")
while not done(WAIT_FOR):
    time.sleep(60)
log("block-only run done; resuming " + NAME)
time.sleep(30)  # let the finished run's process exit and free the GPU
if done(os.path.join(ROOT, "runs", NAME, "metrics.jsonl")):
    log(f"{NAME} already finished; not resuming")
else:
    while True:
        try:
            req = urllib.request.Request(f"http://127.0.0.1:8765/api/runs/{NAME}/resume", data=b"{}",
                                         headers={"Content-Type": "application/json"})
            log("resume response: " + urllib.request.urlopen(req, timeout=30).read().decode())
            break
        except Exception as e:  # dashboard down or a run still marked running: retry
            log(f"resume failed ({e}); retrying in 60 s")
            time.sleep(60)
log("exiting")

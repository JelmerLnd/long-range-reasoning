"""Start smol135m_blockonly_b4 once the plain SmolLM-135M baseline (smol135m_full_mix) has finished.

Polls runs/smol135m_full_mix/metrics.jsonl every 60 s. When it holds a "done" record, launches
configs/smol135m_blockonly_b4.json through the dashboard (POST /api/launch, name smol135m_blockonly_b4,
runner wsl) and exits. If the baseline stops early (no "done"), it keeps waiting, so a later
Resume still chains. If the dashboard isn't reachable it retries every minute.
Log: data/chain_after_full.log
"""
import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
METRICS = os.path.join(ROOT, "runs", "smol135m_full_mix", "metrics.jsonl")
CONFIG = os.path.join(ROOT, "configs", "smol135m_blockonly_b4.json")
NAME = "smol135m_blockonly_b4"
LOG = os.path.join(HERE, "chain_after_full.log")


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def done():
    if not os.path.exists(METRICS):
        return False
    with open(METRICS, encoding="utf-8") as f:
        for line in f:
            try:
                if json.loads(line).get("kind") == "done":
                    return True
            except ValueError:
                pass
    return False


log(f"waiting for 'done' in {METRICS}")
while not done():
    time.sleep(60)
log("baseline done; launching " + NAME)
if os.path.exists(os.path.join(ROOT, "runs", NAME, "metrics.jsonl")):
    log(f"runs/{NAME} already has metrics; not launching again")
else:
    with open(CONFIG, encoding="utf-8") as f:
        cfg = json.load(f)
    body = json.dumps({"name": NAME, "runner": "wsl", "config": cfg}).encode()
    while True:
        try:
            req = urllib.request.Request("http://127.0.0.1:8765/api/launch", data=body,
                                         headers={"Content-Type": "application/json"})
            log("launch response: " + urllib.request.urlopen(req, timeout=30).read().decode())
            break
        except Exception as e:  # dashboard down: retry
            log(f"launch failed ({e}); retrying in 60 s")
            time.sleep(60)
log("exiting")

"""Resume the paused plain SmolLM-135M run (smol135m_full_mix) once smol135m_1n3b_b4 has finished.

Polls every 30 s. When runs/smol135m_1n3b_b4/metrics.jsonl holds a "done" record AND the dashboard
no longer reports that run as running, it POSTs /api/runs/smol135m_full_mix/resume (same as the
Resume button: --resume in WSL) and exits. Retries if the dashboard is unreachable.
Log: data/chain_after_1n3b.log
"""
import json, os, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WAIT = "smol135m_1n3b_b4"
NEXT = "smol135m_full_mix"
METRICS = os.path.join(ROOT, "runs", WAIT, "metrics.jsonl")
LOG = os.path.join(HERE, "chain_after_1n3b.log")
API = "http://127.0.0.1:8765/api/"


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def done():
    with open(METRICS, encoding="utf-8") as f:
        lines = f.read().strip().splitlines()
    return bool(lines) and json.loads(lines[-1]).get("kind") == "done"


def status(name):
    runs = json.loads(urllib.request.urlopen(API + "runs", timeout=30).read())
    runs = runs.get("runs", runs) if isinstance(runs, dict) else runs
    return next((r.get("status") for r in runs if r.get("name") == name), None)


log(f"waiting for {WAIT} to finish; then resuming {NEXT} (status now: {status(WAIT)} / {status(NEXT)})")
while True:
    try:
        if done() and status(WAIT) != "running":
            break
    except Exception as e:
        log(f"check failed ({e}); retrying")
    time.sleep(30)
time.sleep(20)  # let the process release the GPU
while True:
    try:
        if status(NEXT) == "running":
            log(f"{NEXT} already running; not resuming again")
            break
        req = urllib.request.Request(API + f"runs/{NEXT}/resume", data=b"{}", headers={"Content-Type": "application/json"})
        log("resume response: " + urllib.request.urlopen(req, timeout=30).read().decode())
        break
    except Exception as e:
        log(f"resume failed ({e}); retrying in 60 s")
        time.sleep(60)
log("exiting")

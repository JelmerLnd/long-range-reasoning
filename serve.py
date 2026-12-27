"""Local dashboard server: configure models, launch training runs and watch them.

    python serve.py [--port 8765] [--host 127.0.0.1]

Then open http://localhost:8765 . Runs are written to runs/<name>/ and are ordinary
train.py runs, so you can also start them from the command line and watch them here.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
DASH = ROOT / "dashboard" / "index.html"
NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
PROCS: dict[str, subprocess.Popen] = {}
# Runs can also train inside WSL (Linux: torch.compile and flex attention work there without extra tools).
WSL_DISTRO = os.environ.get("BTM_WSL_DISTRO", "Ubuntu-22.04")
WSL_PYTHON = os.environ.get("BTM_WSL_PYTHON", "~/btm-venv/bin/python")


def start_training(name: str, resume: bool = False) -> subprocess.Popen:
    """Start train.py for runs/<name>/launch_config.json, on Windows or in WSL (runs/<name>/runner.txt)."""
    run_dir = RUNS / name
    rf = run_dir / "runner.txt"
    runner = rf.read_text().strip() if rf.exists() else "local"
    args = ["train.py", "--config", f"runs/{name}/launch_config.json"] + (["--resume"] if resume else [])
    log = open(run_dir / "stdout.log", "a")
    if runner == "wsl":
        cmd = ["wsl", "-d", WSL_DISTRO, "--cd", str(ROOT), "--", "bash", "-lc", "exec " + WSL_PYTHON + " " + " ".join(args)]
    else:
        cmd = [sys.executable] + args
    return subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def run_status(name: str) -> str:
    p = PROCS.get(name)
    if p is not None and p.poll() is None:
        return "running"
    mf = RUNS / name / "metrics.jsonl"
    if mf.exists():
        lines = mf.read_text().strip().splitlines()
        if lines and json.loads(lines[-1]).get("kind") == "done":
            return "done"
    if p is not None:
        return f"exited ({p.returncode})"
    return "stopped"


def read_metrics(name: str) -> list:
    mf = RUNS / name / "metrics.jsonl"
    if not mf.exists():
        return []
    out = []
    for line in mf.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


class Handler(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _name(self, part):
        return part if NAME_RE.match(part) and (RUNS / part).is_dir() else None

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            body = DASH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/runs.js":
            body = (DASH.parent / "runs.js").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/ping":
            self._json({"ok": True})
        elif path == "/api/runs":
            RUNS.mkdir(exist_ok=True)
            runs = sorted((d for d in RUNS.iterdir() if d.is_dir()), key=lambda d: -d.stat().st_mtime)
            self._json([{"name": d.name, "status": run_status(d.name)} for d in runs])
        elif (m := re.match(r"^/api/runs/([^/]+)/(metrics|config|log)$", path)) and self._name(m.group(1)):
            name = m.group(1)
            if m.group(2) == "metrics":
                self._json(read_metrics(name))
            elif m.group(2) == "log":
                lf = RUNS / name / "stdout.log"
                tail = ""
                if lf.exists():
                    tail = lf.read_bytes()[-6000:].decode("utf-8", errors="replace")
                self._json({"tail": tail})
            else:
                cf = RUNS / name / "config.json"
                if not cf.exists():
                    cf = RUNS / name / "launch_config.json"
                self._json(json.loads(cf.read_text()) if cf.exists() else {})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        path = self.path.split("?")[0]
        n = int(self.headers.get("Content-Length") or 0)
        data = json.loads(self.rfile.read(n) or b"{}")
        if path == "/api/launch":
            name = str(data.get("name", ""))
            if not NAME_RE.match(name):
                return self._json({"error": "bad run name"}, 400)
            if run_status(name) == "running":
                return self._json({"error": "a run with that name is running"}, 409)
            cfg = data.get("config") or {}
            run_dir = RUNS / name
            run_dir.mkdir(parents=True, exist_ok=True)
            cfg.setdefault("train", {})["out_dir"] = f"runs/{name}"  # relative: works on Windows and in WSL
            cfg_path = run_dir / "launch_config.json"
            cfg_path.write_text(json.dumps(cfg, indent=2))
            (run_dir / "runner.txt").write_text("wsl" if data.get("runner") == "wsl" else "local")
            PROCS[name] = start_training(name)
            return self._json({"ok": True})
        if path == "/api/tokenloss":
            names = [n for n in data.get("runs", []) if isinstance(n, str) and self._name(n)][:6]
            if not names:
                return self._json({"error": "pick at least one run"}, 400)
            cmd = [sys.executable, "-m", "btm.tokenloss", "--runs", *[str(RUNS / n) for n in names],
                   "--sample", str(int(data.get("sample", 0))), "--split", "train" if data.get("split") == "train" else "eval",
                   "--tokens", str(max(16, min(8192, int(data.get("tokens", 1024))))),
                   "--device", "cuda" if data.get("device") == "cuda" else "cpu"] + (["--ablate"] if data.get("ablate") else [])
            try:
                r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900)
            except subprocess.TimeoutExpired:
                return self._json({"error": "timed out"}, 500)
            if r.returncode != 0:
                return self._json({"error": (r.stderr or r.stdout)[-1500:]}, 500)
            return self._json(json.loads(r.stdout.strip().splitlines()[-1]))
        if (m := re.match(r"^/api/runs/([^/]+)/resume$", path)) and self._name(m.group(1)):
            name = m.group(1)
            run_dir = RUNS / name
            cfg_path = run_dir / "launch_config.json"
            if run_status(name) == "running":
                return self._json({"error": "that run is still running"}, 409)
            if not cfg_path.exists() or not (run_dir / "ckpt.pt").exists():
                return self._json({"error": "no launch_config.json or ckpt.pt to resume from"}, 400)
            PROCS[name] = start_training(name, resume=True)
            return self._json({"ok": True})
        if (m := re.match(r"^/api/runs/([^/]+)/stop$", path)) and self._name(m.group(1)):
            # first click: ask train.py to save a checkpoint and exit at the end of the current step;
            # a second click while that is pending stops the process at once
            name = m.group(1)
            p, sf = PROCS.get(name), RUNS / name / "STOP"
            if p is not None and p.poll() is None and sf.exists():
                p.terminate()
                sf.unlink(missing_ok=True)
                return self._json({"ok": True, "forced": True})
            sf.write_text("stop")
            return self._json({"ok": True})
        self._json({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    os.chdir(ROOT)
    print(f"dashboard on http://{a.host}:{a.port}")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

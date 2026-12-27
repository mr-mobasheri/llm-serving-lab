"""Run the offline lab in one terminal. Only children of this run are stopped."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

from cupti_metrics import KEYS, STATE, fresh_metrics

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "monitoring/state/logs"
PYTHON = str(ROOT / ".venv/bin/python")
GRAFANA = ROOT / "monitoring/runtime/grafana-13.2.2"
PROM = ROOT / "monitoring/runtime/prometheus-3.13.7.linux-amd64/prometheus"
PORTS = {"exporter": 9116, "prometheus": 9090, "grafana": 3000, "vllm": 8000}
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def commands(max_num_seqs):
    return {
        "cupti": ["bash", "scripts/cupti_live.sh", "--non-interactive"],
        "exporter": [PYTHON, "-u", "scripts/lab_exporter.py"],
        "prometheus": [str(PROM), "--config.file=monitoring/prometheus.yml",
                       "--storage.tsdb.path=monitoring/state/prometheus", "--web.listen-address=127.0.0.1:9090"],
        "grafana": [str(GRAFANA / "bin/grafana"), "server", "--homepath", str(GRAFANA),
                    "--config", str(ROOT / "monitoring/grafana.ini")],
        "vllm": [PYTHON, ".venv/bin/vllm", "serve", "downloads/model/Qwen2.5-0.5B-Instruct",
                 "--served-model-name", "qwen-demo", "--dtype", "bfloat16", "--max-model-len", "1024",
                 "--max-num-seqs", str(max_num_seqs), "--max-num-batched-tokens", "1024",
                 "--gpu-memory-utilization", "0.75", "--enforce-eager", "--host", "127.0.0.1", "--port", "8000"],
    }


def fetch(service, path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{PORTS[service]}{path}",
                                 data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with HTTP.open(req, timeout=2) as res:
        return res.read().decode()


def ready(name):
    try:
        if name == "cupti":
            return bool(fresh_metrics())
        if name == "exporter":
            return "lab_host_cpu_percent " in fetch(name, "/metrics")
        if name == "prometheus":
            return "ready" in fetch(name, "/-/ready").lower()
        if name == "grafana":
            return json.loads(fetch(name, "/api/health"))["database"] == "ok"
        if name == "vllm":
            return any(m["id"] == "qwen-demo" for m in json.loads(fetch(name, "/v1/models"))["data"])
        if name == "panels":
            panels = json.loads(fetch("grafana", "/api/dashboards/uid/qwen-live"))["dashboard"]["panels"]
            queries = [dict(p["targets"][0], refId=str(p["id"]), instant=True, range=False,
                            intervalMs=1000, maxDataPoints=30) for p in panels if p["id"] in (30, 31)]
            now = int(time.time()*1000)
            response = json.loads(fetch("grafana", "/api/ds/query",
                                  {"queries": queries, "from": str(now-10000), "to": str(now)}))["results"]
            metrics = fetch("exporter", "/metrics")
            return (bool(fresh_metrics()) and all("\n"+k+" " in metrics for k in KEYS)
                    and all(response[key]["frames"][0]["data"]["values"][1][-1] is not None
                            for key in ("30", "31")))
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False


def occupied(name):
    if name == "cupti":
        with STATE.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False
    with socket.socket() as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1", PORTS[name])) == 0


def check_children(children):
    for name, proc in children.items():
        if proc.poll() is not None:
            raise RuntimeError(f"{name} exited ({proc.returncode}). See {LOGS}/stack-{name}.log")


def wait_ready(name, timeout, children):
    deadline = time.monotonic() + timeout
    while True:
        check_children(children)
        if ready(name):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{name} did not become ready. Check {LOGS} and port conflicts.")
        time.sleep(0.5)


def stop(children):
    for name, proc in reversed(list(children.items())):
        if proc.poll() is not None:
            continue
        print("Stopping", name)
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30 if name == "vllm" else 8)
        except ProcessLookupError:
            pass
        except subprocess.TimeoutExpired:
            print(f"{name} PID {proc.pid} still shutting down. Inspect logs before retrying.", file=sys.stderr)


def run(args, children, lock):
    specs = commands(args.max_num_seqs)
    if args.monitoring_only:
        del specs["vllm"]
    if args.no_cupti:
        del specs["cupti"]
    for name, cmd in specs.items():
        if occupied(name):
            wait_ready(name, 10, children)
            print(f"{name}: already running, unchanged" +
                  (" (existing profile preserved, verify max_num_seqs separately)" if name == "vllm" else ""))
            continue
        if name == "cupti":
            if not os.access(ROOT / "monitoring/state/cupti-live", os.X_OK):
                raise RuntimeError("Run bash scripts/build_cupti.sh first.")
            print("CUPTI needs temporary sudo. Only the native sampler will run as root.")
            subprocess.run(["sudo", "-v"], check=True)
        if name == "vllm":
            print("Starting local Qwen with max_num_seqs", args.max_num_seqs)
        env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1")
        with (LOGS / f"stack-{name}.log").open("ab") as log:
            children[name] = subprocess.Popen(cmd, cwd=ROOT, env=env, process_group=0,
                                              stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        wait_ready(name, 240 if name == "vllm" else 30, children)
        print(f"{name}: ready, PID {children[name].pid}")
    if not args.no_cupti:
        wait_ready("panels", 20, children)
        print("Grafana: both CUPTI panels have live data.")
    fcntl.flock(lock, fcntl.LOCK_UN)
    print("http://127.0.0.1:3000/d/qwen-live/qwen-live?from=now-2m&to=now&refresh=2s")
    if not children:
        print("No new services started.")
        return
    print("Ctrl+C stops only services started here.")
    previous = True
    while children:
        time.sleep(3)
        for name, proc in list(children.items()):
            if proc.poll() is not None:
                print(f"WARNING: {name} stopped ({proc.returncode}). See {LOGS}/stack-{name}.log")
                del children[name]
        if not args.no_cupti:
            current = ready("cupti")
            if current != previous:
                print("CUPTI samples resumed." if current else "WARNING: CUPTI samples are stale.")
                previous = current


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("up", "status"))
    parser.add_argument("--max-num-seqs", type=int, choices=(4,32,64), default=4)
    parser.add_argument("--monitoring-only", action="store_true", help="Leave vLLM alone")
    parser.add_argument("--no-cupti", action="store_true", help="Skip starting and checking the profiler")
    args = parser.parse_args()
    if os.geteuid() == 0:
        raise SystemExit("Run the stack as your regular user.")
    if args.action == "status":
        for name in (*commands(args.max_num_seqs), "panels"):
            print(f"{name}: {'ready' if ready(name) else 'not ready'}")
        return
    LOGS.mkdir(exist_ok=True, parents=True)
    children = {}
    def interrupted(*_):
        raise KeyboardInterrupt
    with (LOGS / "stack.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Stack supervisor already running. Use status.")
        for sig in (signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, interrupted)
        try:
            run(args, children, lock)
        except KeyboardInterrupt:
            print("Stopping this run.")
        except (OSError, RuntimeError, subprocess.CalledProcessError) as err:
            raise SystemExit(str(err))
        finally:
            stop(children)


if __name__ == "__main__":
    main()

"""Local read-only telemetry for the vLLM demo. Run with the project .venv."""
import csv
import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil
from cupti_metrics import exposition

STATE = Path(__file__).resolve().parents[1] / "monitoring/state/load-test-live.json"
latest = {}
GPU_KEYS = ["gpu_percent", "gpu_temp_c", "vram_used_mib", "vram_free_mib", "thermal_slowdown"]
FIELDS = "utilization.gpu,temperature.gpu,memory.used,memory.free,clocks_event_reasons.hw_thermal_slowdown"


def collect():
    global latest
    psutil.cpu_percent()
    while True:
        time.sleep(0.9)
        mem = psutil.virtual_memory()
        sample = dict(timestamp=time.time(), cpu_percent=psutil.cpu_percent(), ram_percent=mem.percent,
                      ram_used_gib=(mem.total-mem.available)/2**30, ram_available_gib=mem.available/2**30)
        try:
            output = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu="+FIELDS,
                                              "--format=csv,noheader,nounits"], text=True, timeout=2)
            for key, raw in zip(GPU_KEYS, next(csv.reader([output.strip()], skipinitialspace=True))):
                if raw in ("Active", "Not Active"):
                    sample[key] = int(raw == "Active")
                else:
                    try:
                        sample[key] = float(raw)
                    except ValueError:
                        pass
        except (OSError, subprocess.SubprocessError):
            pass
        latest = sample


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        sample = dict(latest)
        if self.path == "/sample":
            content = json.dumps(sample)
            mime = "application/json"
        elif self.path == "/metrics":
            metrics = {"lab_host_"+k: v for k,v in sample.items() if k != "timestamp"}
            try:
                state = json.loads(STATE.read_text())
                metrics.update({"lab_bench_"+k: v for k,v in state.items() if k != "heartbeat"})
                if time.time()-state["heartbeat"] > 5:
                    metrics["lab_bench_target"] = 0
            except FileNotFoundError:
                pass
            content = "".join(f"{key} {value}\n" for key,value in metrics.items())
            content += exposition()
            mime = "text/plain; version=0.0.4"
        else:
            self.send_error(404)
            return
        body = content.encode()
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", 9116), Handler)
    threading.Thread(target=collect, daemon=True).start()
    server.serve_forever()

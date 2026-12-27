"""Bridge complete, fresh CUPTI batches from a local pipe to lab_exporter."""
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

STATE = Path(__file__).resolve().parents[1] / "monitoring/state/cupti-live.json"
KEYS = ("lab_cupti_sm_active_percent", "lab_cupti_tensor_active_percent",
        "lab_cupti_dram_throughput_percent")
DESCRIPTIONS = (
    "SM cycles with a warp in flight relative to sustained peak, percent.",
    "Tensor pipeline active cycles relative to sustained peak, percent.",
    "GPU DRAM throughput relative to sustained peak, percent.",
)


def exposition():
    values = fresh_metrics()
    if not values:
        return ""
    return "".join(f"# HELP {name} {help_text}\n# TYPE {name} gauge\n{name} {values[name]}\n"
                   for name, help_text in zip(KEYS, DESCRIPTIONS, strict=True))


def parse_batch(lines):
    batch = {}
    for expected, line in zip(KEYS, lines, strict=True):
        name, raw = line.split()
        value = float(raw)
        if name != expected or not math.isfinite(value):
            raise ValueError("Invalid CUPTI batch")
        batch[name] = value
    return batch


def fresh_metrics():
    try:
        sample = json.loads(STATE.read_text())
        if 0 <= time.time() - sample["finished"] <= 5:
            values = {key: float(sample[key]) for key in KEYS}
            if all(map(math.isfinite, values.values())):
                return values
    except (OSError, KeyError, ValueError, TypeError, OverflowError):
        pass
    return {}


def run():
    if os.geteuid() == 0:
        raise SystemExit("Run the bridge as a normal user. Only the probe needs sudo.")
    with STATE.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for first in sys.stdin:
                batch = parse_batch([first, sys.stdin.readline(), sys.stdin.readline()])
                with tempfile.NamedTemporaryFile(mode="w", dir=STATE.parent, delete=False) as tmp:
                    json.dump(dict(batch, finished=time.time()), tmp)
                os.replace(tmp.name, STATE)
                print("  ".join(f"{key}={value:g}%" for key, value in batch.items()), flush=True)
        finally:
            STATE.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        run()
    except KeyboardInterrupt:
        pass

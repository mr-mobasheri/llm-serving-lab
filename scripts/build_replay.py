"""Build the standalone class replay strictly from archived observations."""
import csv
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENG = ROOT / "experiments"
SERIAL, BATCH, SLO, CAP = (ENG / name for name in (
    "01-serial", "02-batching", "03-slo", "04-capacity/slots-64"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


def check(ok, context):
    if not ok:
        raise ValueError(f"Inconsistent or missing replay data in {context}")


def grafana(folder, ref, run):
    source = folder / "grafana.json"
    frames = read(source)["result"]["results"][ref]["frames"]
    check(len(frames) == 1, source)
    times, values = frames[0]["data"]["values"]
    result = []
    for stamp, value in zip(times, values, strict=True):
        t = stamp / 1000 - run["wall_start"]
        if 0 <= t <= run["duration"] and value is not None:
            result.append([t, value])
    check(result and all(a[0] < b[0] for a, b in zip(result, result[1:])), source)
    return result


def capture(path, capacity=False):
    run = read(path)
    length = run["duration"]
    events = sorted(run["records"], key=lambda r: r["start"] + r["e2e"])
    count = 128 if capacity else 32
    check(len(events) == run["server_completed"] == count, path)
    check(run["slo_ms"] == {"ttft": 1000, "tpot": 20}, path)
    for r in events:
        check(not r["error"] and r["input_tokens"] == 256 and r["output_tokens"] == 128, path)
        check(r["good"] == (r["ttft"] <= 1 and r["tpot"] <= .020), path)
    passed = sum(r["good"] for r in events)
    check(isclose(passed / length, run["goodput"]), path)
    ends = [r["start"] - run["monotonic_start"] + r["e2e"] for r in events]
    check(0 < ends[0] <= ends[-1] <= length, path)
    src = run if capacity else read(path.with_name(path.stem + "-samples.json"))
    samples = src["service"]
    times = [s["elapsed"] for s in samples]
    check(0 <= times[0] and times[-1] <= length and all(a < b for a, b in zip(times, times[1:])), path)
    item = dict(c=run["level"], duration=length, start=run["wall_start"],
                path=path.relative_to(ROOT).as_posix(), passed=passed, goodput=passed / length,
                throughput=sum(r["output_tokens"] for r in events) / length)
    if capacity:
        # Only evaluate cumulative rates at observed timestamps and the recorded run end.
        item["tpot"] = [[t, r["tpot"] * 1000] for t, r in zip(ends, events)]
        item["rates"] = []
        n = good = 0
        for t in times + [length]:
            while n < count and ends[n] <= t:
                good += events[n]["good"]
                n += 1
            if n:
                item["rates"].append([t, n / t, good / t])
        check(n == count and good == passed, path)
    else:
        item["queue"] = [[s["elapsed"], s["num_requests_running"], s["num_requests_waiting"]]
                         for s in samples]
        item["done"] = [[t, i] for i, t in enumerate(ends, 1)]
        if item["c"] <= 4:
            item["output"] = grafana(BATCH, "7A", run)
        if item["c"] == 1:
            check(item["output"] == grafana(SERIAL, "3A", run), path)
        if item["c"] >= 4:
            item["success"] = grafana(SLO, "13A", run)
            item["good"] = grafana(SLO, "13B", run)
    return item


def collect():
    regular = {}
    for c, folder in [(1, SERIAL), (2, BATCH), (4, BATCH), (8, SLO), (32, SLO)]:
        path = folder / f"c{c:02}.json"
        item = capture(path)
        check(item["c"] == c, path)
        regular[c] = item
    for row in rows(BATCH / "iterations.csv"):
        item = regular[int(row["concurrency"])]
        check(item["start"] == float(row["start_epoch"]), row["source"])
        check(isclose(item["throughput"], float(row["output_tokens_per_s"])), row["source"])
        item["iteration"] = float(row["output_tokens_per_engine_iteration"])
    for row in rows(BATCH / "classroom-decode.csv"):
        regular[int(row["concurrency"])]["dram"] = float(row["dram_token_index"])
    for c in (1, 2, 4):
        check("iteration" in regular[c] and "dram" in regular[c], BATCH)
    blocks = rows(SERIAL / "blocks.csv")
    check(len(blocks) == 4, SERIAL)
    for i, row in enumerate(blocks):
        end = regular[1]["done"][8*i+7][0]
        start = regular[1]["done"][8*i-1][0] if i else 0
        check(isclose(8*128/(end-start), float(row["output_tok_s"])), row)
    capacity = {}
    for path in sorted(CAP.rglob("r*-c*.json")):
        rep, level = path.stem.split("-")
        item = capture(path, capacity=True)
        group = capacity.setdefault(int(level[1:]), {})
        check(item["c"] == int(level[1:]) and rep not in group, path)
        group[rep] = item
    table = rows(CAP / "comparison.csv")
    check(len(table) == len(capacity) == 17, CAP)
    for row in table:
        group = capacity[int(row["clients"])]
        check(set(group) == {"r1", "r2", "r3"}, row["clients"])
        duration = sum(r["duration"] for r in group.values())
        passed = sum(r["passed"] for r in group.values())
        for key, actual in [("duration_s", duration), ("slo_passes", passed),
                            ("slo_pct", 100*passed/384), ("goodput_req_s", passed/duration),
                            ("output_tok_s", 384*128/duration)]:
            check(isclose(actual, float(row[key])), (row["clients"], key))
        group["summary"] = dict(throughput=float(row["output_tok_s"]),
                                pct=float(row["slo_pct"]), goodput=float(row["goodput_req_s"]))
    return dict(runs=regular, capacity=capacity, blocks=[float(b["output_tok_s"]) for b in blocks])


if __name__ == "__main__":
    data = json.dumps(collect(), separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    check(template.count("@DATA@") == 1, "template")
    output = ROOT / "presentation/replay.html"
    output.write_text(template.replace("@DATA@", data), encoding="utf-8")
    print(f"{output.name}: 56 captures, 6688 requests, {output.stat().st_size:,} bytes")

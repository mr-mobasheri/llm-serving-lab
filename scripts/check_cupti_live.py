"""Optional short BF16 load test. Requires a live sampler and local Grafana."""
import json
import os
import time
import urllib.request

from cupti_metrics import fresh_metrics

if os.geteuid() == 0:
    raise SystemExit("Run this test as your normal user.")

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
base = "http://127.0.0.1:3000/api/"


def request(path, payload=None):
    req = urllib.request.Request(base + path, headers={"Content-Type": "application/json"},
                                 data=json.dumps(payload).encode() if payload else None)
    with opener.open(req, timeout=4) as response:
        return json.load(response)


def read_panels():
    now = int(time.time() * 1000)
    result = request("ds/query", {"queries": queries, "from": str(now-10000), "to": str(now)})
    values = {}
    for key in ("DRAM", "Tensor"):
        response = result["results"][key]
        if response.get("error"):
            raise SystemExit(response["error"])
        for frame in response.get("frames", []):
            columns = frame["data"]["values"]
            if len(columns) == 2 and columns[1] and columns[1][-1] is not None:
                values[key] = float(columns[1][-1])
    if len(values) != 2 or not fresh_metrics():
        raise SystemExit("Missing live CUPTI data. Check sampler, lab-host and Grafana.")
    print("Grafana: DRAM={DRAM:.6g}%  Tensor={Tensor:.6g}%".format(**values), flush=True)
    return values


if not fresh_metrics():
    raise SystemExit("Start bash scripts/cupti_live.sh and wait for two batches before testing.")
panels = {p["id"]: p for p in request("dashboards/uid/qwen-live")["dashboard"]["panels"]}
queries = [dict(refId=key, datasource=panels[pid]["datasource"], instant=True, range=False,
                expr=panels[pid]["targets"][0]["expr"], intervalMs=1000, maxDataPoints=100)
           for key, pid in (("DRAM", 30), ("Tensor", 31))]
before = read_panels()
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA BF16 unavailable.")
if torch.cuda.mem_get_info()[0] < 512 * 1024**2:
    raise SystemExit("Insufficient GPU headroom for this optional check.")
a, b = [torch.randn((2048, 2048), device="cuda:0", dtype=torch.bfloat16) for _ in range(2)]
out = torch.empty_like(a)
torch.mm(a, b, out=out)
torch.cuda.synchronize()
print("Starting 8 seconds of BF16 matrix multiplication. No vLLM requests.", flush=True)
end = time.monotonic() + 8
samples = []
while time.monotonic() < end:
    until = min(end, time.monotonic()+1)
    while time.monotonic() < until:
        for _ in range(8):
            torch.mm(a, b, out=out)
        torch.cuda.synchronize()
    samples.append(read_panels())
for key, baseline in before.items():
    peak = max(sample[key] for sample in samples)
    print(f"{key}: before={baseline:.6g}%  highest observed={peak:.6g}%")
if any(max(s[k] for s in samples) <= v for k, v in before.items()):
    raise SystemExit("Inconclusive: both counters did not clearly rise above the initial reading.")
print("Both Grafana queries returned higher values during GPU work.")

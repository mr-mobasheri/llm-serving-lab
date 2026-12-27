"""Generate the compact classroom dashboard without modifying Qwen Live."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
dst = root / "monitoring/dashboards/qwen-class.json"
source = dict(type="prometheus", uid="prom-local")
panels = []


def row(title, y):
    panels.append(dict(type="row", title=title, id=len(panels)+1, panels=[], collapsed=False,
                       gridPos=dict(x=0,y=y,h=1,w=24)))


def panel(title, x, y, w, unit, queries, info="", ceil=None, soft=None, decimals=None):
    custom = dict(spanNulls=False, lineWidth=2, fillOpacity=7, showPoints="never")
    defaults = dict(unit=unit,min=0,custom=custom,decimals=2 if unit in ("percent","suffix: req/s") else 0)
    if decimals is not None:
        defaults["decimals"] = decimals
    if ceil:
        defaults["max"]=ceil
    if soft:
        custom["axisSoftMax"]=soft
    targets = [dict(refId=chr(65+i), expr=expr, legendFormat=label, datasource=source, range=True, instant=False)
               for i,(label,expr) in enumerate(queries)]
    panels.append(dict(type="timeseries",title=title,id=len(panels)+1,description=info,
        datasource=source,targets=targets,fieldConfig=dict(defaults=defaults,overrides=[]),
        options=dict(legend=dict(displayMode="list",placement="bottom",showLegend=True,calcs=[]),
                     tooltip=dict(mode="multi")),gridPos=dict(x=x,y=y,h=8,w=w)))


def live(key):
    # Hold the last completed result briefly so the final count is visible after a short run.
    return "lab_bench_demo_"+key+" and on() (max_over_time(lab_bench_target[5s]) > 0)"


model = '{model_name="qwen-demo"}'
speed = [('Output', 'sum(rate(vllm:generation_tokens_total'+model+'[5s]))')]
active = ("Active","vllm:num_requests_running"+model)
waiting = ("Waiting","vllm:num_requests_waiting"+model)
row("01   /   Serial requests     ·     32 requests, one at a time", 0)
panel("Completed requests",0,1,8,"short",[("Completed",live("done"))],"Resets per level. Includes all attempts.",32)
panel("Output tokens / s",8,1,8,"suffix: tok/s",speed,"Five-second moving rate.")
panel("GPU busy",16,1,8,"percent",[("GPU","lab_host_gpu_percent")],"Time busy, not a core count.",100)
row("02   /   Batching     ·     1 → 2 → 4",9)
panel("Active requests",0,10,8,"short",[active],soft=4)
panel("Output tokens / s",16,10,8,"suffix: tok/s",speed,"Five-second moving rate.")
# IDs 8 and 9 belong to retired classroom panels. Keep existing links stable.
row("03   /   Queue and SLO     ·     4 → 8 → 32",18)
panel("Active and waiting",0,19,6,"short",[active,waiting])
panel("TTFT P95",6,19,6,"ms",[("P95",live("ttft_p95_ms")),("1 s", "vector(1000)")],
      "Client P95 of completed successful requests in this level. The SLO tests each request.")
panel("Throughput and goodput",12,19,6,"suffix: req/s",[("Success",live("success_rate")),("Good",live("goodput"))],
      "Cumulative completed requests per elapsed second in the current level. The lines coincide if all pass.")
panel("Meeting both SLOs",18,19,6,"percent",[("Pass",live("slo_pct")),("Target","vector(95)")],
      "TTFT ≤ 1000 ms and TPOT ≤ 20 ms per completed attempt. Target ≥ 95%.",100)
# Append before sorting to preserve all original panel IDs and saved links.
iteration_rate = 'sum(rate(vllm:iteration_tokens_total_count'+model+'[5s]))'
panel("Tokens per Iteration",8,10,8,"short",
      [("Output / step",speed[0][1]+" / ("+iteration_rate+" > 0)")],
      "Generated tokens per engine iteration over 5 s. Includes mixed prefill/decode steps. "
      "No point when idle. This is not a GPU core count.",soft=4,decimals=2)
for p in panels:
    if p["id"]>=8:
        p["id"]+=2
panels.sort(key=lambda p: (p["gridPos"]["y"], p["gridPos"]["x"]))
dashboard=dict(uid="qwen-class",title="Qwen · Classroom",schemaVersion=39,version=3,panels=panels,
               time={"from":"now-3m","to":"now"},refresh="2s",timezone="browser",graphTooltip=1)
dst.write_text(json.dumps(dashboard,ensure_ascii=False,indent=2)+"\n")

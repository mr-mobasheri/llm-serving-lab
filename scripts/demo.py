"""Experiments 01–03, max_num_seqs=4. Each invocation saves new data without restarting any service."""
import argparse
import asyncio
import fcntl
import json
import random
import shutil
import time
from datetime import datetime

import aiohttp
import psutil

import stack
from cupti_metrics import STATE as CUPTI
from load_test import ROOT, STATE, MODEL, SLO, batch, save, host_sample

STEPS = {"1": ("01-serial", [1]), "2": ("02-batching", [2, 4]), "3": ("03-slo", [8, 32])}


def profile():
    expected = stack.commands(4)["vllm"]
    for p in psutil.process_iter(["cmdline"]):
        cmd = p.info["cmdline"] or []
        if "serve" not in cmd or "--port" not in cmd or "8000" not in cmd:
            continue
        if cmd[cmd.index("serve"):] == expected[expected.index("serve"):]:
            return cmd
    raise SystemExit("Cannot verify the exact 4-slot command. Check stack.py status and vLLM arguments.")


def observer(folder, level):
    service, gpu = [], []
    def observe(elapsed, counters, rows, live):
        if counters is not None:
            service.append(dict(elapsed=elapsed, **counters))
            try:
                sample = json.loads(CUPTI.read_text())
                if (not gpu or gpu[-1]["finished"] != sample["finished"]) and 0 <= time.time()-sample["finished"] <= 5:
                    gpu.append(sample)
            except (OSError, ValueError, KeyError):
                pass
        good = sum(r["good"] for r in rows)
        ok = [r for r in rows if not r["error"]]
        for k in list(live):
            if k.startswith("demo_"):
                del live[k]
        live.update(demo_concurrency=level, demo_done=len(rows), demo_good=good)
        if rows:
            live.update(demo_slo_pct=100*good/len(rows), demo_goodput=good/elapsed,
                        demo_success_rate=len(ok)/elapsed)
        if ok:
            ttfts = sorted(r["ttft"]*1000 for r in ok)
            pos = (len(ttfts)-1)*.95
            i = int(pos)
            live["demo_ttft_p95_ms"] = ttfts[i]+(pos-i)*(ttfts[min(i+1,len(ok)-1)]-ttfts[i])
        if counters is None:
            save(folder/f"c{level:02d}-samples.json", dict(service=service,cupti=gpu))
    return observe


async def run(which):
    cmd = profile()
    for name in ("vllm", "exporter", "prometheus", "grafana", "cupti", "panels"):
        if not stack.ready(name):
            raise SystemExit(f"{name} unavailable. Check scripts/stack.py status.")
    out = ROOT/"runs"/datetime.now().strftime("demo-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    print("Results:", out, flush=True)
    live = json.loads(STATE.read_text()) if STATE.exists() else dict.fromkeys(
        ["good_total", "success_total", "finished_total", "error_total"], 0)
    rng = random.Random(4050)
    prompts = [[rng.randrange(1000,20000) for _ in range(256)] for _ in range(36)]
    assert len({tuple(p[:16]) for p in prompts}) == 36
    history = {}
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as client:
        save(out/"baseline.json", [await host_sample(client)])
        await batch(client, prompts[-4:], 4, out/"warmup.json", live, False)
        for step in (STEPS if which=="all" else [which]):
            label, levels = STEPS[step]
            folder = out/label
            folder.mkdir(parents=True)
            ref = {"2":1,"3":4}.get(step)
            for name in ("warmup.json","baseline.json"):
                shutil.copyfile(out/name, folder/name)
            if ref in history:
                for path in history[ref].glob(f"c{ref:02d}*.json"):
                    shutil.copyfile(path, folder/path.name)
            save(folder/"settings.json", dict(step=step,model=MODEL,command=cmd,seed=4050,requests_per_level=32,
                levels=levels,reference_level=ref if ref in history else None,repeats=1,input_tokens=256,
                output_tokens=128,temperature=0,ignore_eos=True,stream=True,slo_ms=SLO,slo_target_percent=95,
                prefix_isolation="unique salt per batch",clock="Unix seconds + perf_counter",warmup_requests=4))
            for level in levels:
                print(f"Experiment {step}, clients={level}, 6 s gap", flush=True)
                await asyncio.sleep(6)
                if not stack.ready("cupti"):
                    raise RuntimeError("CUPTI stopped. Partial data retained.")
                await batch(client, prompts[:32], level, folder/f"c{level:02d}.json",live,
                            observer=observer(folder,level))
                history[level] = folder
    print("Done:", out, flush=True)
    print("Build CSVs and offline charts: python3 scripts/report_demo.py", out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["1","2","3","all"])
    args=parser.parse_args()
    with (STATE.parent/"load-test.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        asyncio.run(run(args.step))

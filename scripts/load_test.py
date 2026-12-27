"""Reproduce the fixed-shape, closed-loop serving benchmark without restarting vLLM."""
import argparse
import asyncio
import fcntl
import json
import random
import time
import uuid
from datetime import datetime
from pathlib import Path

import aiohttp
from vllm.benchmarks.serve import calculate_metrics, SampleRequest
from vllm.benchmarks.lib.endpoint_request_func import RequestFuncOutput

from bench_concurrency import BASE, MODEL, ROOT, metrics

SLO = {"ttft": 1000, "tpot": 20}  # milliseconds
STATE = ROOT / "monitoring/state/load-test-live.json"
ORDER = ((1, 2, 4, 8, 16, 32), (32, 16, 8, 4, 2, 1), (8, 1, 32, 2, 16, 4))
HOST = "http://127.0.0.1:9116/sample"


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(path)


async def host_sample(client):
    async with client.get(HOST) as response:
        response.raise_for_status()
        data = await response.json()
    if time.time() - data.get("timestamp", 0) > 5:
        raise RuntimeError("Host sampler stale")
    if data.get("thermal_slowdown"):
        raise RuntimeError("NVIDIA hardware thermal slowdown reported")
    return data


async def request(client, prompt, salt):
    payload = dict(model=MODEL, prompt=prompt, max_tokens=128, temperature=0,
                   stream=True, stream_options={"include_usage": True}, ignore_eos=True, cache_salt=salt)
    start = time.perf_counter()
    first = last = None
    usage = {}
    finished = None
    done = False
    error = ""
    try:
        async with client.post(BASE+"/v1/completions", json=payload) as response:
            if response.status != 200:
                error = f"http_{response.status}"
            else:
                async for line in response.content:
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        done = True
                        break
                    event = json.loads(data)
                    if "error" in event:
                        error = "server_stream_error"
                        break
                    for choice in event.get("choices", []):
                        if choice.get("text"):
                            last = time.perf_counter()
                            if first is None:
                                first = last
                        if choice.get("finish_reason"):
                            finished = choice["finish_reason"]
                    if event.get("usage"):
                        usage = event["usage"]
                if not error and not (done and first and finished=="length" and
                        usage.get("prompt_tokens")==256 and usage.get("completion_tokens")==128):
                    error = "incomplete_or_wrong_length"
    except asyncio.TimeoutError:
        error = "timeout"
    except (aiohttp.ClientError, OSError):
        error = "connection_or_stream"
    except (ValueError, KeyError):
        error = "malformed_stream"
    end = time.perf_counter()
    ttft = first-start if first is not None else None
    tpot = (last-first)/127 if not error else None
    return dict(start=start, e2e=end-start, ttft=ttft, tpot=tpot,
                last_token=last-start if last is not None else None, error=error,
                input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"),
                good=not error and ttft<=SLO["ttft"]/1000 and tpot<=SLO["tpot"]/1000)


async def batch(client, prompts, level, path, live, measured=True, observer=None):
    before = await metrics(client)
    if before["num_requests_running"] or before["num_requests_waiting"]:
        raise RuntimeError("Server already serving requests before batch")
    salt = uuid.uuid4().hex
    wall_start = time.time()
    start = time.perf_counter()
    records, queue, host = [], [], []
    iterator = iter(enumerate(prompts))
    if observer is None:
        for key in list(live):
            if key.startswith("demo_"):
                del live[key]
    live["target"] = level if measured else 0

    async def worker():
        for i,prompt in iterator:
            row = await request(client, prompt, salt)
            records.append(dict(row, index=i))
            if measured:
                live["finished_total"] += 1
                live["success_total"] += int(not row["error"])
                live["error_total"] += int(bool(row["error"]))
                live["good_total"] += int(row["good"])
                if row["error"]:
                    live[row["error"]+"_total"] = live.get(row["error"]+"_total", 0)+1
            if row["error"].startswith("http_5"):
                raise RuntimeError("Server returned "+row["error"])

    async def monitor():
        while True:
            data = await metrics(client)
            queue.append([time.perf_counter()-start,data["num_requests_running"],data["num_requests_waiting"]])
            h = await host_sample(client)
            if not host or h["timestamp"] != host[-1]["timestamp"]:
                host.append(h)
            if observer:
                observer(time.perf_counter()-start, data, records, live)
            live["heartbeat"] = time.time()
            save(STATE, live)
            await asyncio.sleep(.2)

    watch = asyncio.create_task(monitor())
    workers = [asyncio.create_task(worker()) for _ in range(level)]
    work = asyncio.gather(*workers)
    try:
        done,_ = await asyncio.wait([work,watch], return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        duration = time.perf_counter()-start
        watch.cancel()
        for task in workers:
            task.cancel()
        await asyncio.gather(watch, work, *workers, return_exceptions=True)
        if observer:
            observer(duration, None, records, live)
        live.update(target=0, heartbeat=time.time())
        save(STATE, live)
        save(path, dict(level=level, duration=duration, records=records, host=host, queue=queue, slo_ms=SLO,
                        wall_start=wall_start, monotonic_start=start, before=before))
    after = await metrics(client)
    # Use vLLM's Goodput implementation on the measured per-request TTFT and
    # last-token latency. E2E in the report also includes the terminal SSE frame.
    outputs = [RequestFuncOutput(success=not r["error"], start_time=r["start"],
               latency=r["last_token"] or 0, ttft=r["ttft"] or 0, output_tokens=r["output_tokens"] or 0,
               prompt_len=256, error=r["error"]) for r in records]
    native,_ = calculate_metrics([SampleRequest(prompt="",prompt_len=256,expected_output_len=128)]*len(outputs),
                                 outputs,duration,None,[50,95],SLO)
    good=sum(r["good"] for r in records)
    assert abs(native.request_goodput-good/duration)<1e-8
    data=json.loads(path.read_text())
    data.update(after=after, goodput=native.request_goodput, prefix_hit_tokens=after["prefix_cache_hits_total"]-before["prefix_cache_hits_total"],
                server_completed=after["request_success_total"]-before["request_success_total"])
    save(path,data)
    print(path.stem, f'{native.completed}/{len(prompts)} successful; {native.output_throughput:.1f} tok/s; {good} within SLO',flush=True)
    if native.completed != data["server_completed"] or data["prefix_hit_tokens"]:
        raise RuntimeError("Overlapping traffic or unexpected prefix reuse: inspect "+str(path))


async def main(args):
    import psutil,stack
    cmd=stack.commands(args.max_num_seqs)['vllm']
    if not any((p.info["cmdline"] or [])[1:]==cmd[1:] for p in psutil.process_iter(["cmdline"])):
        raise SystemExit("Verify the running server and max_num_seqs before recording results.")
    folder=ROOT/"runs"/f"04-slots-{args.max_num_seqs:02d}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    folder.mkdir(parents=True)
    print("Results:",folder,flush=True)
    rng=random.Random(4050)
    prompts=[[rng.randrange(1000,20000) for _ in range(256)] for _ in range(args.requests+4)]
    assert len({tuple(p[:16]) for p in prompts})==len(prompts)
    live=json.loads(STATE.read_text()) if STATE.exists() else dict.fromkeys(
        ["good_total","success_total","finished_total","error_total"],0)
    live.update(target=0,heartbeat=time.time())
    save(STATE,live)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as client:
        baseline=[]
        for _ in range(6):
            baseline.append(await host_sample(client))
            await asyncio.sleep(1)
        save(folder/"baseline.json",baseline)
        save(folder/"settings.json",dict(experiment=4,requests=args.requests,repeats=args.repeats,level=args.level,model=MODEL,
             input_tokens=256,output_tokens=128,seed=4050,slo_ms=SLO,order=ORDER,
             model_precision="BF16",max_model_len=1024,max_num_seqs=args.max_num_seqs,max_num_batched_tokens=1024,
             gpu_memory_utilization=.75,enforce_eager=True))
        await batch(client,prompts[-4:],4,folder/"warmup.json",live,False)
        for i in range(args.repeats):
            for level in ([args.level] if args.level else ORDER[i%len(ORDER)]):
                await batch(client,prompts[:args.requests],level,folder/f"r{i+1}-c{level:02d}.json",live)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-num-seqs",type=int,choices=(4,32),required=True)
    parser.add_argument("--level",type=int,choices=ORDER[0])
    parser.add_argument("--requests",type=int,default=128)
    parser.add_argument("--repeats",type=int,default=3)
    args=parser.parse_args()
    if min(args.requests,args.repeats)<1 or args.requests<(args.level or 32):
        parser.error("Use positive repeats and enough requests to reach requested concurrency")
    with (STATE.parent/"load-test.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        asyncio.run(main(args))

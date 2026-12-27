"""Measure the local Qwen server using the vLLM 0.11.0 streaming benchmark."""
import asyncio
import contextlib
import json
import random
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer
from vllm.benchmarks.datasets import SampleRequest
from vllm.benchmarks.serve import benchmark

BASE = "http://127.0.0.1:8000"
ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen-demo"
ORDER = ((1, 4, 8, 16, 32), (32, 16, 8, 4, 1), (8, 1, 32, 4, 16))
N = 64
METRIC = re.compile(r'^vllm:(num_requests_running|num_requests_waiting|prefix_cache_hits_total|request_success_total|generation_tokens_total|iteration_tokens_total_count|kv_cache_usage_perc|num_preemptions_total)\{([^}]+)\} ([\d.eE+-]+)$', re.M)


async def metrics(client):
    async with client.get(BASE + "/metrics") as response:
        response.raise_for_status()
        result = {}
        for name, labels, value in METRIC.findall(await response.text()):
            if 'model_name="qwen-demo"' in labels:
                result[name] = result.get(name, 0) + float(value)
        return result


async def sample_queue(client, samples, origin):
    while True:
        values = await metrics(client)
        samples.append([round(time.monotonic() - origin, 4),
                        int(values["num_requests_running"]), int(values["num_requests_waiting"])])
        await asyncio.sleep(.2)


async def run_batch(client, tokenizer, prompts, concurrency, filename):
    before = await metrics(client)
    samples = []
    monitor = asyncio.create_task(sample_queue(client, samples, time.monotonic()))
    try:
        # Distinct first blocks within the batch; a fresh salt isolates each run
        # while allowing the interactive server to retain its ordinary cache.
        with filename.with_suffix(".log").open("w") as log, contextlib.redirect_stdout(log):
            data = await benchmark(endpoint_type="openai", api_url=BASE + "/v1/completions",
                base_url=BASE, model_id=MODEL, model_name=MODEL, tokenizer=tokenizer,
                input_requests=prompts, logprobs=None, request_rate=float("inf"),
                burstiness=1.0, disable_tqdm=True, profile=False,
                selected_percentile_metrics=["ttft", "tpot"], selected_percentiles=[50, 95],
                ignore_eos=True, goodput_config_dict={}, max_concurrency=concurrency,
                lora_modules=None, extra_headers=None, extra_body={"cache_salt": uuid.uuid4().hex},
                ready_check_timeout_sec=0)
    finally:
        monitor.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await monitor
    after = await metrics(client)
    data.update(concurrency=concurrency, queue_samples=samples,
                prefix_hit_tokens=after["prefix_cache_hits_total"]-before["prefix_cache_hits_total"],
                server_completed=after["request_success_total"]-before["request_success_total"])
    filename.write_text(json.dumps(data))
    assert data["completed"] == len(prompts) and all(n == 128 for n in data["output_lens"]), filename
    assert samples and not any(data["errors"]), filename
    print(filename.stem, "n", data["completed"], "p95_ms", round(data["p95_ttft_ms"], 1),
          "tok/s", round(data["output_throughput"], 1), "queue_max", max(s[2] for s in samples),
          "hits", data["prefix_hit_tokens"], "server_completed", data["server_completed"], flush=True)


async def main():
    directory = ROOT / "runs" / datetime.now().strftime("concurrency-%Y%m%d-%H%M%S")
    directory.mkdir(parents=True)
    print("Results:", directory, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(ROOT / "downloads/model/Qwen2.5-0.5B-Instruct", local_files_only=True)
    rng = random.Random(4050)
    # The local completions API accepts IDs directly; no text re-tokenization.
    prompts = [SampleRequest(prompt=[rng.randrange(1000, 20000) for _ in range(256)],
                             prompt_len=256, expected_output_len=128) for _ in range(N + 4)]
    assert len({tuple(p.prompt[:16]) for p in prompts}) == len(prompts)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as client:
        await run_batch(client, tokenizer, prompts[N:], 4, directory / "warmup.json")
        for repeat, levels in enumerate(ORDER, 1):
            for level in levels:
                await run_batch(client, tokenizer, prompts[:N], level,
                                directory / f"r{repeat}-c{level:02d}.json")


if __name__ == "__main__":
    asyncio.run(main())

# 01 · Serial requests

**Does sending more requests in sequence increase generation speed?** One client sends 32 requests. It waits for the full response before sending the next one. This establishes the baseline for batching.

![Completed requests and output rate during the serial run](presentation.png)

## What happened

Each response contained 128 output tokens. We divided the completion timeline into four groups of eight. Each group produced 1,024 tokens.

| Requests | Elapsed time (s) | Output tokens/s |
|---|---:|---:|
| 1–8 | 8.164 | 125.4 |
| 9–16 | 8.198 | 124.9 |
| 17–24 | 8.181 | 125.2 |
| 25–32 | 8.212 | 124.7 |

The run produced **4,096 tokens in 32.76 seconds**, or **125.05 tokens/s**. P95 TTFT was 23.4 ms and P95 TPOT was 8.02 ms. All 32 requests met both deadlines.

The completed-request count keeps rising because it accumulates work. The rate stays nearly flat because only one request is available at a time. This pattern gives the scheduler no opportunity to batch two clients. It cannot establish the GPU's hardware limit or prove a memory bottleneck.

## Inspect or repeat

Open [Grafana Archive 01](http://127.0.0.1:3000/d/qwen-archive-01/archive-01-serial) after [setup](../../docs/grafana.md). Compare **Completed requests** with **Output tokens / s**. The Grafana rate uses a five-second window. The table uses elapsed completion times.

With the [four-slot stack](../../docs/setup.md) running, execute the following from the repository root.

```bash
.venv/bin/python -u scripts/demo.py 1
```

[Group timings](blocks.csv) · [Request records](requests.csv) · [Run summary](results.csv) · [Configuration](settings.json)

**Next** → [Give the scheduler more than one request at a time](../02-batching/).

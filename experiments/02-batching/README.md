# 02 · Batching

**Can one GPU produce more tokens in the same amount of time?** We increase concurrency from one to two and four clients. Each client waits for its own response. The scheduler can now work on multiple sequences in one engine iteration.

![Active requests, output tokens per iteration and output rate](presentation.png)

## Serving results

Each level contains 32 requests and 4,096 generated tokens. The single-client measurement is the baseline from [experiment 01](../01-serial/).

| Clients | Engine iterations | Output tokens/iteration | Output tokens/s | P95 TPOT (ms) |
|---:|---:|---:|---:|---:|
| 1 | 4,096 | 1.00 | 125.0 | 8.02 |
| 2 | 2,063 | 1.99 | 237.4 | 8.50 |
| 4 | 1,032 | 3.97 | 455.6 | 8.77 |

At four clients the service delivered **3.64 times the baseline throughput**. Each client still waited slightly longer between tokens. Aggregate throughput and individual response speed answer different questions.

Tokens per iteration divides all generated tokens by the change in the engine iteration counter, including prefill work. It measures useful output per step. Neither this ratio nor the GPU busy percentage counts active CUDA cores.

## Why batching helps

A separate decode-only profile measured 127 decode steps per run. A larger batch lets the engine reuse some data across sequences. The measured L2 read misses per token fell by **74.58%** from one to four sequences. This is consistent with reuse, though the counters include traffic other than model weights.

| Sequences | L2 read misses (MiB/token) | Relative DRAM reads/token |
|---:|---:|---:|
| 1 | 947.12 | 100.00 |
| 2 | 477.56 | 50.42 |
| 4 | 240.76 | 25.42 |

![Relative DRAM read traffic per generated token](dram-relative.png)

**Counter calibration matters.** A [controlled read test](decode-scale/scale_summary.csv) returned about one third of the known buffer size on the DRAM counter. The [counter comparison](decode-paths/paths_summary.csv) did not establish a reliable absolute scale. We report the DRAM ratio with one sequence set to 100. Raw counter files are diagnostic evidence only. No correction factor was applied.

## Inspect or repeat

Open [Grafana Archive 02](http://127.0.0.1:3000/d/qwen-archive-02/archive-02-batching) after [setup](../../docs/grafana.md). Compare **Active requests**, **Tokens per Iteration** and **Output tokens / s**. The Infrastructure row contains the separately sampled Tensor Active and DRAM Throughput signals. Those percentages have different units from the decode profile.

With the [four-slot stack](../../docs/setup.md) running, use the following command at the repository root. Run `demo.py all` for the shared baseline and all three experiments in one session.

```bash
.venv/bin/python -u scripts/demo.py 2
```

[Serving measurements](classroom-service.csv) · [Iteration counters](iterations.csv) · [Decode results](classroom-decode.csv) · [CUPTI samples](cupti.csv) · [GPU view](gpu/presentation.png)

**Next** → [Offer more work than the scheduler can admit](../03-slo/).

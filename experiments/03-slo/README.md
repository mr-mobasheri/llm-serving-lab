# 03 · Queues and service objectives

**What happens when the service accepts requests faster than it can start them?** The scheduler can run up to four sequences. We compare four, eight and 32 concurrent clients while keeping the total work fixed at 32 requests per level.

![Running and waiting requests, first-token delay and goodput](presentation.png)

## What happened

| Clients | Peak waiting | P95 TTFT (ms) | P95 TPOT (ms) | P95 end-to-end (s) | On time | Goodput (req/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0 | 78.7 | 8.77 | 1.19 | 32/32 | 3.56 |
| 8 | 4 | 1,243.0 | 8.79 | 2.30 | 4/32 | 0.44 |
| 32 | 28 | 7,903.6 | 8.59 | 8.95 | 4/32 | 0.45 |

At 32 clients the service returned every response successfully and produced 457.6 tokens/s. But **28 clients missed the one-second first-token limit**. Once generation began, P95 time per token remained below 9 ms. The queue accounts for the main quality loss in this test.

Each response must meet both TTFT ≤ 1 s and TPOT ≤ 20 ms. Goodput at 32 clients was four qualifying responses divided by 8.952 seconds, or 0.447 responses/s. The four-client baseline comes from [experiment 02](../02-batching/).

This is a short, fixed-size test. At eight and 32 clients the same first group of four completed within both limits. The similar goodput values depend on the 32-request budget. A longer run changes the share of requests in the first group.

## Inspect or repeat

Open [Grafana Archive 03](http://127.0.0.1:3000/d/qwen-archive-03/archive-03-queue-and-slo) after [setup](../../docs/grafana.md). Follow **Active and waiting**, **TTFT P95** and **Throughput and goodput** as the load rises. The table reports whole-run statistics. Sampled peaks can miss short spikes.

With the [four-slot stack](../../docs/setup.md) running, execute the following from the repository root.

```bash
.venv/bin/python -u scripts/demo.py 3
```

[Requests](requests.csv) · [Queue samples](service.csv) · [Results](results.csv) · [Configuration](settings.json)

**Next** → [Raise the scheduler limit and find the replica's operating range](../04-capacity/).

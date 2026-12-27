# 04 · Capacity of one replica

**How much concurrency can a single replica sustain while meeting the service objective?** In [experiment 03](../03-slo/), a four-sequence limit held requests in the queue. Here we raise the limit to 64 and measure when responses start missing deadlines.

![Goodput and P95 time per token around the measured boundary](slots-64/capacity-4.png)

## Three different operating points

| Clients | Output tokens/s | P95 TTFT (ms) | P95 TPOT (ms) | On time | Pass rate | Goodput (req/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1,888.7 | 483.9 | 16.31 | 384/384 | 100% | 14.76 |
| **43** | 2,115.5 | 698.5 | 19.35 | 384/384 | 100% | 16.53 |
| **44** | 2,128.8 | 709.1 | 19.51 | 382/384 | 99.48% | **16.54** |
| **45** | 2,122.3 | 732.0 | 19.82 | 376/384 | 97.92% | 16.24 |
| 46 | 2,100.5 | 732.0 | 20.26 | 200/384 | 52.08% | 8.55 |
| 64 | 2,397.2 | 1,094.2 | 25.51 | 61/384 | 15.89% | 2.98 |

- **43 clients** is the demonstration setting. All 384 requests met both deadlines, and goodput was within 0.11% of its measured maximum.
- **44 clients** delivered the highest measured goodput. The small difference from 43 may reflect run-to-run variation.
- **45 clients** was the highest tested level that passed the 95% target with zero errors. Every individual run at this level also passed.

At 46 clients, no request missed the first-token limit, but 184 exceeded the per-token limit. The problem shifted from queueing in experiment 03 to slower generation under load. At 64 clients, aggregate throughput was the highest observed while only 61 responses met both deadlines.

## How we measured capacity

The server reported [247,536 KV-cache tokens](slots-64/kv-cache.txt). Even 64 full requests of 384 tokens need only 24,576 token positions before allocation overhead. That check established room for the workload. It could not predict response time.

We tested ten initial levels from 1 to 64 clients, then added 41–47 to resolve the boundary. Each level used three runs of 128 requests in different load orders. The 17 levels produced **6,528 measured requests**. Warm-ups were excluded. We pooled requests for percentiles and divided total qualifying responses by total run time for goodput.

The [four-slot](slots-04/comparison.csv) and [32-slot](slots-32/comparison.csv) sweeps provide context. At 32 clients, raising the limit from 4 to 32 increased output from 452.7 to 1,907.7 tokens/s. Those sweeps used 128 requests per run and were collected on different dates. Keep them separate from the shorter runs in experiment 03.

## What this means for scaling

For this workload, 45 clients marks an observed service boundary. Throughput was still growing at 64, so the experiment cannot establish a hard GPU throughput ceiling. A cloud deployment could test starting a second replica near 40 clients to leave time for startup. Validate that policy with actual request arrivals, sustained load, routing and cold starts before relying on it.

## Inspect or repeat

[Grafana Archive 04](http://127.0.0.1:3000/d/qwen-archive-04/archive-04-capacity-41-47-round-1) shows the first run at 41–47 clients. The [offline replay](../../presentation/replay.html) covers every 64-slot level and repetition. Grafana uses direct client and service observations for this experiment. CUPTI time series were unavailable.

For a new measurement, follow the [dedicated 64-slot run instructions](../../docs/setup.md#experiment-04). To audit the stored results without a GPU, run these commands from the repository root with NumPy and Matplotlib installed.

```bash
python3 scripts/report_04.py experiments/04-capacity/slots-64
python3 scripts/plot_04.py experiments/04-capacity/slots-64
```

[All levels](slots-64/comparison.csv) · [Individual runs](slots-64/per-run.csv) · [Decision summary](slots-64/decision.json) · [Four plots](slots-64/capacity.pdf) · [Scheduler comparison](slots-32/comparison-04-vs-32.csv)

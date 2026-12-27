# Grafana dashboards

These links open **your own Grafana instance** at `127.0.0.1:3000`. GitHub stores the files. A browser without a local Grafana instance can use the [standalone replay](../presentation/replay.html) after downloading it.

| Open in Grafana | What to look for | Import file |
|---|---|---|
| [01 · Serial](http://127.0.0.1:3000/d/qwen-archive-01/archive-01-serial) | Completed requests rise while output stabilizes | [JSON](../monitoring/dashboards/qwen-archive-01.json) |
| [02 · Batching](http://127.0.0.1:3000/d/qwen-archive-02/archive-02-batching) | Active sequences and output per iteration rise together | [JSON](../monitoring/dashboards/qwen-archive-02.json) |
| [03 · Queues](http://127.0.0.1:3000/d/qwen-archive-03/archive-03-queue-and-slo) | Compare first-token delay with the gap between throughput and goodput | [JSON](../monitoring/dashboards/qwen-archive-03.json) |
| [04 · Capacity](http://127.0.0.1:3000/d/qwen-archive-04/archive-04-capacity-41-47-round-1) | Look for responses above the 20 ms TPOT limit at 46 clients | [JSON](../monitoring/dashboards/qwen-archive-04.json) |

For a local shortcut, open the [dashboard launcher](../presentation/grafana.html) from your checkout.

## Import once

The [project stack](setup.md) provisions all dashboards automatically. To use a separate Grafana instance, download the raw JSON for each desired archive. In Grafana, select **Dashboards → New → Import dashboard**, upload the file and choose **Import**. Retain the UID for these links. If a dashboard already has that UID, inspect it before replacing anything. On a different host or port, search for **Archive 0** in Grafana.

The archives were checked with Grafana 13.2.2. They use its built-in snapshot queries with recorded values and fixed time bounds. They work without Prometheus, GPU access or model weights. Reopen the link to restore the saved interval if you switch to a relative time range.

## Reading the panels

The first row of archives 01–03 contains the presentation panels. The **Infrastructure** row includes Tensor Active and DRAM Throughput. These are sampled percentages. Tensor Active measures activity of the tensor pipeline. DRAM Throughput is relative to sustained peak bandwidth. Neither gives the absolute bytes read per token.

The remaining rows show latency, workload, memory and reliability. The original Grafana queries were evaluated at one-second intervals. Some rates use longer windows, so the first samples may reflect preceding activity. A final plotted value may differ from the whole-run average. Flat SLO reference lines are thresholds.

Archive 04 uses direct observations for the first 41–47-client refinement run. Each TPOT point is one completion. Goodput is cumulative within each load level. No corresponding Prometheus or CUPTI series was available. See the [complete pooled results](../experiments/04-capacity/slots-64/comparison.csv) for the full sweep.

## Live monitoring

The [classroom](http://127.0.0.1:3000/d/qwen-class/qwen-c2b7-classroom) and [engineering](http://127.0.0.1:3000/d/qwen-live/qwen-live) dashboards query the provisioned Prometheus source `prom-local`. Their data depends on current services and retention. Use them for a fresh run or to explore other time windows.

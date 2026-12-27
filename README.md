# LLM Serving Lab

This project was developed for a voluntary, extra-credit presentation in the **Cloud Computing** course at **Amirkabir University of Technology (AUT)**.

How many concurrent clients can one GPU serve while keeping responses fast? This lab follows a single vLLM replica from one client to 64 and measures what happens to throughput, queues and response times.

## Serving architecture

[Architecture diagram · slide 1](presentation/slides.pdf#page=1)

The load generator sends prompts to the vLLM API. The scheduler batches active sequences and manages the KV cache. The GPU runs Qwen, and the API streams generated tokens back to each client.

In experiments 01–03, Prometheus scrapes vLLM and the lab exporter every second. Grafana displays the results. Experiment 04 records client timings and samples the engine and host directly. Its archived dashboard uses those recordings.

## Main finding

Going from 45 to 46 clients cost just 1% in output tokens per second. In the same step, the number of responses per second meeting both latency limits fell from **16.24 to 8.55**. A dashboard showing only token throughput would have missed most of the decline.

[View the slides](presentation/slides.pdf) · [Open the Grafana archives](docs/grafana.md) · [Run the lab](docs/setup.md) · [Inspect the capacity data](experiments/04-capacity/slots-64/comparison.csv)

![Measured P95 token time and goodput near the service limit](experiments/04-capacity/slots-64/capacity-4.png)

## Explore the experiments

| Experiment | What changes? | What we observed |
|---|---|---|
| [01 · Serial requests](experiments/01-serial/) | One client completes 32 requests in sequence | Output stayed near 125 tokens/s across four groups of eight. |
| [02 · Batching](experiments/02-batching/) | One, two and four clients share the GPU | At four clients, output reached 455.6 tokens/s and 3.97 tokens per engine iteration. |
| [03 · Queues and SLOs](experiments/03-slo/) | Client concurrency exceeds the four-sequence limit | All 32 requests succeeded at 32 clients. Only four met both deadlines. |
| [04 · Replica capacity](experiments/04-capacity/) | The scheduler can admit up to 64 sequences | 43 clients met both deadlines on all 384 requests. Goodput peaked at 44. The last passing level was 45. |

### Start without a GPU

Download [the standalone replay](presentation/replay.html) and open the saved HTML file in a browser. Choose an experiment with **1–4**, press **Space** to play or pause, and select **F** for full screen. The charts reveal recorded samples in order. The tables always show final results. The [slide deck](presentation/index.html) also works offline.

For an interactive Grafana view, [import the archived dashboards](docs/grafana.md). They contain their own data. The live dashboards query a running Prometheus instance.

## Workload and configuration

The client sends a replacement request as soon as a response finishes. This **closed-loop** workload holds concurrency roughly constant while work remains. It measures the response to a fixed number of clients. An open-loop traffic test would answer a different question about arrivals per second.

| Reference configuration | Value |
|---|---|
| Hardware | RTX 4050 Laptop GPU, 6 GiB VRAM, Ryzen 9 7940HS, 16 GB RAM |
| Model | Qwen2.5-0.5B-Instruct, BF16 |
| Software | Linux, Python 3.12, vLLM 0.11.0, PyTorch 2.8.0+cu128 |
| Engine | Eager execution, 1,024-token context, 1,024 batched tokens, GPU memory utilization setting 0.75 |
| Workload | 256 input tokens, 128 generated tokens, temperature 0, streaming, EOS ignored |

### What counts as a good response?

- **Time to first token (TTFT)** measures the delay until the client receives the first text. The limit is 1,000 ms.
- **Time per output token (TPOT)** is the time between first and last text divided by the remaining 127 tokens. The limit is 20 ms per token.
- **Goodput** counts successful responses meeting both limits per second. **Output throughput** counts generated tokens per second regardless of deadlines.
- A load level passes the lab's **service-level objective (SLO)** when at least 95% of requests meet both deadlines and there are zero errors.

These thresholds belong to this experiment. The results describe one local replica and one workload. Production sizing also depends on arrival patterns, prompt lengths, networking and replica startup time. The lab did not run a cloud autoscaler or a multi-GPU deployment.

## Industry case study — LinkedIn

In August 2025, [LinkedIn Engineering](https://www.linkedin.com/blog/engineering/ai/how-we-leveraged-vllm-to-power-our-genai-applications) reported using vLLM for more than 50 GenAI use cases across thousands of hosts. Hiring Assistant reused shared prompt prefixes when evaluating candidates. AI Job Search used batching and streaming to interpret concurrent queries.

On one workload, LinkedIn reported about 10% higher throughput at saturation compared with vLLM 0.6.1.post2 and savings of over 60 GPUs. These figures describe LinkedIn’s deployment. The local experiments did not measure those savings or isolate the impact of prefix caching.

[LinkedIn case study · slide 11](presentation/slides.pdf#page=11)

## Reproduce the analysis

From the repository root, use Python 3.12 for the offline checks. The replay builder uses only the standard library. Rebuilding the plots and slides also requires NumPy, Matplotlib and the Python package `qrcode`.

```bash
python3 -B scripts/build_replay.py
python3 -B -m unittest discover -s tests
bash scripts/rebuild_reports.sh
```

The replay covers 160 unique requests from experiments 01–03 and 6,528 requests from the 64-slot sweep. The smaller scheduler sweeps are kept separately. Warm-ups and repeated baseline files do not count toward these totals.

- [Experiments](experiments/) contain the measurements, figures, reference hashes and dependency lock.
- [Scripts](scripts/) run the server, collect metrics and rebuild the reports.
- [Monitoring](monitoring/) contains Grafana dashboards, provisioning templates and Prometheus configuration.
- [Setup and safe operation](docs/setup.md) covers local dependencies, ports, CUPTI privileges and new runs.

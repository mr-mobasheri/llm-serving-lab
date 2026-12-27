# Running the lab

Use the [recorded Grafana views](grafana.md) or [browser replay](../presentation/replay.html) to study the measurements without setting up a GPU. The instructions below run a new workload on your own machine. Run all commands from the repository root.

## Reference environment

The lab ran on Linux x86-64 with Python 3.12, an RTX 4050 Laptop GPU and the NVIDIA driver installed. Check `nvidia-smi` before starting. The reference model is Qwen2.5-0.5B-Instruct. The [wheel lock](../experiments/requirements.lock) targets the recorded Linux environment. Other platforms may need different wheels.

The download helper uses curl, Python packaging and pip 24 internals. The CUPTI collector needs a C++17 compiler, NVIDIA driver link library and the CUDA headers supplied by the wheels. The downloads include model weights, binary wheels and monitoring runtimes. Allow space for both the downloads and the installed environment.

## Prepare a fresh checkout

The first command downloads dependencies and can resume interrupted transfers. Skip it if the reference downloads are already present. The resolver can change over time. If reference checks fail, inspect the differences before installing. The downloaded manifest describes the current fetch. The committed manifest describes the original run.

```bash
bash scripts/resume_downloads.sh
(cd downloads && sha256sum --check --quiet ../experiments/SHA256SUMS)
```

Once the files match, create the isolated environment and initialize local monitoring.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links downloads/wheels --require-hashes -r experiments/requirements.lock
.venv/bin/python -m pip check
python3 scripts/init_monitoring.py
mkdir -p monitoring/runtime
tar -xzf downloads/monitoring/prometheus-3.13.7.linux-amd64.tar.gz -C monitoring/runtime
tar -xzf downloads/monitoring/grafana_13.2.2_34846740809_linux_amd64.tar.gz -C monitoring/runtime
bash scripts/build_cupti.sh
```

The initialization script creates private local secrets and provisioning paths. Keep generated state outside version control. The local services use loopback addresses.

| Component | Port | Purpose |
|---|---:|---|
| vLLM | 8000 | Streaming completions, health and engine metrics |
| Lab exporter | 9116 | Host, GPU, benchmark and optional CUPTI metrics |
| Prometheus | 9090 | Scrapes and stores live metrics |
| Grafana | 3000 | Live dashboards and recorded snapshots |

## Experiments 01–03

Check for an existing workload before starting. Use the regular user account. The launcher requests temporary sudo privileges for the native CUPTI sampler. Review the [sampler](../scripts/cupti_probe.cpp) and [wrapper](../scripts/cupti_live.sh) before authorizing it. The recorded demo runner checks that the sampler is available. If GPU counters are restricted, use the archives or start the stack with `--no-cupti` for manual API requests only.

In terminal one, start the four-slot server and leave it running.

```bash
.venv/bin/python scripts/stack.py status
.venv/bin/python -u scripts/stack.py up --max-num-seqs 4
```

In terminal two, check readiness and run the complete sequence.

```bash
curl -fsS http://127.0.0.1:8000/health
.venv/bin/python -u scripts/demo.py all
```

The runner prints the new directory under `runs/`. Use that directory with `python3 scripts/report_demo.py runs/demo-YYYYMMDD-HHMMSS` in a Python environment with NumPy and Matplotlib. The report tools run independently of the serving environment. A new run does not include an independent decode profile unless you collect and associate one.

The full sequence shares the one-client baseline with experiment 02 and the four-client baseline with experiment 03. A standalone invocation of `demo.py 2` collects only levels 2 and 4. A standalone `demo.py 3` collects 8 and 32. The client uses fixed-length token IDs to measure scheduling and throughput. It does not evaluate answer quality.

## Experiment 04

Schedule this test separately. The dedicated launcher requires free vLLM and exporter ports and an idle collector. Finish the previous test and use Ctrl+C in its launcher terminal before switching. Do not interrupt a shared service.

In terminal one, start the server and exporter.

```bash
.venv/bin/python -u scripts/serve_04.py
```

Wait for the KV token count. In terminal two, replace the example directory with the path printed by the launcher. Keep the same server running for the refinement.

```bash
RUN=runs/04-slots-64-YYYYMMDD-HHMMSS
.venv/bin/python -u scripts/experiment_04.py "$RUN"
.venv/bin/python -u scripts/experiment_04.py "$RUN" --refine 44 41 47 43 46 42 45
python3 scripts/report_04.py "$RUN"
python3 scripts/plot_04.py "$RUN"
```

The driver checks KV capacity, server identity, temperature and memory headroom. It stores raw responses and samples for each level. The reporting scripts expect NumPy and Matplotlib. Use Ctrl+C in terminal one when finished.

## Offline verification

Use Python 3.12 with NumPy, Matplotlib and `qrcode` to run `bash scripts/rebuild_reports.sh`. This rewrites derived charts, tables, slides and the replay in place. It leaves raw JSON captures intact. The browser replay can also be regenerated using only `python3 -B scripts/build_replay.py`.

The [reference data](../experiments/) and new runs are separate. A dashboard snapshot represents one historical measurement. Rebuilding the reports does not replace Grafana archives or load samples into Prometheus.

The slide builder reuses the architecture image embedded in the checked-in `presentation/index.html`. Keep that file when rebuilding, or provide a local `presentation/architecture.png` to replace the cover. The LinkedIn case study is rendered in memory.

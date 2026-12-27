"""Compare two experiment 04 slot-limit result folders and write a CSV and chart."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(folder):
    path = folder / "comparison.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    settings = json.loads((folder / "settings.json").read_text())
    for row in rows:
        for key, value in list(row.items()):
            if key in ("error_categories",):
                continue
            try:
                row[key] = float(value)
            except (TypeError, ValueError):
                pass
    return {int(row["clients"]): row for row in rows}, settings


def main(a_folder, b_folder):
    a_rows, a_set = load(a_folder)
    b_rows, b_set = load(b_folder)
    levels = sorted(a_rows)
    if levels != sorted(b_rows):
        raise ValueError("Concurrency levels differ")

    out_rows = []
    for l in levels:
        a, b = a_rows[l], b_rows[l]
        out_rows.append({
            "clients": l,
            "slots04_throughput_tok_s": a["output_tok_s"], "slots32_throughput_tok_s": b["output_tok_s"],
            "throughput_change_pct": 100 * (b["output_tok_s"] / a["output_tok_s"] - 1),
            "slots04_goodput_req_s": a["goodput_req_s"], "slots32_goodput_req_s": b["goodput_req_s"],
            "slots04_slo_pct": a["slo_pct"], "slots32_slo_pct": b["slo_pct"],
            "slots04_ttft_p95_ms": a["ttft_p95_ms"], "slots32_ttft_p95_ms": b["ttft_p95_ms"],
            "slots04_tpot_p95_ms": a["tpot_p95_ms"], "slots32_tpot_p95_ms": b["tpot_p95_ms"],
            "slots04_e2e_p95_s": a["e2e_p95_ms"] / 1000, "slots32_e2e_p95_s": b["e2e_p95_ms"] / 1000,
            "slots04_waiting_peak": a["waiting_peak"], "slots32_waiting_peak": b["waiting_peak"],
            "slots04_active_peak": a["active_peak"], "slots32_active_peak": b["active_peak"],
            "slots04_error_pct": a["error_pct"], "slots32_error_pct": b["error_pct"],
            "slots04_gpu_mean_pct": a["gpu_percent_mean"], "slots32_gpu_mean_pct": b["gpu_percent_mean"],
            "slots04_gpu_peak_pct": a["gpu_percent_peak"], "slots32_gpu_peak_pct": b["gpu_percent_peak"],
            "slots04_vram_mean_mib": a["vram_used_mib_mean"], "slots32_vram_mean_mib": b["vram_used_mib_mean"],
            "slots04_gpu_temp_peak_c": a["gpu_temp_c_peak"], "slots32_gpu_temp_peak_c": b["gpu_temp_c_peak"],
        })
    csv_path = b_folder / "comparison-04-vs-32.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)

    x = list(range(len(levels)))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    fig.suptitle(
        f"Experiment 04 (max_num_seqs={a_set.get('max_num_seqs', 4)}) vs "
        f"(max_num_seqs={b_set.get('max_num_seqs', 32)})", fontsize=14)
    for ax in axes.flat:
        ax.set_xticks(x, [str(l) for l in levels])
        ax.set_xlabel("Concurrent clients")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)

    def lines(ax, key, scale=1):
        ax.plot(x, [a_rows[l][key] * scale for l in levels], marker="o", label="4 slots", color="#147d80")
        ax.plot(x, [b_rows[l][key] * scale for l in levels], marker="s", label="32 slots", color="#c15f28")
        ax.legend()

    lines(axes[0, 0], "output_tok_s")
    axes[0, 0].set_ylabel("Output tokens/s")
    axes[0, 0].set_title("Throughput")
    lines(axes[0, 1], "goodput_req_s")
    axes[0, 1].set_ylabel("SLO-compliant requests/s")
    axes[0, 1].set_title("Goodput")
    lines(axes[1, 0], "e2e_p95_ms", 0.001)
    axes[1, 0].set_ylabel("P95 end-to-end latency (s)")
    axes[1, 0].set_title("P95 latency")
    lines(axes[1, 1], "waiting_peak")
    axes[1, 1].set_ylabel("Peak waiting requests")
    axes[1, 1].set_title("Queue depth")
    for ax in axes.flat:
        ax.set_ylim(bottom=0)
    fig.savefig(b_folder / "comparison-04-vs-32.png", dpi=160)
    plt.close(fig)



if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a_folder", type=Path)
    p.add_argument("b_folder", type=Path)
    args = p.parse_args()
    main(args.a_folder, args.b_folder)

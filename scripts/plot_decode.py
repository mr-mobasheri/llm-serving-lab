"""Render 16:9 comparison charts from verified ranges. No model or GPU required."""
import argparse
import csv
import json
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_decode import report

INK="#142F47"
MUTED="#4F6579"
TEAL="#00786E"
BLUE="#3058AB"

def draw(folder):
    report(folder)
    with (folder/"audit.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (folder/"results.csv").open() as f:
        raw=list(csv.DictReader(f))
    assert len(raw)==9 and len(set((r["repeat"],r["concurrency"]) for r in raw))==9
    for r in raw:
        data=json.loads((folder/f"r{r['repeat']}-c{r['concurrency']}.json").read_text())
        assert all(float(v)==data[k] for k,v in r.items())
        assert math.isclose(data["read_MiB_per_step"],data["read_bytes"]/127/2**20)
        assert math.isclose(data["read_MiB_per_token"],data["read_bytes"]/data["decode_tokens"]/2**20)
    n=[int(r["concurrency"]) for r in rows]
    step=[float(r["median_read_MiB_per_step"]) for r in rows]
    token=[float(r["median_read_MiB_per_token"]) for r in rows]
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"xtick.color":INK,
                         "ytick.color":MUTED,"axes.labelcolor":MUTED,"pdf.fonttype":42})
    for relative in (False,True):
        fig=plt.figure(figsize=(16,9),facecolor="white")
        fig.text(.055,.923,"QWEN   /   vLLM     •     DECODE ONLY",color=TEAL,weight="bold",size=14)
        fig.text(.947,.923,"RTX 4050 Laptop    /    BF16    /    CUPTI Range Profiler",ha="right",color=MUTED,size=13)
        fig.text(.052,.832,"Four tokens per step, similar DRAM read volume",size=29,weight="bold")
        fig.text(.055,.775,"127 decode steps per run    •    3 runs per batch size    •    Median of recorded counters",size=16,color=MUTED)
        for i,(series,color,label) in enumerate([(step,BLUE,"DRAM read volume per step"),(token,TEAL,"DRAM read volume per token")]):
            x=.083+i*.47
            ax=fig.add_axes([x,.25,.375,.385])
            vals=[100*v/series[0] for v in series] if relative else series
            unit="Index, batch 1 = 100" if relative else "Reported MiB"
            ax.text(0,1.145,label,transform=ax.transAxes,size=18,weight="bold",color=color)
            ax.text(0,1.045,unit,transform=ax.transAxes,size=12,color=MUTED)
            bars=ax.bar(range(3),vals,color=color,width=.55)
            ax.set_ylim(0,125 if relative else 400)
            ax.set_yticks([0,25,50,75,100] if relative else [0,100,200,300,400])
            ax.bar_label(bars,fmt="%.1f" if relative else "%.2f",padding=7,size=17,weight="bold",color=INK)
            ax.set_xticks(range(3),list(map(str,n)),weight="bold")
            ax.set_xlabel("Concurrent sequences",labelpad=9,size=13)
            ax.tick_params(length=0,pad=8,labelsize=13)
            ax.spines[:].set_visible(False)
            ax.grid(axis="y",color="#E2E9F0")
            ax.set_axisbelow(True)
        fig.text(.055,.095,f"Batch 1 → 4      /      {100*(step[2]/step[0]-1):+.2f}% bytes per step      /      {100*(1-token[2]/token[0]):.2f}% fewer bytes per output token",size=18,weight="bold")
        fig.text(.055,.038,"Counter scale under review. Values are uncorrected and include all DRAM reads in the decode range.",size=12,color=MUTED)
        name="decode-relative" if relative else "decode-raw"
        fig.savefig(folder/(name+".png"),dpi=120)
        fig.savefig(folder/(name+".pdf"))
        plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    draw(p.parse_args().folder)

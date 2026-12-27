"""Generate per-run and pooled CSV files, a comparison plot."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def percentile(values, p):
    return float(np.percentile(values,p)) if values else None


def summarize(runs):
    rows=[row for r in runs for row in r["records"]]
    success=[row for row in rows if not row["error"]]
    passed=sum(row["good"] for row in rows)
    dur=sum(r["duration"] for r in runs)
    q=[s for r in runs for s in r["queue"]]
    host=[h for r in runs for h in r["host"]]
    output=sum(row["output_tokens"] for row in success)
    out=dict(clients=runs[0]["level"],runs=len(runs),attempts=len(rows),errors=len(rows)-len(success),
             error_categories=dict(Counter(row["error"] for row in rows if row["error"])),
             error_pct=100*(len(rows)-len(success))/len(rows), duration_s=dur,
             output_tok_s=output/dur,success_req_s=len(success)/dur,goodput_req_s=passed/dur,
             slo_passes=passed,slo_pct=100*passed/len(rows),
             late_first_token=sum(row["ttft"]>1 for row in success),
             slow_decode=sum(row["tpot"]>.020 for row in success),
             prefix_hit_tokens=sum(r["prefix_hit_tokens"] for r in runs),
             sample_count=len(host),queue_sample_count=len(q))
    for k in ["ttft","tpot","e2e"]:
        values=[r[k]*1000 for r in success]
        for p in (50,95):
            out[f"{k}_p{p}_ms"]=percentile(values,p)
    for i,k in ((1,"active"),(2,"waiting")):
        values=[s[i] for s in q]
        out[k+"_median"]=percentile(values,50);out[k+"_peak"]=max(values,default=None)
    rates=[sum(x["output_tokens"] for x in r["records"] if not x["error"])/r["duration"] for r in runs]
    out.update(run_tok_s_min=min(rates),run_tok_s_max=max(rates))
    for k in ["gpu_percent","cpu_percent","ram_percent","ram_used_gib","ram_available_gib","vram_used_mib","vram_free_mib","gpu_temp_c","thermal_slowdown"]:
        values=[h[k] for h in host if k in h]
        out[k+"_mean"]=mean(values) if values else None
        out[k+"_peak"]=max(values,default=None)
        out[k+"_n"]=len(values)
    return out


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


def plot(path,rows,max_num_seqs=4):
    x=np.arange(len(rows))
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    fig.suptitle(f"04  |  One RTX 4050 Laptop GPU, {max_num_seqs} active sequences",fontsize=15)
    for ax in axes.flat:
        ax.set_xticks(x,[r["clients"] for r in rows]);ax.set_xlabel("Concurrent clients")
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
    def line(ax,key,label,color,factor=1):
        ax.plot(x,[r[key]*factor if r[key] is not None else float("nan") for r in rows],marker='o',label=label,color=color)
    ax=axes[0,0];line(ax,'output_tok_s','Measured throughput','#147d80')
    ax.fill_between(x,[r['run_tok_s_min'] for r in rows],[r['run_tok_s_max'] for r in rows],color='#147d80',alpha=.2,label='Range across runs')
    ax.set_ylabel('Output tokens/s');ax.legend()
    ax=axes[0,1];line(ax,'e2e_p95_ms','End-to-end P95','#c15f28',.001);line(ax,'ttft_p95_ms','TTFT P95','#775597',.001)
    ax.set_ylabel('Seconds');ax.legend()
    ax=axes[1,0];line(ax,'success_req_s','Successful throughput','#455a72');line(ax,'goodput_req_s','SLO goodput','#147d80');ax.set_ylabel('Requests/s');ax.legend()
    ax=axes[1,1];line(ax,'slo_pct','Observed SLO attainment','#147d80');ax.axhline(95,color='#c15f28',ls='--',label='95% objective');ax.set_ylabel('% of all attempts');ax.set_ylim(0,105);ax.legend()
    for ax in axes.flat[:3]:
        ax.set_ylim(bottom=0)
    fig.savefig(path,dpi=160);plt.close(fig)


def main(folder):
    groups={}
    per_run=[]
    settings=json.loads((folder/"settings.json").read_text())
    for path in sorted(folder.glob('r*-c*.json')):
        data=json.loads(path.read_text())
        if len(data["records"])!=settings["requests"] or "goodput" not in data:
            raise ValueError(f"Incomplete run: {path.name}")
        assert sum(not row["error"] for row in data["records"])==data["server_completed"]
        summary=summarize([data])
        assert abs(summary['goodput_req_s']-data['goodput'])<1e-8
        per_run.append(dict(file=path.name,**summary));groups.setdefault(data["level"],[]).append(data)
    levels=[settings["level"]] if settings["level"] else [1,2,4,8,16,32]
    if set(groups)!=set(levels) or not all(len(g)==settings["repeats"] for g in groups.values()):
        raise ValueError("Incomplete matrix")
    pooled=[summarize(groups[l]) for l in levels]
    write_csv(folder/"per-run.csv",per_run);write_csv(folder/"comparison.csv",pooled)
    max_num_seqs=settings.get("max_num_seqs",4)
    plot(folder/"capacity-and-slo.png",pooled,max_num_seqs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);main(p.parse_args().folder)

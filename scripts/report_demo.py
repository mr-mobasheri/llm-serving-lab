"""Regenerate the classroom CSVs and 16:9 charts from a demo.py result directory."""
import argparse
from batching_views import combined, deck
import csv
import json
from pathlib import Path
from statistics import mean

from load_report import summarize, write_csv, plt, np

INK, GRAY, TEAL, BLUE, ORANGE = "#152C44", "#4A6176", "#007A71", "#315CB5", "#B94422"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":GRAY,
                     "xtick.color":GRAY,"ytick.color":GRAY,"font.size":13})
CUPTI_KEYS = ["sm_active","dram_throughput","tensor_active"]


def load_level(file):
    d=json.loads(file.read_text())
    samples=json.loads(file.with_name(file.stem+"-samples.json").read_text())
    start, dur = d["wall_start"], d["duration"]
    host=[h for h in d["host"] if start<=h["timestamp"]<=start+dur]
    # Drop boundary windows, never substitute zeros for an absent counter.
    gpu=[g for g in samples["cupti"] if 2.2<=g["finished"]-start<=dur]
    summary=summarize([dict(d,host=host)])
    summary.update(cupti_n=len(gpu),start_epoch=start,
                   peak_kv_percent=100*max(t["kv_cache_usage_perc"] for t in samples["service"]),
                   preemptions=d["after"]["num_preemptions_total"]-d["before"]["num_preemptions_total"])
    for k in CUPTI_KEYS:
        summary[k+"_pct"]=mean(g["lab_cupti_"+k+"_percent"] for g in gpu) if gpu else None
    assert abs(d["goodput"]-summary["goodput_req_s"])<1e-8
    assert d["server_completed"]==summary["attempts"]-summary["errors"]
    assert d["after"]["generation_tokens_total"]-d["before"]["generation_tokens_total"]==sum(
        r["output_tokens"] for r in d["records"] if not r["error"])
    for row in d["records"]:
        assert row["good"] == (not row["error"] and row["ttft"]<=1 and row["tpot"]<=.02)
    return d,samples,summary


def canvas(num,title,subtitle):
    fig=plt.figure(figsize=(16,9),facecolor="white")
    fig.text(.055,.927,f"QWEN  /  vLLM     •     DEMO  {num:02d}",color=TEAL,size=14,weight="bold")
    fig.text(.945,.927,"RTX 4050 Laptop     /     BF16     /     4 active slots",ha="right",color=GRAY,size=13)
    fig.text(.053,.836,title,size=30,weight="bold")
    fig.text(.055,.78,subtitle,size=16,color=GRAY)
    return fig


def axes(fig,pos,title):
    ax=fig.add_axes(pos)
    ax.set_title(title,loc="left",weight="bold",fontsize=16,pad=15)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#E1E9EF")
    return ax


def bars(ax,values,labels,col=TEAL,fmt=".1f",suffix="",limit=None):
    idx=np.arange(len(values))
    rect=ax.bar(idx,values,.58,color=col)
    ax.bar_label(rect,labels=[f"{v:{fmt}}"+suffix for v in values],padding=6,fontsize=15,weight="bold")
    ax.set_xticks(idx,labels)
    ax.set_ylim(0,limit or max(max(values)*1.25,1))


def output(fig,folder,text):
    fig.text(.055,.052,text,color=INK,size=15,weight="bold")
    fig.savefig(folder/"presentation.png",dpi=120)
    plt.close(fig)


def plots(folder,step,rows,levels):
    labels=[str(r["clients"]) for r in rows]
    def vals(key):
        return [r[key] for r in rows]
    if step==1:
        d=levels[0][0]
        if len(d["records"])!=32 or rows[0]["errors"]:
            print("Serial chart requires 32 successes.")
            return
        fig=canvas(1,"One client, one request at a time","32 consecutive requests    /    256 input + 128 output tokens each    /    concurrency = 1")
        records=sorted(d["records"],key=lambda r:r["start"])
        ends=[r["start"]+r["e2e"]-d["monotonic_start"] for r in records]
        windows=[]
        for i in range(0,32,8):
            length=ends[i+7]-(ends[i-1] if i else 0)
            windows.append(dict(first=i+1,last=i+8,duration_s=length,output_tok_s=1024/length))
        write_csv(folder/"blocks.csv",windows)
        ax=axes(fig,[.078,.22,.38,.465],"Responses completed")
        ax.step([0]+ends,list(range(33)),where="post",color=TEAL,lw=3)
        ax.set_yticks([0,8,16,24,32])
        ax.set_xlim(0,ends[-1]*1.05)
        ax.set_ylim(0,35)
        ax.set_xlabel("Elapsed seconds")
        ax=axes(fig,[.552,.22,.39,.465],"Output tokens / s   ·   blocks of 8 requests")
        bars(ax,[w["output_tok_s"] for w in windows],["1–8","9–16","17–24","25–32"],BLUE)
        ax.set_xlabel("Request numbers")
        output(fig,folder,f'{ends[-1]:.2f} seconds total     /     {rows[0]["output_tok_s"]:.1f} output tokens/s     /     peak waiting: {rows[0]["waiting_peak"]:.0f}')
    elif step==2:
        folder=folder/"gpu"
        folder.mkdir(exist_ok=True)
        fig=canvas(2,"Engineering   /   Batching on a single GPU","Same 32 requests at every level    /    horizontal axis = concurrent requests    /    different vertical scales")
        for i,(name,key,color) in enumerate([("Output tokens / s","output_tok_s",TEAL),("DRAM throughput","dram_throughput_pct",BLUE),("Tensor Active","tensor_active_pct",ORANGE)]):
            ax=axes(fig,[.071+.312*i,.22,.244,.465],name)
            if None in vals(key):
                ax.text(.5,.5,"Missing samples",ha="center")
            else:
                bars(ax,vals(key),labels,color,".1f" if i==0 else ".2f","" if i==0 else "%")
        output(fig,folder,f'Output rate at clients={labels[-1]} vs clients={labels[0]}: {rows[-1]["output_tok_s"]/rows[0]["output_tok_s"]:.2f}×     /     CUPTI windows per level: '+", ".join(map(str,vals("cupti_n"))))
        deck(folder/"index.html",[("GPU",folder/"presentation.png")],"GPU profiling · Experiment 2")
    else:
        fig=canvas(3,"When requests start waiting","32 requests per level    /    TTFT ≤ 1 s and TPOT ≤ 20 ms per request    /    target: at least 95% pass")
        x=np.arange(len(rows))
        ax=axes(fig,[.071,.24,.247,.445],"Peak requests")
        for offset,key,c,title in [(-.18,"active_peak",BLUE,"Active"),(.18,"waiting_peak",ORANGE,"Waiting")]:
            ax.bar_label(ax.bar(x+offset,vals(key),.34,color=c,label=title),fmt="%.0f",padding=3)
        ax.set_ylim(0,max(vals("waiting_peak")+vals("active_peak"))*1.35)
        ax.legend(loc="upper left",frameon=False,fontsize=12)
        ax.set_xticks(x,labels)
        ax=axes(fig,[.383,.24,.238,.445],"TTFT P95   ·   seconds")
        bars(ax,[v/1000 for v in vals("ttft_p95_ms")],labels,ORANGE,".2f")
        ax.axhline(1,ls="--",color=INK,lw=1.6)
        ax.set_xlabel("Concurrent requests",labelpad=9)
        ax=axes(fig,[.684,.24,.268,.445],"Requests / s")
        for offset,key,c,title in [(-.2,"success_req_s",BLUE,"Success"),(.2,"goodput_req_s",TEAL,"Goodput")]:
            ax.bar_label(ax.bar(x+offset,vals(key),.37,color=c,label=title),fmt="%.2f",padding=5,fontsize=11,weight="bold")
        ax.set_ylim(0,max(vals("success_req_s"))*1.4)
        ax.set_xticks(x,labels)
        ax.legend(loc="upper center",ncol=2,frameon=False,fontsize=12)
        output(fig,folder,"SLO pass rate      /      "+"       •       ".join(f'clients={r["clients"]}: {r["slo_pct"]:g}%' for r in rows))


def report(root):
    unique={}
    for folder in sorted(root.glob("0*-*")):
        step=int(folder.name[:2])
        if step not in (1,2,3):
            continue
        levels=[load_level(file) for file in sorted(folder.glob("c??.json"))]
        rows=[item[2] for item in levels]
        if not rows:
            continue
        write_csv(folder/"results.csv",rows)
        unique.update({r["clients"]:r for r in rows})
        requests=[]; gpu=[]; hosts=[]; service=[]
        for d,samples,r in levels:
            c=d["level"]
            requests.extend(dict(concurrency=c,index=row["index"],start_s=row["start"]-d["monotonic_start"],
                             ttft_ms=row["ttft"]*1000 if row["ttft"] is not None else None,
                             tpot_ms=row["tpot"]*1000 if row["tpot"] is not None else None,
                             e2e_ms=row["e2e"]*1000,good=row["good"],error=row["error"],
                             input_tokens=row["input_tokens"],output_tokens=row["output_tokens"]) for row in d["records"])
            for sample in samples["cupti"]:
                elapsed=sample["finished"]-d["wall_start"]
                gpu.append(dict(concurrency=c,elapsed_s=elapsed,in_mean=2.2<=elapsed<=d["duration"],**sample))
            hosts.extend(dict(concurrency=c,elapsed_s=h["timestamp"]-d["wall_start"],**h) for h in d["host"])
            service.extend(dict(concurrency=c,**v) for v in samples["service"])
        for name,records in [("requests",requests),("cupti",gpu),("host",hosts),("service",service)]:
            if records:
                write_csv(folder/(name+".csv"),records)
        plots(folder,step,rows,levels)
    write_csv(root/"service-summary.csv",list(unique.values()))
    combined(root)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    report(parser.parse_args().folder)

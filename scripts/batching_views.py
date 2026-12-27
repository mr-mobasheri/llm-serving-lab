"""Generate offline classroom and engineering views from measured demo data."""
import base64
import csv
from pathlib import Path
import math
import json
import statistics
from html import escape
from matplotlib.backends.backend_pdf import PdfPages
from load_report import plt, write_csv

INK, GRAY, TEAL, BLUE, VIOLET = "#132E46", "#49647B", "#00766D", "#2657AD", "#6451A7"
ROOT=Path(__file__).resolve().parents[1]
def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def iterations(d):
    key="iteration_tokens_total_count"
    if key in d["after"] and key in d["before"]:
        return d["after"][key]-d["before"][key]
    # Archived runs predate the iteration counter in the batch JSON.
    table=ROOT/"experiments/02-batching/iterations.csv"
    for r in read(table) if table.exists() else []:
        if float(r["start_epoch"])==d["wall_start"] and int(r["concurrency"])==d["level"]:
            if float(r["duration_s"])!=d["duration"] or int(r["generation_tokens"])!=sum(
                    t["output_tokens"] for t in d["records"] if not t["error"]):
                raise ValueError("Iteration data does not belong to this measurement")
            return int(r["engine_iterations"])
    return None

def measure(folder):
    service=[]
    for p in sorted(folder.glob('c??.json')):
        d=json.loads(p.read_text())
        steps=iterations(d)
        tokens=sum(t["output_tokens"] for t in d["records"] if not t["error"])
        if tokens!=d["after"]["generation_tokens_total"]-d["before"]["generation_tokens_total"]:
            raise ValueError("Client/server token counts differ")
        service.append(dict(concurrency=d["level"],peak_active=max((s[1] for s in d["queue"]),default=None),
            steps=steps,output_tokens=tokens,tokens_per_iteration=tokens/steps if steps and steps>0 else None,
            output_tokens_per_second=tokens/d["duration"],requests=len(d["records"])))
    write_csv(folder/"classroom-service.csv",service)
    source=folder/"decode-source.txt"
    if not source.exists():
        return service,[]
    # Only show separately measured decode data when explicitly associated with a recording.
    capture=folder/source.read_text().strip()
    ranges=read(capture/"paths.csv")
    samples=[]
    for r in ranges:
        if r["workload"]!="decode":
            continue
        c,rep=int(r["concurrency"]),int(r["repeat"])
        data=json.loads((capture/f"r{rep}-c{c}.json").read_text())
        steps=[s for s in data["steps"] if s["phase"]=="decode"]
        tokens=sum(s["outputs"] for s in steps)
        if not (tokens==data["decode_tokens"]==127*c and len(steps)==127
                and all(s["outputs"]==s["scheduled_tokens"]==c for s in steps)
                and float(r["dram__bytes_read.sum"])==data["read_bytes"]):
            raise ValueError("Unmatched decode capture")
        samples.append((c,rep,32*float(r["lts__t_sectors_op_read_lookup_miss.sum"])/tokens/2**20,
                        data["read_bytes"]/tokens))
    if sorted((c,r) for c,r,*_ in samples)!=[(c,r) for c in (1,2,4) for r in (1,2,3)]:
        raise ValueError("Expected 3 decode runs per level")
    memory=[]
    for c in (1,2,4):
        l2,dram=[statistics.median(s[i] for s in samples if s[0]==c) for i in (2,3)]
        if c==1:
            base=dram
        memory.append(dict(concurrency=c,l2_miss_step_mib=c*l2,l2_miss_token_mib=l2,
                           dram_step_index=100*c*dram/base,dram_token_index=100*dram/base))
    write_csv(folder/"classroom-decode.csv",memory)
    return service,memory

def page(num,tag,title,sub,panels,labels,note,callout):
    fig=plt.figure(figsize=(16,9),facecolor="white")
    def txt(x,y,text,size,color=INK,bold=False,align='left'):
        fig.text(x,y,text,fontsize=size,color=color,weight='bold' if bold else 'normal',ha=align)
    txt(.054,.921,"02    /    BATCHING      •      "+tag,14,TEAL,True)
    txt(.945,.921,"Qwen2.5-0.5B    /    BF16    /    RTX 4050 Laptop",13,GRAY,False,'right')
    txt(.052,.821,title,29,INK,True)
    txt(.055,.762,sub,15,GRAY)
    for i,(name,values,fmt,limit,ticks,color) in enumerate(panels):
        left,width=(.08+.31*i,.23) if len(panels)==3 else (.091+.47*i,.355)
        ax=fig.add_axes([left,.278,width,.36])
        ax.text(0,1.14,name,transform=ax.transAxes,color=color,fontsize=17,weight='bold')
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=8,labelsize=13)
        ax.grid(axis='y',color='#DBE5EE')
        ax.set_xticks(range(len(labels)),labels,weight='bold',color=INK)
        ax.set_xlabel('Concurrent requests' if num==1 else 'Concurrent sequences',labelpad=9,fontsize=13,color=GRAY)
        if any(v is None or not math.isfinite(v) for v in values):
            ax.set_yticks([])
            ax.text(.5,.5,"Counter unavailable",transform=ax.transAxes,ha="center",color=GRAY)
            continue
        if max(values)>limit*.9:
            limit=max(values)*1.25
        else:
            ax.set_yticks(ticks)
        ax.set_ylim(0,limit)
        bars=ax.bar(range(len(labels)),values,.56,color=color)
        ax.bar_label(bars,fmt=fmt,padding=6,fontsize=16,weight="bold",color=INK)
    txt(.055,.113,callout,18,INK,True)
    txt(.055,.048,note,13,GRAY)
    return fig

def deck(dest,slides,title):
    # All images are embedded, including when opened from file:// on another PC.
    links=[];images=[]
    for i,(label,path) in enumerate(slides):
        links.append(f'<button class="tab" data-n="{i}">{escape(label)}</button>')
        data=base64.b64encode(path.read_bytes()).decode()
        images.append(f'<img {"hidden" if i else ""} alt="{escape(label)}" src="data:image/png;base64,{data}">')
    text=Path(__file__).with_name("offline_demo.html").read_text()
    dest.write_text(text.replace("@TITLE@",escape(title)).replace("@TABS@","".join(links)).replace("@PLOTS@","".join(images)))

def classroom(folder):
    service,memory=measure(folder)
    labels=[str(s["concurrency"]) for s in service]
    def sv(k):
        return [s[k] for s in service]
    spec=[("Peak active requests",sv("peak_active"),"%.0f",5,[0,1,2,3,4],VIOLET),
          ("Tokens per iteration",sv("tokens_per_iteration"),"%.2f",5,[0,1,2,3,4],BLUE),
          ("Output tokens / s",sv("output_tokens_per_second"),"%.1f",550,[0,125,250,375,500],TEAL)]
    out=sv('output_tokens_per_second')
    msg=f'Concurrency {labels[0]} → {labels[-1]}     /     {out[-1]/out[0]:.2f}× the output rate' if out[0] else 'No baseline throughput'
    pages=[('Service','presentation',page(1,'SERVICE','How much more can one GPU serve?',
        f'{service[0]["requests"]} requests per level    /    256 input + 128 output tokens each    /    streaming API',
        spec,labels,'Tokens per iteration = generated tokens divided by engine iterations over the full run, including prefill.',msg))]
    if memory:
        for i,(tag,name,stem,title,keys,limit,ticks,unit,note) in enumerate([
            ('L2 READ MISSES','L2 cache','l2','How much read data missed the L2 cache?',
             ('l2_miss_step_mib','l2_miss_token_mib'),1150,[0,250,500,750,1000],'MiB',
             'Each L2 read-miss sector counts as 32 bytes. The counter includes all read destinations.'),
            ('DRAM READ INDEX','DRAM index','dram-relative','How did the DRAM read counter change?',
             ('dram_step_index','dram_token_index'),120,[0,25,50,75,100],'index',
             'One sequence = 100 in each chart. The absolute scale of the DRAM counter remains unverified.')],2):
            a,b=[[r[k] for r in memory] for k in keys]
            panels=[(f'Per decode step  ·  {unit}',a,'%.2f',limit,ticks,BLUE),
                    (f'Per output token  ·  {unit}',b,'%.2f',limit,ticks,TEAL)]
            callout=f'1 → 4 sequences      /      {100*(a[-1]/a[0]-1):+.2f}% per step      /      {100*(1-b[-1]/b[0]):.2f}% less per output token'
            pages.append((name,stem,page(i,tag,title,'Separate decode profile    /    127 steps per run    /    median of 3 runs per batch size',
                                         panels,['1','2','4'],note,callout)))
    slides=[]
    with PdfPages(folder/'classroom.pdf') as pdf:
        for name,stem,fig in pages:
            path=folder/(stem+'.png')
            fig.savefig(path,dpi=120)
            pdf.savefig(fig)
            plt.close(fig)
            slides.append((name,path))
    deck(folder/"index.html", slides, "Experiment 2 · Batching")
    return slides

def combined(root):
    slides=[]
    for sub in sorted(root.glob('0*-*')):
        if sub.name=='02-batching':
            slides.extend(classroom(sub))
        elif (sub/'presentation.png').is_file():
            slides.append(('1 · Serial' if sub.name.startswith('01') else '3 · SLO',sub/'presentation.png'))
    if slides and root.resolve()!=(ROOT/"experiments").resolve():
        deck(root/'index.html',slides,'Qwen experiments')

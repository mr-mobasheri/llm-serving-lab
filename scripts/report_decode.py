"""Audit captured steps and report only measured hardware counts."""
import csv
import json
import math
from pathlib import Path
import statistics
import sys

def require(test, msg):
    if not test:
        raise ValueError(msg)

def report(folder):
    cfg=json.loads((folder/"settings.json").read_text())
    measured=cfg["mode"]=="measure"
    require(measured or cfg["mode"]=="validate","unsupported capture")
    repeats=len(cfg["order"]) if measured else 1
    rows=[]
    for n in (1,2,4):
        readings=[]
        for rep in range(1,repeats+1):
            d=json.loads((folder/f"r{rep}-c{n}.json").read_text())
            require((d["repeat"],d["concurrency"])==(rep,n),"wrong repetition or concurrency")
            pre,*steps=d["steps"]
            require(pre['phase']=='prefill' and pre['scheduled_tokens']==n*256 and pre["outputs"]==n,"bad prefill")
            require(len(steps)==127 and d['decode_steps']==127,"wrong number of decode steps")
            for i,t in enumerate(steps,1):
                require(t["phase"]=="decode" and t["step"]==i and t["scheduled_tokens"]==t["outputs"]==n
                        and t["prior_context"]==[255+i]*n, f"invalid step {i}")
            total=sum(t["outputs"] for t in steps)
            require(total==d["decode_tokens"]==127*n,"decode token mismatch")
            if measured:
                read=d["read_bytes"]
                require(math.isfinite(read) and read>0 and math.isclose(read/total,d["read_bytes_per_token"]),"invalid DRAM reading")
                readings.append(read/total)
        row=dict(concurrency=n,repetitions=repeats,decode_steps_per_run=len(steps),decode_tokens_per_run=total)
        if measured:
            med=statistics.median(readings)
            row.update(median_read_bytes_per_token=med,median_read_MiB_per_token=med/2**20,
                       min_read_MiB_per_token=min(readings)/2**20,max_read_MiB_per_token=max(readings)/2**20,
                       median_read_MiB_per_step=med*n/2**20,
                       read_reduction_pct=100*(1-med/rows[0]['median_read_bytes_per_token']) if rows else 0)
        rows.append(row)
    for row in rows:
        print(row)
    with (folder/"audit.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

if __name__=="__main__":
    report(Path(sys.argv[1]))

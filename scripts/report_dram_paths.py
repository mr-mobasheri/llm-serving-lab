"""Audit original calibration or simultaneous counter paths, without accessing the GPU."""
import csv
from collections import defaultdict
import math
from pathlib import Path
import statistics as stats
import sys

MIB = 2**20

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def write(path, rows):
    with path.open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def scale(folder):
    rows = read(folder/"control.csv")
    samples = defaultdict(list)
    x, y = [], []
    for r in rows:
        size = int(r["logical_MiB"])
        val = float(r["read_bytes"])/MIB
        if not (math.isfinite(val) and val>0 and math.isclose(val/size,float(r["reported_over_logical"]))):
            raise ValueError("Invalid control values")
        samples[size].append(val)
        x.append(size)
        y.append(val)
    if len(x)!=12 or {(int(r['logical_MiB']),int(r['rep'])) for r in rows} != {(s,k) for k in (1,2,3) for s in (64,128,256,512)}:
        raise ValueError("Missing or repeated controls")
    summary=[]
    for size, data in sorted(samples.items()):
        med=stats.median(data)
        summary.append(dict(input_MiB=size,min_MiB=min(data),median_MiB=med,max_MiB=max(data),
                           percent=100*med/size,three_times_residual_pct=100*(3*med/size-1)))
    write(folder/"scale_summary.csv",summary)
    a,b=stats.linear_regression(x,y)
    print("Slope, intercept (MiB), inverse slope, R²:",a,b,1/a,stats.correlation(x,y)**2)
    print("Maximum relative deviation of 3x from logical bytes (%):",max(abs(3*v/u-1)*100 for u,v in zip(x,y)))

def paths(folder):
    rows=read(folder/"paths.csv")
    groups=defaultdict(list)
    dec={}
    if (folder/"results.csv").exists():
        dec={(int(r["repeat"]),int(r["concurrency"])):r for r in read(folder/"results.csv")}
    for row in rows:
        typ=row["workload"]
        c,rep,size=map(int,(row["concurrency"],row["repeat"],row["logical_MiB"]))
        dr=float(row["dram__bytes_read.sum"])
        count=1
        if typ=="decode":
            base=dec[rep,c]
            count=int(base["decode_tokens"])
            if dr!=float(base["read_bytes"]) or count!=127*c:
                raise ValueError("Mismatch with decode output")
        def mib(metric, unit=32):
            return float(row[metric+".sum"])*unit/MIB/count
        def instances(metric):
            avg=float(row[metric+".avg"])
            return float(row[metric+".sum"])/avg if avg else None
        values=dict(dram_MiB=dr/MIB/count,dram_sector_MiB=mib("dram__sectors_read"),
                    fbpa_sector_MiB=mib("fbpa__dram_read_sectors"),fbpa_MiB=mib("fbpa__dram_read_bytes",1),
                    dramc_MiB=mib("dramc__sectors_op_read"),lts_read_miss_MiB=mib("lts__t_sectors_op_read_lookup_miss"),
                    dram_instances=instances("dram__sectors_read"),fbpa_instances=instances("fbpa__dram_read_sectors"))
        if dr>0:
            values["fbpa_over_dram"]=values["fbpa_sector_MiB"]/values["dram_MiB"]
        groups[typ,c,size].append((rep,values))
    summary=[]
    for (typ,c,size),samples in groups.items():
        expected=[1] if typ=='bf16' else [1,2,3]
        if sorted(rep for rep,_ in samples)!=expected:
            raise ValueError("Missing or repeated counter ranges")
        med={}
        for k in samples[0][1]:
            vals=[d[k] for _,d in samples]
            med[k]=stats.median(vals) if None not in vals else None
        summary.append(dict(workload=typ,concurrency=c,logical_MiB=size,
                            units="per token" if c else "per range",**med))
        print(summary[-1])
    if len(rows) not in (12,22):
        raise ValueError("Incomplete series")
    write(folder/"paths_summary.csv",summary)

if __name__=="__main__":
    folder=Path(sys.argv[1])
    if (folder/"control.csv").exists():
        scale(folder)
    else:
        paths(folder)

"""Empirical DRAM counter cross-check on a cold, contiguous FP32 tensor. No vLLM."""
import csv
import fcntl
import os
from pathlib import Path
import runpy
import sys
from datetime import datetime

def run():
    if os.geteuid()==0:
        raise SystemExit("Run as a regular account")
    code=runpy.run_path(str(Path(__file__).with_name("profile_decode.py")))
    state=code["STATE"]
    with (state/"cupti-live.lock").open("a") as pm, (state/"load-test.lock").open("a") as bench:
        for fd in (pm,bench):
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        import torch
        torch.cuda.set_device(0)
        if torch.cuda.mem_get_info()[0]<2*1024**3:
            raise SystemExit("Please keep the serving stack off during calibration.")
        out=code["ROOT"]/"runs"/datetime.now().strftime("decode-scale-%Y%m%d-%H%M%S")
        out.mkdir(parents=True)
        print(out)
        torch.manual_seed(4050)
        mib=2**20
        x=torch.randn(512*mib//4,device="cuda",dtype=torch.float32)
        other=torch.randn(128*mib//4,device="cuda",dtype=torch.float32)
        for size in (64,128,256,512):
            x[:size*mib//4].sum()
        torch.cuda.synchronize()
        profiler=code["Range"]()
        try:
            with (out/"control.csv").open("x") as f:
                w=csv.writer(f)
                w.writerow(["rep","logical_MiB","read_bytes","write_bytes","reported_over_logical","sum"])
                for rep,sizes in enumerate(((64,128,256,512),(512,256,128,64),(128,512,64,256)),1):
                    for size in sizes:
                        view=x[:size*mib//4]
                        # Read a disjoint 128 MiB tensor before opening the range to reduce residual L2 reuse.
                        other.sum()
                        torch.cuda.synchronize()
                        profiler.invoke(1)
                        result=view.sum()
                        torch.cuda.synchronize()
                        read,write=profiler.invoke(2)
                        ratio=read/(size*mib)
                        w.writerow([rep,size,read,write,ratio,result.item()])
                        f.flush()
                        print(f"{size} MiB logical, {read/mib:.4f} MiB reported, ratio={ratio:.5f}")
        finally:
            profiler.invoke(3)

if __name__=="__main__":
    run()

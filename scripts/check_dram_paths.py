"""Cross-check DRAM and upstream FBPA sectors on the very same ranges."""
import argparse
import csv
import ctypes as ct
from datetime import datetime
import fcntl
import os
from pathlib import Path
import runpy

lab = runpy.run_path(str(Path(__file__).with_name("profile_decode.py")))
state = lab["STATE"]
lib = ct.CDLL(str(state / "dram_crosscheck.so"))
lib.metric_name.argtypes = [ct.c_uint]
lib.metric_name.restype = ct.c_char_p
lib.crosscheck_call.argtypes = [ct.c_int, ct.POINTER(ct.c_double)]
lib.crosscheck_call.restype = ct.c_char_p
metrics = []
while name := lib.metric_name(len(metrics)):
    metrics.append(name.decode())


class CaptureCounters:
    def __init__(self, record):
        self.record = record
        self.invoke(0)

    def invoke(self, action):
        values = (ct.c_double * len(metrics))()
        error = lib.crosscheck_call(action, values)
        if error:
            raise RuntimeError(error.decode())
        if action == 2:
            self.record(dict(zip(metrics, values)))
        return list(values[:2])


def measure(folder, decode):
    import torch
    torch.cuda.set_device(0)
    free, total = torch.cuda.mem_get_info()
    if free < (0.8 * total if decode else 2 * 2**30):
        raise SystemExit("Insufficient free VRAM. Keep the stack off.")
    torch.manual_seed(4050)
    mib = 2**20
    # Label the optional offline measurements in the same order as profile_decode.run.
    sizes = ((64,128,256,512),(512,256,128,64),(128,512,64,256))
    labels = [("fp32", rep, size, 0) for rep, order in enumerate(sizes,1) for size in order]
    if decode:
        labels += [("bf16",1,256,0)]
        labels += [("decode", rep, 0, c) for rep, order in enumerate(lab["ORDER"],1) for c in order]
    pending = iter(labels)
    with (folder / "paths.csv").open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["workload","repeat","logical_MiB","concurrency",*metrics])

        def record(values):
            phase, rep, size, c = next(pending)
            writer.writerow([phase,rep,size,c,*values.values()])
            f.flush()
            print(phase, rep, size or c, "MiB per range:",
                  {m:round(values[m]*unit/mib,3) for m,unit in (
                      ("dram__bytes_read.sum",1),("dram__sectors_read.sum",32),
                      ("fbpa__dram_read_sectors.sum",32),("lts__t_sectors_op_read_lookup_miss.sum",32))})

        x = torch.randn(512*mib//4, device="cuda")
        other = torch.randn(128*mib//4, device="cuda")
        for size in sizes[0]:
            x[:size*mib//4].sum()
        torch.cuda.synchronize()
        profiler = CaptureCounters(record)
        try:
            for order in sizes:
                for size in order:
                    other.sum()
                    torch.cuda.synchronize()
                    profiler.invoke(1)
                    result = x[:size*mib//4].sum()
                    torch.cuda.synchronize()
                    profiler.invoke(2)
                    result.item()
        finally:
            profiler.invoke(3)
        del x, other, result
        if decode:
            lab["run"](folder, "measure", range_factory=lambda: CaptureCounters(record))
        if next(pending, None) is not None:
            raise RuntimeError("Incomplete counter series")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--decode", action="store_true", help="Also repeat 9 offline decode ranges.")
    args = parser.parse_args()
    if args.check:
        print(metrics)
        raise SystemExit(0)
    if os.geteuid() == 0:
        raise SystemExit("Do not run as root")
    with (state/"cupti-live.lock").open("a") as pm, (state/"load-test.lock").open("a") as bench:
        for fd in (pm,bench):
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        folder = lab["ROOT"]/"runs"/datetime.now().strftime("decode-paths-%Y%m%d-%H%M%S")
        folder.mkdir(parents=True)
        print(folder)
        measure(folder, args.decode)
        print("Completed", folder)

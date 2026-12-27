"""Profile one local vLLM worker. Each user range covers 127 pure decode steps."""
import argparse
import csv
import ctypes
import fcntl
import json
import os
from pathlib import Path
import random
import statistics
from datetime import datetime

os.environ.update(VLLM_USE_V1="1", VLLM_ENABLE_V1_MULTIPROCESSING="0", VLLM_NO_USAGE_STATS="1",
                  HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                  VLLM_HOST_IP="127.0.0.1")
ROOT=Path(__file__).resolve().parents[1]
MODEL=ROOT/"downloads/model/Qwen2.5-0.5B-Instruct"
STATE=ROOT/"monitoring/state"
NIN, NOUT=256,128
ORDER=((1,2,4),(2,4,1),(4,1,2))


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


class Range:
    def __init__(self):
        self.lib=ctypes.CDLL(str(STATE/"decode_range.so"))
        self.call=self.lib.range_call
        self.call.restype=ctypes.c_char_p
        self.call.argtypes=(ctypes.c_int,ctypes.POINTER(ctypes.c_double))
        self.invoke(0)

    def invoke(self, action):
        values=(ctypes.c_double*2)()
        err=self.call(action,values)
        if err:
            raise RuntimeError(err.decode())
        return list(values)


def probe(torch, profiler):
    # Sanity-check the actual counters on repeated reads of a tensor larger than L2.
    x=torch.randn(4096,8192,dtype=torch.bfloat16,device="cuda")
    x.sum()
    torch.cuda.synchronize()
    profiler.invoke(1)
    for _ in range(4):
        x.sum()
    torch.cuda.synchronize()
    read,write=profiler.invoke(2)
    print(f"Range probe: read={read:g} bytes, write={write:g} bytes",flush=True)
    return dict(read_bytes=read,write_bytes=write)


class Capture:
    def __init__(self,torch,profiler,n):
        self.torch,self.profiler,self.n=torch,profiler,n
        self.steps=[]
        self.ids=None
        self.values=None

    def execute(self,original,runner,sched,*args,**kwargs):
        n=self.n
        counts=sched.num_scheduled_tokens
        if not counts:
            return original(runner,sched,*args,**kwargs)
        step=len(self.steps)
        check(step<NOUT and len(counts)==n and not sched.scheduled_spec_decode_tokens,
              f"unexpected scheduler batch at step {step}: {counts}")
        cached=sched.scheduled_cached_reqs
        if step==0:
            check(len(sched.scheduled_new_reqs)==n and not cached.req_ids and
                  all(r.num_computed_tokens==0 for r in sched.scheduled_new_reqs) and
                  all(x==NIN for x in counts.values()), "prefill was partial or reused")
            self.ids=set(counts)
        else:
            check(not sched.scheduled_new_reqs and set(counts)==self.ids==set(cached.req_ids)
                  and all(x==1 for x in counts.values()) and not any(cached.resumed_from_preemption)
                  and cached.num_computed_tokens==[NIN+step-1]*n,
                  f"not a pure decode step: {step}, {counts}, {cached.num_computed_tokens}")
        if step==1:
            self.torch.cuda.synchronize()
            if self.profiler:
                self.profiler.invoke(1)
        out=original(runner,sched,*args,**kwargs)
        if step==NOUT-1:
            self.torch.cuda.synchronize()
            if self.profiler:
                self.values=self.profiler.invoke(2)
        check(set(out.req_ids)==self.ids and len(out.sampled_token_ids)==n
              and all(len(tokens)==1 for tokens in out.sampled_token_ids), "unexpected output count")
        self.steps.append(dict(step=step,phase="decode" if step else "prefill",
                               scheduled_tokens=sum(counts.values()),outputs=len(out.sampled_token_ids),
                               prior_context=list(cached.num_computed_tokens)))
        return out


def run(folder,mode,range_factory=Range):
    import torch
    torch.cuda.set_device(0)
    free,total=torch.cuda.mem_get_info()
    check(free>0.8*total or mode=="probe","not enough free VRAM; do not run alongside serving")
    settings=dict(mode=mode,gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),model=MODEL.name,
                  dtype="bfloat16",input=NIN,output=NOUT,order=ORDER,seed=4050)
    profiler=None
    if mode!="validate":
        profiler=range_factory()
        try:
            settings["probe"]=probe(torch,profiler)
        finally:
            profiler.invoke(3)
        if mode=="probe":
            return
        profiler=None
        torch.cuda.empty_cache()
    import vllm
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    settings["vllm"]=vllm.__version__
    params=dict(dtype="bfloat16",max_model_len=1024,max_num_seqs=4,max_num_batched_tokens=1024,
                enforce_eager=True,gpu_memory_utilization=.75,enable_prefix_caching=False,
                async_scheduling=False,trust_remote_code=False,seed=4050)
    settings["params"]=params
    (folder/"settings.json").write_text(json.dumps(settings,indent=2))
    llm=vllm.LLM(model=str(MODEL),**params)
    rng=random.Random(4050)
    prompts=[dict(prompt_token_ids=[rng.randrange(1000,20000) for _ in range(NIN)]) for _ in range(4)]
    def generate(n,tokens):
        smp=vllm.SamplingParams(temperature=0,max_tokens=tokens,ignore_eos=True,detokenize=False)
        return llm.generate(prompts[:n],smp,use_tqdm=False)
    for n in ORDER[0]:
        generate(n,5)
    torch.cuda.synchronize()
    original=GPUModelRunner.execute_model
    results=[]
    try:
        if mode!="validate":
            profiler=range_factory()
        for rep,order in enumerate(ORDER,1):
            for n in order:
                cap=Capture(torch,profiler,n)
                def wrapped(runner,scheduler_output,*args,**kwargs):
                    return cap.execute(original,runner,scheduler_output,*args,**kwargs)
                GPUModelRunner.execute_model=wrapped
                try:
                    outputs=generate(n,NOUT)
                finally:
                    GPUModelRunner.execute_model=original
                check(len(outputs)==n and all(len(o.outputs[0].token_ids)==NOUT for o in outputs),
                      "unexpected output length")
                check(len(cap.steps)==NOUT,"worker hook did not capture 128 steps")
                den=sum(s["outputs"] for s in cap.steps if s["phase"]=="decode")
                check(den==(NOUT-1)*n,"wrong decode denominator")
                row=dict(repeat=rep,concurrency=n,decode_steps=NOUT-1,decode_tokens=den)
                if profiler:
                    read,write=cap.values
                    row.update(read_bytes=read,write_bytes=write,read_bytes_per_token=read/den,
                               read_MiB_per_token=read/den/2**20,read_MiB_per_step=read/(NOUT-1)/2**20)
                print(json.dumps(row),flush=True)
                (folder/f"r{rep}-c{n}.json").write_text(json.dumps(dict(**row,steps=cap.steps),indent=2))
                results.append(row)
            if mode=="validate":
                break
    finally:
        if profiler:
            profiler.invoke(3)
        llm.llm_engine.engine_core.shutdown()
        from vllm.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
        destroy_model_parallel()
        destroy_distributed_environment()
    if mode=="measure":
        with (folder/"results.csv").open("x") as f:
            writer=csv.DictWriter(f,fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
        for n in ORDER[0]:
            v=[r["read_MiB_per_token"] for r in results if r["concurrency"]==n]
            print(f"sequences={n}: median {statistics.median(v):.3f} MiB/output token, min={min(v):.3f}, max={max(v):.3f}")
    print(f"{mode} completed: {folder}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("probe","validate","measure"))
    args=parser.parse_args()
    check(os.geteuid()!=0,"Do not run vLLM as root")
    with (STATE/"cupti-live.lock").open("a") as lock, (STATE/"load-test.lock").open("a") as bench:
        for fd in (lock,bench):
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        folder=ROOT/"runs"/datetime.now().strftime(f"decode-{args.mode}-%Y%m%d-%H%M%S")
        folder.mkdir(parents=True)
        print("Results:",folder,flush=True)
        try:
            run(folder,args.mode)
        except Exception as exc:
            (folder/"failure.txt").write_text(str(exc)+"\n")
            raise

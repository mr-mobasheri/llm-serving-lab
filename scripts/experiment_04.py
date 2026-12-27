"""Experiment 04, 64 active slots. Run after serve_04.py has reported KV size, using its new folder."""
import argparse,asyncio,fcntl,json,random,time
from pathlib import Path
import aiohttp,psutil
import stack
import load_test as a

levels=(1,4,8,16,24,32,40,48,56,64)
orders=(levels,levels[::-1],(24,56,16,48,1,32,64,8,40,4))

async def run(folder,extra):
    server=json.loads((folder/"server.json").read_text())
    cmd=stack.commands(64)['vllm']
    if (server['command']!=cmd or psutil.Process(server['pid']).cmdline()!=cmd
        or server['kv_tokens']<64*384 or not stack.ready('vllm')):
        raise RuntimeError("Cannot verify 64-slot server or KV capacity")
    if extra:
        folder=folder/('refine-'+'-'.join(map(str,extra)))
        folder.mkdir()
    elif (folder/'settings.json').exists():
        raise FileExistsError("Use a new capture directory")
    plan=orders if not extra else (sorted(extra),sorted(extra,reverse=True),extra)
    a.STATE=folder/"progress.json"
    live=dict.fromkeys(["good_total","success_total","finished_total","error_total"],0)
    a.save(folder/'settings.json',dict(experiment=4,requests=128,repeats=3,order=plan,model=a.MODEL,
        model_precision="BF16",max_model_len=1024,max_num_seqs=64,max_num_batched_tokens=1024,
        gpu_memory_utilization=.75,enforce_eager=True,input_tokens=256,output_tokens=128,seed=4050,
        slo_ms=a.SLO,kv_capacity_tokens=server['kv_tokens'],target_pct=95,concurrency_mode='closed loop'))
    rng=random.Random(4050)
    prompts=[[rng.randrange(1000,20000) for _ in range(256)] for _ in range(132)]
    assert len({tuple(p[:16]) for p in prompts})==132
    original=a.host_sample
    async def guarded(client):
        s=await original(client)
        if s['gpu_temp_c']>=82 or s['ram_available_gib']<1 or s['vram_free_mib']<200:
            raise RuntimeError('Stopping load on thermal or memory guard: '+str(s))
        return s
    a.host_sample=guarded
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as client:
        samples=[]
        for _ in range(6):
            samples.append(await guarded(client))
            await asyncio.sleep(1)
        a.save(folder/'baseline.json',samples)
        await a.batch(client,prompts[-4:],4,folder/'warmup.json',live,False)
        for rep,order in enumerate(plan,1):
            for level in order:
                path=folder/f'r{rep}-c{level:02d}.json'
                print('Starting',path.stem,flush=True)
                service=[]
                def observe(elapsed,counters,*args):
                    if counters is not None:
                        service.append(dict(elapsed=elapsed,**counters))
                await a.batch(client,prompts[:128],level,path,live,True,observer=observe)
                d=json.loads(path.read_text())
                d['service']=service
                a.save(path,d)
                if d['server_completed']!=128 or any(r["error"] for r in d["records"]):
                    raise RuntimeError("Invalid completions")
    print("Completed",folder)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument('--refine',nargs='+',type=int,choices=range(1,65))
    args=p.parse_args()
    if args.refine and (len(set(args.refine))!=len(args.refine) or set(levels)&set(args.refine)):
        p.error('Only new distinct levels allowed')
    with (a.STATE.parent/'load-test.lock').open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        asyncio.run(run(args.folder.resolve(),args.refine))

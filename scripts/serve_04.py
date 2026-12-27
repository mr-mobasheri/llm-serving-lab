"""Start the two local processes for experiment 04. Leave all pre-existing services alone."""
from datetime import datetime
import fcntl, os, re, signal, subprocess, time
import stack
from pathlib import Path

def run():
    if os.geteuid()==0:
        raise SystemExit("Use the regular account")
    stack.LOGS.mkdir(parents=True,exist_ok=True)
    commands=stack.commands(64)
    children={}
    with (stack.LOGS/"stack.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if any(stack.occupied(k) for k in ("vllm","exporter","cupti")):
            raise SystemExit("Existing workload or collector. Leaving it unchanged.")
        folder=stack.ROOT/"runs"/datetime.now().strftime("04-slots-64-%Y%m%d-%H%M%S")
        folder.mkdir(parents=True)
        print(folder,flush=True)
        def interrupt(*args):
            raise KeyboardInterrupt
        for sig in (signal.SIGHUP,signal.SIGTERM):
            signal.signal(sig,interrupt)
        try:
            for name in ("exporter","vllm"):
                with (folder/(name+".log")).open("xb") as log:
                    children[name]=subprocess.Popen(commands[name],cwd=stack.ROOT,process_group=0,
                        stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1'))
                stack.wait_ready(name,240 if name=="vllm" else 30,children)
                print(name,"ready",children[name].pid,flush=True)
            log=(folder/"vllm.log").read_text()
            kv=int(re.findall(r"GPU KV cache size: ([0-9,]+) tokens",log)[-1].replace(",",""))
            if kv<64*384:
                raise RuntimeError("Insufficient KV capacity")
            print("KV tokens",kv,flush=True)
            (folder/"server.json").write_text(stack.json.dumps(dict(command=commands['vllm'],pid=children['vllm'].pid,kv_tokens=kv),indent=2))
            while True:
                time.sleep(2)
                stack.check_children(children)
        except KeyboardInterrupt:
            pass
        finally:
            stack.stop(children)
if __name__=="__main__":
    run()

"""Audit experiment 04 and optional threshold runs. No GPU or network needed."""
import argparse
import json
import math
from pathlib import Path
from collections import defaultdict
from load_report import summarize,write_csv

def read(p):
    return json.loads(p.read_text())

def checked(path):
    d=read(path)
    if 'service' not in d:
        raise ValueError(f'Unfinished range {path}')
    rows=d['records']
    def change(k):
        return d['after'][k]-d['before'][k]
    if (len(rows)!=128 or sorted(r['index'] for r in rows)!=list(range(128))
        or change('generation_tokens_total')!=128*128 or change('request_success_total')!=128
        or d['server_completed']!=128 or d['prefix_hit_tokens']!=0
        or not d['queue'] or not d['host'] or not d['service']):
        raise ValueError(path)
    for r in rows:
        if (r['error'] or r['input_tokens']!=256 or r['output_tokens']!=128
            or not math.isclose(r['tpot'],(r['last_token']-r['ttft'])/127,abs_tol=1e-8)
            or r['good']!= (r['ttft']<=1 and r['tpot']<=.020)):
            raise ValueError(f'Invalid row {r["index"]} in {path}')
    if not math.isclose(sum(r['good'] for r in rows)/d['duration'],d['goodput']):
        raise ValueError('Native goodput mismatch')
    d['host']=[s for s in d['host'] if d['wall_start']<=s['timestamp']<=d['wall_start']+d['duration']]
    return d

def summarize_c(runs):
    s=summarize(runs)
    h=[v for d in runs for v in d['host']]
    samples=[v for d in runs for v in d['service']]
    q=[x for d in runs for x in d['queue']]
    iterations=sum(d['after']['iteration_tokens_total_count']-d['before']['iteration_tokens_total_count'] for d in runs)
    s.update(kv_peak_pct=max(v['kv_cache_usage_perc'] for v in samples)*100,
             output_tokens_per_iteration=s['attempts']*128/iterations,
             waiting_nonzero_sample_pct=100*sum(x[2]>0 for x in q)/len(q),
             waiting_peak_after_1_5s=max((x[2] for x in q if x[0]>1.5),default=None),
             vram_free_min_mib=min(v['vram_free_mib'] for v in h),
             ram_available_min_gib=min(v['ram_available_gib'] for v in h),
             preemptions=sum(d['after']['num_preemptions_total']-d['before']['num_preemptions_total'] for d in runs),
             worst_run_slo_pct=min(100*sum(r['good'] for r in d['records'])/128 for d in runs),
             max_run_slo_pct=max(100*sum(r['good'] for r in d['records'])/128 for d in runs),
             goodput_min=min(d['goodput'] for d in runs),goodput_max=max(d['goodput'] for d in runs))
    return s

def audit(root,partial):
    groups=defaultdict(list)
    per=[]
    for folder in [root]+sorted(root.glob('refine-*')):
        if partial and not (folder/'settings.json').exists():
            continue
        cfg=read(folder/'settings.json')
        if cfg['max_num_seqs']!=64 or cfg['requests']!=128 or cfg['repeats']!=3:
            raise ValueError('Unexpected settings')
        for i,order in enumerate(cfg['order'],1):
            for level in order:
                path=folder/f'r{i}-c{level:02d}.json'
                if partial and (not path.exists() or 'service' not in read(path)):
                    continue
                d=checked(path)
                if d['level']!=level:
                    raise ValueError(path)
                per.append(dict(file=str(path.relative_to(root)),**summarize_c([d])))
                groups[level].append(d)
    if not partial and (not set(read(root/'settings.json')['order'][0]).issubset(groups) or any(len(g)!=3 for g in groups.values())):
        raise ValueError('Missing or duplicated levels')
    results=[summarize_c(groups[c]) for c in sorted(groups)]
    print("clients runs tok/s good/s SLO% worst% TTFT95 TPOT95 E2E95ms activePeak waitPeak KV% temp GPU%")
    for r in results:
        print('{clients:2} {runs} {output_tok_s:6.1f} {goodput_req_s:5.2f} {slo_pct:5.1f} {worst_run_slo_pct:5.1f} {ttft_p95_ms:6.1f} {tpot_p95_ms:5.2f} {e2e_p95_ms:5.0f} {active_peak:2g} {waiting_peak:2g} {kv_peak_pct:4.1f} {gpu_temp_c_peak:4.1f} {gpu_percent_mean:4.1f}'.format(**r))
    if not partial:
        write_csv(root/'per-run.csv',per)
        write_csv(root/'comparison.csv',results)
    return results

def decision(rows):
    eligible=[r for r in rows if r['slo_pct']>=95 and r['errors']==0]
    best=max(eligible,key=lambda r:r['goodput_req_s'])
    recommended=next(r for r in eligible if r['goodput_req_s']>=best['goodput_req_s']*.95)
    stable=[r for r in eligible if r['worst_run_slo_pct']>=95]
    peak=max(rows,key=lambda r:r['output_tok_s'])
    at_capacity=next(r for r in rows if r['output_tok_s']>=.95*peak['output_tok_s'])
    main=[r for r in rows if r['clients'] in (1,4,8,16,24,32,40,48,56,64)]
    knee=next(([a['clients'],b['clients']] for a,b in zip(main,main[1:]) if b['output_tok_s']<a['output_tok_s']*1.1 and
               (b['waiting_peak']>a['waiting_peak'] or b['e2e_p95_ms']>a['e2e_p95_ms'])),None)
    return dict(capacity=eligible[-1]['clients'],best_goodput_at=best['clients'],
                near_best_at=recommended['clients'],stable_capacity=stable[-1]['clients'] if stable else None,
                peak_at=peak['clients'],first_95pct_of_observed_peak=at_capacity['clients'],first_sub10pct_growth_main_grid=knee)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    rows=audit(a.folder,a.partial)
    if not a.partial:
        dec=decision(rows)
        print(dec)
        (a.folder/'decision.json').write_text(json.dumps(dec,indent=2)+'\n')

"""Audit simultaneous range captures and plot L2 read misses, independently of DRAM scaling."""
import json
from pathlib import Path
import sys
import statistics as stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from report_dram_paths import read, write, paths, MIB
from report_decode import report, require

def audit(folder):
    report(folder)
    paths(folder)
    data = read(folder / 'paths.csv')
    cfg = json.loads((folder / 'settings.json').read_text())
    expected = [(rep,c) for rep,order in enumerate(cfg['order'],1) for c in order]
    require([(int(r['repeat']),int(r['concurrency'])) for r in data if r['workload']=='decode']==expected
            and len(expected)==9 and len(data)==22, 'Wrong order or capture count')
    require(cfg['model']=='Qwen2.5-0.5B-Instruct' and cfg['dtype']=='bfloat16'
            and '4050 Laptop' in cfg['gpu'], 'Unexpected slide metadata')
    rows=[]
    for row in data:
        typ=row['workload']
        rep,c,size=map(int,(row['repeat'],row['concurrency'],row['logical_MiB']))
        def val(key):
            return float(row[key])
        dram=val('dram__bytes_read.sum')
        l2=32*val('lts__t_sectors_op_read_lookup_miss.sum')
        require(l2>0 and dram>0,'Missing reading')
        equal=(dram==32*val('dram__sectors_read.sum')==32*val('fbpa__dram_read_sectors.sum')
               ==val('fbpa__dram_read_bytes.sum')==32*val('dramc__sectors_op_read.sum'))
        skew=all(val(m+'.min')==0 and val(m+'.max')==val(m+'.sum')==2*val(m+'.avg')
                 for m in ['dram__sectors_read','fbpa__dram_read_sectors'])
        rec=dict(workload=typ, repeat=rep, concurrency=c, logical_MiB=size, counters_match=equal,
                 zero_min_and_max_equals_twice_avg=skew, l2_to_dram=l2/dram,
                 l2_minus_input_pct=100*(l2/MIB/size-1) if size else '',
                 l2_read_miss_MiB=l2/MIB,l2_MiB_per_step='',l2_MiB_per_token='')
        if typ=='decode':
            capture=json.loads((folder/f'r{rep}-c{c}.json').read_text())
            require(capture['read_bytes']==dram and capture['write_bytes']==val('dram__bytes_write.sum'),
                    'Unmatched range')
            rec.update(l2_MiB_per_token=l2/MIB/capture['decode_tokens'],
                       l2_MiB_per_step=l2/MIB/capture['decode_steps'])
        rows.append(rec)
    write(folder/'counter_checks.csv',rows)
    print('Matching counters:',sum(r['counters_match'] for r in rows),
          'zero min and max = 2 * avg:',sum(r['zero_min_and_max_equals_twice_avg'] for r in rows))
    summary=[]
    for c in (1,2,4):
        group=[r for r in rows if r['workload']=='decode' and r['concurrency']==c]
        per_token=stats.median(r['l2_MiB_per_token'] for r in group)
        per_step=stats.median(r['l2_MiB_per_step'] for r in group)
        if c==1:
            baseline=per_token
        summary.append(dict(concurrency=c,median_l2_read_miss_MiB_per_step=per_step,
                            median_l2_read_miss_MiB_per_token=per_token,
                            step_change_pct=100*(per_step/baseline-1),
                            reduction_per_token_pct=100*(1-per_token/baseline)))
    write(folder/'decode_l2.csv',summary)
    return summary

def draw(folder):
    rows=audit(folder)
    ink,blue,teal,muted='#142F47','#3058AB','#00786E','#4F6579'
    plt.rcParams.update({'text.color':ink,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
    fig=plt.figure(figsize=(16,9),facecolor='white')
    fig.text(.055,.923,'02    /    BATCHING      •      DECODE ONLY',size=14,color=teal,weight='bold')
    fig.text(.945,.923,'Qwen2.5-0.5B-Instruct    /    BF16    /    RTX 4050 Laptop',ha='right',size=13,color=muted)
    fig.text(.052,.837,'How much read data missed the L2 cache?',size=30,weight='bold')
    fig.text(.055,.777,'CUPTI Range Profiler     •     127 decode steps per run     •     Median of 3 runs per batch size',size=16,color=muted)
    for i,(label,unit,color) in enumerate([('Per decode step','step',blue),('Per output token','token',teal)]):
        ax=fig.add_axes([.09+i*.47,.258,.36,.38])
        vals=[r['median_l2_read_miss_MiB_per_'+unit] for r in rows]
        ax.text(0,1.135,label+'  (MiB)',transform=ax.transAxes,size=18,color=color,weight='bold')
        bars=ax.bar(range(3),vals,width=.56,color=color)
        ax.set_ylim(0,1160)
        ax.set_yticks([0,250,500,750,1000],color=muted)
        ax.bar_label(bars,fmt='%.2f',padding=6,size=17,weight='bold')
        ax.set_xticks(range(3),['1','2','4'],weight='bold',color=ink)
        ax.set_xlabel('Concurrent sequences',labelpad=9,size=13,color=muted)
        ax.tick_params(length=0,pad=8,labelsize=13)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color='#DFE8EF')
        ax.set_axisbelow(True)
    fig.text(.055,.118,'1 → 4 sequences',size=17,weight='bold')
    fig.text(.308,.118,f"{rows[-1]['step_change_pct']:+.2f}% per step",color=blue,size=18,weight='bold')
    fig.text(.556,.118,f"{rows[-1]['reduction_per_token_pct']:.2f}% less per output token",color=teal,size=18,weight='bold')
    fig.text(.055,.052,'Each L2 read-miss sector counts as 32 bytes. Physical DRAM traffic remains unverified.',size=14,color=muted)
    for suffix in ['png','pdf']:
        fig.savefig(folder/('decode-l2.'+suffix),dpi=120)
    plt.close(fig)

if __name__=='__main__':
    draw(Path(sys.argv[1]))

"""Generate offline experiment 04 capacity plots from checked captures."""
import sys
from pathlib import Path
from report_04 import audit, decision
from load_report import plt,np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator
from batching_views import deck

NAVY='#152F46'
TEAL='#007465'
BLUE='#2B56AB'
RED='#B53D22'
GRAY='#50677B'
def draw(folder):
    rows=audit(folder,False)
    summary=decision(rows)
    def values(k):
        return np.array([r[k] for r in rows])
    x=values('clients')
    labels=[int(v) for v in x if v in (1,8,16,24,32,40,48,56,64)]
    choice=summary['near_best_at']
    ix=np.nonzero(x==choice)[0][0]
    plt.rcParams.update({'text.color':NAVY,'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.labelcolor':GRAY,'xtick.color':GRAY,'ytick.color':GRAY})
    slides=[]
    with PdfPages(folder/'capacity.pdf') as pdf:
        for i,(tag,title,names) in enumerate([
            ('Capacity','How much of the output meets both deadlines?',('Output throughput   ·   tokens/s','Requests per second')),
            ('Latency','Which deadline is reached first?',('Time to first token   ·   P95, ms','Time per output token   ·   P95, ms')),
            ('Queue and SLO','How many requests stay within the SLO?',('Requests   ·   sampled peaks','Requests meeting both limits   ·   %')),
            ('Operating limit','Where does goodput fall?',('Time per output token   ·   P95, ms','On-time requests per second'))],1):
            fig=plt.figure(figsize=(16,9),facecolor='white')
            def txt(u,v,t,size,col=NAVY,b=False,align='left'):
                fig.text(u,v,t,fontsize=size,color=col,weight='bold' if b else 'normal',ha=align)
            txt(.052,.93,'04    /    REPLICA CAPACITY     •     64 SLOTS',14,TEAL,True)
            txt(.949,.93,'Qwen2.5-0.5B    /    BF16    /    RTX 4050 Laptop',13,GRAY,False,'right')
            txt(.05,.845,title,29,NAVY,True)
            txt(.052,.788,'256 input + 128 output tokens    /    3 runs of 128 requests per level    /    local streaming API',15,GRAY)
            for j,name in enumerate(names):
                ax=fig.add_axes([.09+.465*j,.24,.385,.43])
                ax.set_title(name,loc='left',pad=17,weight='bold',size=16)
                ax.set_axisbelow(True)
                ax.grid(axis='y',color='#DDE6EE')
                ax.spines[:].set_visible(False)
                ax.tick_params(length=0,pad=8,labelsize=12)
                ax.set_xticks(labels)
                ax.set_xlim(-1,66)
                ax.set_xlabel('Concurrent clients',labelpad=9,fontsize=13)
                ax.axvline(choice,ls=':',color=GRAY,lw=1.5)
                def line(key,color,legend,style='-o'):
                    ax.plot(x,values(key),style,lw=2.7,color=color,label=legend,ms=5)
                def bound(y,text):
                    ax.axhline(y,color=RED,ls='--',lw=1.6,label=text)
                if i==4:
                    ax.set_xticks(range(40,49))
                    ax.set_xlim(39.6,48.4)
                    if j==0:
                        line('tpot_p95_ms',BLUE,'P95')
                        bound(20,'SLO limit')
                    else:
                        line('goodput_req_s',TEAL,'Goodput')
                        ax.fill_between(x,values('goodput_min'),values('goodput_max'),color=TEAL,alpha=.18,label='Run range')
                    for n in (45,46):
                        y=values('goodput_req_s' if j else 'tpot_p95_ms')[np.nonzero(x==n)[0][0]]
                        ax.annotate(f'{y:.2f}',(n,y),xytext=((3,-22) if not j and n==45 else (0,15) if not j else (5,8)),
                                    textcoords='offset points',ha='center' if not j else ('right' if n==45 else 'left'),weight='bold',size=12)
                elif i==1 and j==0:
                    ax.fill_between(x,values('run_tok_s_min'),values('run_tok_s_max'),color=BLUE,alpha=.16,label='Run range')
                    line('output_tok_s',BLUE,'Throughput')
                elif i==1:
                    line('success_req_s',BLUE,'Success','-s')
                    line('goodput_req_s',TEAL,'Goodput','--o')
                elif i==2:
                    line('tpot_p95_ms' if j else 'ttft_p95_ms',BLUE,'P95')
                    bound(20 if j else 1000,'SLO limit')
                elif j==0:
                    line('active_peak',BLUE,'Active')
                    line('waiting_peak',RED,'Waiting')
                else:
                    line('slo_pct',TEAL,'Pass rate')
                    bound(95,'Target')
                top=ax.get_ylim()[1]
                ax.set_ylim(0,top*1.25)
                ax.yaxis.set_major_locator(MaxNLocator(6))
                if i==4 and j==0:
                    ax.set_ylim(18,22.2)
                    ax.set_yticks([18,19,20,21])
                if i==3 and j==1:
                    ax.set_yticks([0,25,50,75,100])
                ax.legend(frameon=False,fontsize=12,ncol=2,loc='upper left')
            footer=[f'At {choice} clients     /     {rows[ix]["output_tok_s"]:,.0f} tokens/s     /     {rows[ix]["goodput_req_s"]:.2f} on-time requests/s',
                    'Each request must meet both limits     /     TTFT ≤ 1,000 ms     /     TPOT ≤ 20 ms',
                    f'At 64 clients     /     {rows[-1]["slo_pct"]:.1f}% on time     /     {rows[-1]["errors"]} errors in {rows[-1]["attempts"]} requests',
                    '45 → 46 clients     /     ' + ' → '.join(f'{r["slo_pct"]:.2f}%' for r in rows if r['clients'] in (45,46)) + ' on time'][i-1]
            txt(.052,.095,footer,18,NAVY,True)
            txt(.052,.04,f'Dotted line = {choice} clients, the lowest measured load reaching 95% of the best SLO-compliant goodput.',13,GRAY)
            path=folder/f'capacity-{i}.png'
            fig.savefig(path,dpi=120)
            pdf.savefig(fig)
            plt.close(fig)
            slides.append((tag,path))
    deck(folder/'index.html',slides,'Experiment 4 · Replica capacity')
if __name__=='__main__':
    draw(Path(sys.argv[1]))

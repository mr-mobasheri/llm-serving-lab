"""Plot the retained Grafana range query with one row per second."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

folder = Path(__file__).parent
rows = list(csv.DictReader((folder / "grafana.csv").open()))
t = [(int(r["time_ms"])-int(rows[0]["time_ms"]))/1000 for r in rows]
fig, axs = plt.subplots(3, 1, sharex=True, figsize=(10,5.9))
fig.subplots_adjust(left=.095, right=.95, top=.8, bottom=.16, hspace=.5)
fig.text(.045,.923,'BF16 matrix multiplication on RTX 4050 Laptop',fontsize=18,weight='bold',color='#162c46')
fig.text(.045,.865,'PyTorch   /   2048 × 2048 matrices   /   8 s of repeated work   /   26 Dec 2026',color='#415a75',fontsize=11)
for ax,(key,label,col,top) in zip(axs,[('busy','GPU busy','#19745f',100),('Tensor','Tensor Active','#bf5303',100),('DRAM','DRAM Throughput','#1763b3',3)]):
    y=[float(r[key]) for r in rows]
    ax.step(t,y,where='post',color=col,lw=2.2)
    ax.fill_between(t,y,step='post',alpha=.1,color=col)
    ax.set_ylim(0,top*1.07)
    ax.set_yticks([0,top/2,top],['0%',f'{top/2:g}%',f'{top}%'])
    ax.set_xlim(0,26)
    ax.tick_params(axis='both',length=0,labelsize=9,colors='#405776',pad=6)
    ax.set_title(label,loc='left',size=11,weight='bold',color=col)
    ax.set_title(f'Peak   {max(y):.2f}%',loc='right',size=10,weight='bold',color=col)
    ax.spines[:].set_visible(False)
    ax.grid(axis='y',color='#dee6ed',lw=.8)
    ax.set_axisbelow(True)
axs[-1].set_xticks(range(0,27,2))
axs[-1].set_xlabel('Seconds since 23:22:57 (Tehran)',fontsize=10,color='#415a75')
fig.text(.045,.033,'Grafana query interval 1 s. CUPTI values average ~2 s of GPU activity and appear with a delay.',fontsize=9,color='#405776')
fig.savefig(folder/'bf16.png',dpi=145)

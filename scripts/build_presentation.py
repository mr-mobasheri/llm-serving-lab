"""Build the portable classroom HTML and PDF from the four recorded experiments."""
import base64
from pathlib import Path
from html import escape
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
src=root/'experiments'
dest=root/'presentation'

def render():
    pages=[
        (0,'One replica, many clients',dest/'architecture.png'),
        (1,'Serial requests','01-serial/presentation.png'),
        (2,'Throughput and tokens per step','02-batching/presentation.png'),
        (2,'L2 read misses','02-batching/l2.png'),
        (2,'Relative DRAM reads','02-batching/dram-relative.png'),
        (3,'Queueing and service objectives','03-slo/presentation.png'),
        (4,'Output and goodput','04-capacity/slots-64/capacity-1.png'),
        (4,'First token and generation latency','04-capacity/slots-64/capacity-2.png'),
        (4,'Queue depth and on-time responses','04-capacity/slots-64/capacity-3.png'),
        (4,'The boundary between 45 and 46 clients','04-capacity/slots-64/capacity-4.png')]
    dest.mkdir(exist_ok=True)
    titles=['Architecture','1 · Serial','2 · Batching','3 · Queues','4 · Capacity']
    tabs=''.join(f'<button class="tab" data-group="{n}">{title}</button>' for n,title in enumerate(titles))
    images=[]
    with PdfPages(dest/'slides.pdf') as pdf:
        for i,(group,label,file) in enumerate(pages):
            path=src/file
            data=base64.b64encode(path.read_bytes()).decode()
            images.append(f'<img {"hidden" if i else ""} data-group="{group}" alt="{escape(label)}" src="data:image/png;base64,{data}">')
            fig=plt.figure(figsize=(16,9),dpi=120)
            fig.figimage(plt.imread(path),xo=0,yo=0,resize=True)
            pdf.savefig(fig,dpi=120)
            plt.close(fig)
    html=(root/'scripts/offline_demo.html').read_text()
    html=html.replace('@TITLE@','LLM Serving Lab | Four experiments').replace('@TABS@',tabs).replace('@PLOTS@',''.join(images))
    html=html.replace("plots.forEach((p,j)=>{p.hidden=j!==pos;tabs[j].setAttribute('aria-pressed',j===pos)});",
        """plots.forEach((p,j)=>p.hidden=j!==pos);
 const current=plots[pos].dataset.group;
 tabs.forEach(t=>t.setAttribute('aria-pressed',t.dataset.group===current));
 document.title=(current==='0'?'Architecture':'Experiment '+current)+' · '+plots[pos].alt;""")
    html=html.replace('tabs.forEach((t,i)=>t.onclick=()=>show(i));',
        'tabs.forEach(t=>t.onclick=()=>show(plots.findIndex(p=>p.dataset.group===t.dataset.group)));')
    html=html.replace("if(e.key==='f')", "if(/^[0-4]$/.test(e.key))tabs[Number(e.key)].click();\n if(e.key==='f')")
    if 'tabs[j]' in html or 'plots.findIndex' not in html:
        raise ValueError("Check navigation template")
    (dest/'index.html').write_text(html)

if __name__=='__main__':
    render()

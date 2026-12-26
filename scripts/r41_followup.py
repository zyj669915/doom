"""Finite local follow-up for these two runs, no game input and no publication."""
from pathlib import Path
import json,time,sys,subprocess
from r41_status import show
r=Path('runs/r41')
def invoke(*args):
    subprocess.run([sys.executable,'-B','-u',*args],check=True)
def run():
    deadline=time.monotonic()+6*3600
    last=None
    while time.monotonic()<deadline:
        if (r/'PAUSE-followup').exists():break
        scores=sorted(str(q) for q in r.glob('campaign-*/*/score*.json'))
        if scores!=last:
            show()
            last=scores
        more=r/'still-expanded'
        if Path('data/r41/sweep/collect.json').exists() and not (more/'seq.json').exists():
            invoke('scripts/r41_data.py',str(more),'--still','--sweep')
        roots=[r/'campaign-turn',r/'campaign-mb']
        if (more/'seq.json').exists():
            n=json.loads((more/'seq.json').read_text())['counts']['dev']
            # Never treat one-sided data as a directional test.
            if min(n.get(k,0) for k in ('left','right','empty','center'))>0:
                for root in roots:
                    if not (root/'config.json').exists():continue
                    cfg=json.loads((root/'config.json').read_text())
                    for arm in cfg['arms']:
                        folder=root/('11-'+arm)
                        dest=r/'stationary-replay'/root.name/arm
                        if (folder/'done.json').exists() and not dest.exists():
                            edge=r/'dan-11/edges.npz' if root.name=='campaign-mb' else Path('runs/r40/edges/edges=to-dna02.npz')
                            invoke('scripts/r40_seq_eval.py',str(dest),'--seq',str(more),'--weights',str(folder/'epoch6.npz'),'--mode','seq4','--edges',str(edge))
        if all((root/'done.json').exists() for root in roots) and (more/'seq.json').exists():
            show();break
        if any((root/'PAUSE').exists() for root in roots):break
        if any((r/file).stat().st_size for file in ['campaign.err','sweep.err']):break
        time.sleep(45)
if __name__=='__main__':run()

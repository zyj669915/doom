"""Successive live policy updates. No scores from different weights are pooled."""
import sys,subprocess,json
from pathlib import Path
def call(name,*args):
    subprocess.run([sys.executable,'-B','-u',str(Path(__file__).parent/(name+'.py')),*map(str,args)],check=True)
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
def loop(root,parent,count):
    root.mkdir(exist_ok=True)
    results=[]
    for i in range(count):
        data=read(parent/'audit.json')
        if data['stats']['passed']==40:break
        out=root/f'update{i}'
        if not (out/'turns.json').exists():
            call('aim_sequence',out,data['model'],parent,1)
        assert len(read(out/'turns.json'))==2
        model=out/'brain1.npz'
        target=root/f'controls{i}'
        if not (target/'iterations.json').exists():
            call('aim_inhibit',target,model,4)
        def risk(a):
            import numpy as np
            return max(abs(np.array(a['controls']).cumsum(0)).max(),abs(np.array(a['forecast'])).max())
        c=read(target/'iterations.json')
        j=min(range(len(c)),key=lambda k:risk(c[k]))
        if j:model=target/f'brain{j}.npz'
        game=root/f'game{i}'
        call('live_aim',game,model,'--cache-training')
        try:
            call('audit_live_aim',game,model)
        except subprocess.CalledProcessError:
            if not (game/'audit.json').exists():raise
            if read(game/'audit.json')['stats']['passed']==40:raise
        audit=read(game/'audit.json')
        results.append(dict(game=str(game),model=str(model),parent=str(parent),stats=audit['stats']))
        (root/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        parent=game
        if audit['stats']['passed']==40:break
if __name__=='__main__':loop(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))

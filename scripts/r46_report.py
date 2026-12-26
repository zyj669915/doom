from pathlib import Path
from collections import Counter
import numpy as np,json
from probe_visual_target import read_graph,DEFAULT_ROOT
f=Path('runs/r46')
g,m=read_graph(DEFAULT_ROOT)
t=np.array(m['strings']['type'])[g['neuron_type']]
nt=np.array(m['strings']['transmitter'])[g['neuron_nt']]
z=np.load(f/'edges.npz')
ids=np.load(f/'candidate.npz')['indices']
tar=z['target'][ids];src=z['source'][ids]
types=Counter(a+' -> '+b for a,b in zip(t[src],t[tar]))
print(types.most_common(12))
r=json.loads((f/'progress.json').read_text())
parent=np.load('runs/r37/full4/adaptive/calibrated.npz')
base=parent['gain']
panel=np.load('runs/r41/panel/dev.npz')
lines=[]
for k,rec in r['models'].items():
    u=np.load(f/(k+'.npz'))
    for q in ['source','target','original']:assert np.array_equal(u[q],parent[q])
    assert np.all(u['gain']>0)
    from static_enemy import save_npz
    from neural_guard import check
    exact=f/'verified'
    exact.mkdir(exist_ok=True)
    gain=u['gain'].copy()
    orig=u['original']
    def actual(x):return orig+orig*(x-1)
    same=actual(gain)==actual(base)
    gain[same]=base[same]
    assert np.array_equal(actual(gain),actual(u['gain']))
    path=exact/(k+'.npz')
    save_npz(path,source=u['source'],target=u['target'],original=orig,gain=gain)
    check(path)
    diff=np.flatnonzero(gain!=base)
    assert len(diff)==rec['changed']
    if k!='random':assert np.isin(diff,ids).all()
    if k=='random':assert not np.isin(diff,ids).any()
    y=np.load(f/(k+'_out.npz'))['dev']
    x=rec['dev']
    act=np.where(abs(y)>=.8,np.sign(y),0)
    if k=='sup':a=act
    if k in ['continue','dan','unpaired']:
        print('vs sup',k,int(sum(a!=act)),float(np.max(abs(y-np.load(f/'sup_out.npz')['dev']))))
    counts=[x[n]['hit'] for n in ['direction','effective','left_eff','right_eff','empty_turn','center_turn']]
    gap=float(y[panel['cls']=='left'].mean()-y[panel['cls']=='right'].mean())
    lines.append([k,len(diff),rec['train_order'],rec['train_both'],rec['train_false'],round(rec['train_gap'],4),*counts,round(gap,4)])
    print(lines[-1])
if (f/'done.json').exists():
    (f/'summary.json').write_text(json.dumps(dict(types=dict(types),results=lines),indent=1))



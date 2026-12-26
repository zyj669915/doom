"""Validate full checkpoint gain support and report development results."""
from r48_train import *
from static_enemy import save_npz
from neural_guard import check
def main():
    f=F/'verified';f.mkdir(exist_ok=True)
    parent=dict(np.load(BASE))
    out=json.loads((F/'done.json').read_text())
    rows=records('dev')
    buckets=dict(small=lambda r:r['short']<24,mid=lambda r:24<=r['short']<56,large=lambda r:r['short']>=56,
                 seen=lambda r:r['name'] in {x['name'] for x in records('train') if x['cls']=='side'})
    known={x['name'] for x in records('train') if x['cls']=='side'}
    buckets['seen']=lambda r:r['name'] in known
    buckets['unseen']=lambda r:r['name'] not in known
    t=labels(rows);s=t!=0
    ref=np.load(F/'sup.npy')
    act=lambda y:np.where(abs(y)>=.8,np.sign(y),0)
    old={r['hash'] for r in json.loads(Path('runs/r41/panel/seq.json').read_text())['samples']['dev']}
    novel=np.array([r['hash'] not in old for r in rows])
    summary={'old_indices':np.flatnonzero(~novel).tolist()}
    for tag,rec in out.items():
        if tag!='frozen':
            family=tag if tag in ['legacy','shuffle','quota'] else 'sup'
            e=np.load(F/(family+'_edges.npz'));p=np.load(F/(tag+'.npz'))
            assert all(np.array_equal(p[k][:85000],parent[k]) for k in ['target','source','original'])
            orig=p['original'];gain=p['gain'].copy()
            base=np.ones_like(gain);base[:85000]=parent['gain']
            def w(g):return orig+orig*(g-1)
            same=w(gain)==w(base)
            gain[same]=base[same]
            assert np.array_equal(w(gain),w(p['gain']))
            diff=gain!=base
            assert sum(diff)==rec['changed']
            assert set(zip(p['source'][diff],p['target'][diff]))<=set(zip(e['source'],e['target']))
            assert (gain>0).all()
            dest=f/(tag+'.npz')
            save_npz(dest,original=orig,source=p['source'],target=p['target'],gain=gain);check(dest)
        y=np.load(F/(tag+'.npy'))
        assert np.isfinite(y).all()
        detail={'without_old':[int(sum(novel)),int(sum(novel&(act(y)==t))),int(sum(s&novel)),int(sum(s&novel&(t*y>0))),int(sum(s&novel&(act(y)==t))),int(sum(s&novel&(act(y)==-t)))]}
        for k,fn in buckets.items():
            m=s&np.array([fn(r) for r in rows])
            detail[k]=[int(sum(m)),int(sum(m&(y*t>0))),int(sum(m&(act(y)==t))),int(sum(m&(act(y)==-t)))]
        v=np.array(list(rec['maps'].values()))
        detail['macro_maps']=(v[:,1:]/v[:,0:1]).mean(0).tolist()
        detail['changed_vs_sup']=int(sum(act(y)!=act(ref)))
        summary[tag]=detail
        print(tag,*[rec[k]['hit'] for k in ['direction','effective','left_eff','right_eff','empty_turn','center_turn']],rec['wrong'],rec['correct'],rec['both'],detail['changed_vs_sup'])
    save(F/'analysis.json',summary)
if __name__=='__main__':main()



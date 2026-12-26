"""Window contrasts with unchanged output scale."""
from r49_trace import *
from r48_train import labels,score
def main():
    dv=records('dev')
    t=labels(dv);s=t!=0
    for tag in ['sup','frozen']:
        if not (G/f'{tag}4.npz').exists():continue
        z=[np.load(G/f'{tag}{i}.npz') for i in range(5)]
        a=np.hstack([v['turn'] for v in z])
        out={}
        for k in steps:
            b=np.clip(a[:k],-15,15)
            c=b.sum(0)*(4/k);last=b[-1]*4
            out[str(k)]=dict(cumulative=score(c,dv),last_only=score(last,dv),ratio=float(abs(b[:,s].sum(0)).sum()/abs(b[:,s]).sum()),mean_abs=float(abs(c[s]).mean()),mean_abs_each=float(abs(b[:,s]).mean()),std=float(c[s].std()),common=float(c[s].mean()),per_step_bias=b[:,s].mean(1).tolist(),crosses=int(sum((b[:,s].max(0)>0)&(b[:,s].min(0)<0))),pair_gap=float(np.mean(c[s]*t[s])*2))
        print(tag,[(k,v['cumulative']['direction']['hit'],v['cumulative']['effective']['hit'],v['cumulative']['wrong'],v['cumulative']['empty_turn']['hit'],v['cumulative']['center_turn']['hit'],round(v['ratio'],3),round(v['std'],3),round(v['pair_gap'],3)) for k,v in out.items()])
        save(G/(tag+'_cancel.json'),out)
if __name__=='__main__':main()

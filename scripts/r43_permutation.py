"""Exploratory randomization diagnostics. Training windows only, not independent games."""
from r43_train import *
def probe(seed):
    path=OUT/str(seed)
    z=dict(np.load(path/'trial.npz'))
    prob=z['prob']
    rng=np.random.default_rng([seed,43])
    order=np.stack([np.arange(prob.shape[1])]+[rng.permutation(prob.shape[1]) for _ in range(1000)])
    rows={}
    for rule in ('abs','signed','abs_center','signed_center'):
        e=abs(z['trace']) if rule.startswith('abs') else z['trace']
        if rule.endswith('center'):e=e-e.mean(1,keepdims=True)
        # Mean-centering the modulator is equivalent to centering the other factor.
        grad=-(prob[:,order].transpose(1,0,2).reshape(len(order),-1)@
               (z['mod']*e).transpose(1,0,2).reshape(len(e),-1).T)/prob.shape[1]
        norm=np.linalg.norm(grad,axis=1)
        cos=grad@z['sup']/(norm*np.linalg.norm(z['sup']))
        row={}
        for name,x in [('strength',norm),('alignment_with_supervised',cos)]:
            row[name]=dict(observed=float(x[0]),random_quantiles=np.quantile(x[1:],[.025,.5,.975]).tolist(),
                           upper_rank=float(np.mean(x>=x[0])))
        n=np.linalg.norm(grad,axis=1,keepdims=True)
        units=grad/n
        row['cos_to_shuffles']=np.quantile(units[1:]@units[0],[.025,.5,.975]).tolist()
        row['shuffle_pairs']=np.quantile((units[1:501]*units[501:]).sum(1),[.025,.5,.975]).tolist()
        rows[rule]=row
        print(seed,rule,round(cos[0],3),row['strength']['upper_rank'],row['alignment_with_supervised']['upper_rank'])
    save(path/'randomization.json',rows)
if __name__=='__main__':
    for s in seeds:
        if (OUT/str(s)/'trial.npz').exists():probe(s)

from r44_action import *
def show(name,x):
    print(name,*[x[k]['hit'] for k in ['direction','effective','left_eff','right_eff','empty_turn','center_turn']],round(x['corr'],4))
_,(_,dv)=data(P)
for s in seeds:
    z=json.loads((D/str(s)/'done.json').read_text())
    show('off',z['off'])
    base=np.load(OUT/str(s)/'off.npy')
    for k in ['action','shuffle','plain']:
        show(str(s)+k,z[k]['score'])
        v=np.load(D/str(s)/(k+'.npy'))
        idx=np.flatnonzero(action(base)!=action(v))
        print('changed',z[k]['changed'],'mean/std',float((v-base).mean()),float((v-base).std()),dv['cls'][idx],base[idx],v[idx])
f=D/'vision'
if (f/'progress.json').exists():
    for k,v in json.loads((f/'progress.json').read_text())['models'].items():
        show(k+' train',v['train'])
        show(k+' dev',v['dev'])
        if 'actual' in v:print(v['changed'],v['actual'],v['approx_error'],v['vs_off'])
